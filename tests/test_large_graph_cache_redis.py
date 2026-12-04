"""共享缓存（`RedisLargeGraphCache`）的契约测试。

没有真 Redis 也能测：该类的客户端是**注入**的鸭子类型对象，这里用一个
`FakeRedis` 同时扮演"两个 worker 共用的那个 Redis"和"挂掉的 Redis"。
真实 RESP 协议的端到端验证另跑（见 `docs`），不塞进单元测试 —— 那需要起服务。
"""

from __future__ import annotations

import fnmatch
import time
from typing import Any

import pytest

from eval.gen_large_graph import generate
from viz.large_graph import build_large_graph_layers
from viz.large_graph_cache import LargeGraphCache, RedisLargeGraphCache


class FakeRedis:
    """只实现缓存用到的四个方法：get / set(ex=) / delete / scan_iter。"""

    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}
        self.expires: dict[str, float] = {}
        self.set_calls: list[dict[str, Any]] = []
        self.fail = False

    def _guard(self) -> None:
        if self.fail:
            raise ConnectionError("redis 挂了（测试注入）")

    def _expire_if_needed(self, key: str) -> None:
        deadline = self.expires.get(key)
        if deadline is not None and deadline <= time.monotonic():
            self.data.pop(key, None)
            self.expires.pop(key, None)

    def get(self, key: str) -> bytes | None:
        self._guard()
        self._expire_if_needed(key)
        return self.data.get(key)

    def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        self._guard()
        self.set_calls.append({"key": key, "ex": ex, "size": len(value)})
        self.data[key] = value
        if ex is None:
            self.expires.pop(key, None)
        else:
            self.expires[key] = time.monotonic() + ex

    def delete(self, *keys: str) -> int:
        self._guard()
        removed = 0
        for key in keys:
            removed += 1 if self.data.pop(key, None) is not None else 0
            self.expires.pop(key, None)
        return removed

    def scan_iter(self, match: str | None = None):
        self._guard()
        for key in list(self.data):
            self._expire_if_needed(key)
            if match is None or fnmatch.fnmatch(key, match):
                yield key


@pytest.fixture()
def redis_client() -> FakeRedis:
    return FakeRedis()


def _graph(node_count: int = 400, community_count: int = 8):
    generated = generate(node_count=node_count, community_count=community_count)
    return generated.nodes, generated.edges


def _strip(stats: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in stats.items() if key != "cache_status"}


# --------------------------------------------------------------------------- #
# 基础读写
# --------------------------------------------------------------------------- #
def test_two_instances_share_through_the_same_client(redis_client: FakeRedis) -> None:
    """两个实例 = 两个 worker 进程。这是整个类存在的理由。"""
    worker_a = RedisLargeGraphCache(redis_client)
    worker_b = RedisLargeGraphCache(redis_client)

    worker_a.put_partition(("digest", "auto"), {"n1": 0, "n2": 0})
    assert worker_b.get_partition(("digest", "auto")) == {"n1": 0, "n2": 0}
    assert worker_b.stats()["partition_hits"] == 1


def test_large_objects_round_trip_through_pickle(redis_client: FakeRedis) -> None:
    cache = RedisLargeGraphCache(redis_client)
    payload = (
        {"nodes": [{"id": f"n{i}"} for i in range(500)]},
        [{"id": "c0", "member_ids": ["n0"]}],
    )
    cache.put_result(("k",), payload)
    assert cache.get_result(("k",)) == payload


def test_hits_are_independent_objects(redis_client: FakeRedis) -> None:
    """loads 每次都造新对象树，所以不需要本地版那样的深拷贝。"""
    cache = RedisLargeGraphCache(redis_client)
    cache.put_result(("k",), ({"stats": {"n": 1}}, []))
    first = cache.get_result(("k",))
    first[0]["stats"]["n"] = 999
    second = cache.get_result(("k",))
    assert second[0]["stats"]["n"] == 1


def test_put_returns_a_snapshot_not_a_reference(redis_client: FakeRedis) -> None:
    """写入后再改原对象，不能影响已存内容（pickle 在 put 时就冻结了）。"""
    cache = RedisLargeGraphCache(redis_client)
    value = ({"stats": {"n": 1}}, [])
    cache.put_result(("k",), value)
    value[0]["stats"]["n"] = 42
    assert cache.get_result(("k",)) == ({"stats": {"n": 1}}, [])


def test_ttl_is_delegated_to_redis(redis_client: FakeRedis) -> None:
    """过期交给服务端：多实例之间不会出现"各自时钟不同 → 判断不一致"。"""
    cache = RedisLargeGraphCache(redis_client, ttl=123)
    cache.put_partition(("k",), {"a": 1})
    assert redis_client.set_calls[-1]["ex"] == 123


def test_default_ttl_matches_local_cache(redis_client: FakeRedis) -> None:
    cache = RedisLargeGraphCache(redis_client)
    cache.put_partition(("k",), {"a": 1})
    assert redis_client.set_calls[-1]["ex"] == 900


# --------------------------------------------------------------------------- #
# key 稳定性
# --------------------------------------------------------------------------- #
def test_key_is_stable_across_instances(redis_client: FakeRedis) -> None:
    """key 由 pickle→blake2b 得到，跨进程必须逐位相同，否则永远命不中。"""
    one = RedisLargeGraphCache(redis_client, prefix="x:")
    two = RedisLargeGraphCache(redis_client, prefix="x:")
    one.put_partition(("digest", "auto", 150, 450), {"a": 1})
    assert two.get_partition(("digest", "auto", 150, 450)) == {"a": 1}


def test_key_distinguishes_parameters(redis_client: FakeRedis) -> None:
    cache = RedisLargeGraphCache(redis_client)
    cache.put_partition(("digest", "auto"), {"a": 1})
    assert cache.get_partition(("digest", 1.0)) is None


def test_prefix_namespaces_are_isolated(redis_client: FakeRedis) -> None:
    """共用实例时，clear() 不能碰别人的键。"""
    mine = RedisLargeGraphCache(redis_client, prefix="mine:")
    theirs = RedisLargeGraphCache(redis_client, prefix="theirs:")
    mine.put_partition(("k",), {"a": 1})
    theirs.put_partition(("k",), {"b": 2})

    mine.clear()
    assert mine.get_partition(("k",)) is None
    assert theirs.get_partition(("k",)) == {"b": 2}


# --------------------------------------------------------------------------- #
# 失败即降级
# --------------------------------------------------------------------------- #
def test_read_failure_degrades_to_miss(redis_client: FakeRedis) -> None:
    cache = RedisLargeGraphCache(redis_client)
    cache.put_partition(("k",), {"a": 1})
    redis_client.fail = True

    assert cache.get_partition(("k",)) is None
    assert cache.stats()["errors"] == 1


def test_write_failure_never_raises(redis_client: FakeRedis) -> None:
    """缓存自己的故障不该让正常请求 500。"""
    cache = RedisLargeGraphCache(redis_client)
    redis_client.fail = True
    cache.put_result(("k",), ({"a": 1}, []))  # 不抛
    assert cache.stats()["errors"] == 1


def test_corrupt_payload_is_dropped(redis_client: FakeRedis) -> None:
    """序列化格式变过时会留下解不开的旧键 —— 必须删掉，否则每次请求都踩雷。"""
    cache = RedisLargeGraphCache(redis_client)
    cache.put_partition(("k",), {"a": 1})
    key = next(iter(redis_client.data))
    redis_client.data[key] = b"\x80\x04not-a-valid-pickle"

    assert cache.get_partition(("k",)) is None
    assert key not in redis_client.data  # 已被顺手删除


def test_stats_report_backend_and_errors(redis_client: FakeRedis) -> None:
    cache = RedisLargeGraphCache(redis_client)
    cache.put_result(("k",), ({"a": 1}, []))
    cache.get_result(("k",))
    cache.get_result(("other",))

    stats = cache.stats()
    assert stats["backend"] == "redis"
    assert stats["result_hits"] == 1
    assert stats["result_misses"] == 1
    assert stats["result_entries"] == 1
    assert stats["errors"] == 0


def test_stats_shape_matches_local_cache(redis_client: FakeRedis) -> None:
    """两版 stats 的键必须一致，否则运维脚本要写分支。"""
    assert RedisLargeGraphCache(redis_client).stats().keys() == LargeGraphCache().stats().keys()


# --------------------------------------------------------------------------- #
# 端到端：与 build_large_graph_layers 接线
# --------------------------------------------------------------------------- #
def test_second_call_through_redis_hits(redis_client: FakeRedis) -> None:
    nodes, edges = _graph()
    cache = RedisLargeGraphCache(redis_client)

    first, first_clusters = build_large_graph_layers(nodes, edges, cache=cache, title="t")
    second, second_clusters = build_large_graph_layers(nodes, edges, cache=cache, title="t")

    assert first.stats["cache_status"] == "miss"
    assert second.stats["cache_status"] == "hit"
    assert first.data == second.data
    assert first_clusters == second_clusters
    assert _strip(first.stats) == _strip(second.stats)


def test_second_worker_hits_the_first_workers_result(redis_client: FakeRedis) -> None:
    """跨进程的真实形态：A 算过、B 直接拿。这是本地缓存做不到的。"""
    nodes, edges = _graph()
    worker_a = RedisLargeGraphCache(redis_client)
    worker_b = RedisLargeGraphCache(redis_client)

    first, _ = build_large_graph_layers(nodes, edges, cache=worker_a, title="t")
    second, _ = build_large_graph_layers(nodes, edges, cache=worker_b, title="t")

    assert first.stats["cache_status"] == "miss"
    assert second.stats["cache_status"] == "hit"
    assert first.data == second.data
    assert worker_b.stats()["result_hits"] == 1


def test_redis_path_does_not_change_output(redis_client: FakeRedis) -> None:
    """语义与本地版逐字段一致 —— 换后端不能换答案。"""
    nodes, edges = _graph()
    baseline, baseline_clusters = build_large_graph_layers(nodes, edges, title="t")

    shared = RedisLargeGraphCache(redis_client)
    build_large_graph_layers(nodes, edges, cache=shared, title="t")
    cached, cached_clusters = build_large_graph_layers(nodes, edges, cache=shared, title="t")

    assert cached.data == baseline.data
    assert cached_clusters == baseline_clusters
    assert _strip(cached.stats) == _strip(baseline.stats)


def test_redis_cache_is_off_when_client_unhealthy(redis_client: FakeRedis) -> None:
    """Redis 全程不可用：结果仍然正确，只是每次都重算。"""
    nodes, edges = _graph()
    redis_client.fail = True
    cache = RedisLargeGraphCache(redis_client)

    first, _ = build_large_graph_layers(nodes, edges, cache=cache, title="t")
    second, _ = build_large_graph_layers(nodes, edges, cache=cache, title="t")

    assert first.stats["cache_status"] == "miss"
    assert second.stats["cache_status"] == "miss"
    assert second.data == first.data
    assert cache.stats()["errors"] > 0
