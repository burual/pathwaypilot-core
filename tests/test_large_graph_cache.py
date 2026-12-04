"""tests/test_large_graph_cache.py — 大图的两级缓存（社区划分 / 完整结果）。

缓存是"拿一点正确性风险换延迟"的组件，所以这里的测试重点**不是命中率**，而是：

* **命中不能改变输出**：同一份输入，带缓存与不带缓存必须产出完全一样的
  ``data`` / ``clusters`` / ``stats``（只有 ``cache_status`` 不同）；
* **失效条件要够严**：改 ``max_nodes`` 只能复用划分、不能复用结果；改 ``title`` /
  ``resolution`` / ``zoom`` 必须重算结果；
* **不能共享引用**：缓存条目一旦与调用方共享，调用方改一下 ``stats`` 就把缓存写脏，
  症状是"第二次请求结果不对"，极难查；
* **指纹要覆盖渲染器真正读的字段**：漏一个字段 = 缓存静默返回上一张图。

最后一类靠 `test_fingerprint_changes_with_every_rendered_field` 参数化兜住：
`viz/network.py` 里 `_coerce_nodes` / `_node_hover` 读的每个字段都在里面。
"""

from __future__ import annotations

import threading
from typing import Any

import pytest

from eval.gen_large_graph import generate
from viz.large_graph import (
    _normalize_edges,
    _result_key,
    build_large_graph_layers,
    build_large_graph_spec,
    graph_fingerprint,
)
from viz.large_graph_cache import LargeGraphCache, _TTLStore

# --------------------------------------------------------------------------- #
# 测试图：200 节点 / 8 社区，超过默认 max_nodes=150 → 走聚合路径
# --------------------------------------------------------------------------- #


def _graph(
    node_count: int = 200, community_count: int = 8
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    graph = generate(node_count=node_count, community_count=community_count)
    nodes = [
        {
            key: (sorted(value) if isinstance(value, frozenset) else value)
            for key, value in node.items()
        }
        for node in graph.nodes
    ]
    return nodes, [dict(edge) for edge in graph.edges]


def _strip(stats: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in stats.items() if key != "cache_status"}


# --------------------------------------------------------------------------- #
# 指纹
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("label", "换成别的名字"),
        ("name", "别名"),
        ("kind", "compound"),
        ("score", 0.25),
        ("x", 12.5),
        ("y", -7.0),
        ("entry_id", "E-999"),
    ],
)
def test_fingerprint_changes_with_every_rendered_field(field: str, value: Any) -> None:
    """`viz/network.py` 读的每个节点字段都必须影响指纹。

    漏一个的后果不是"缓存少命中"，而是"节点属性变了、指纹没变、返回旧图"。
    """
    nodes, edges = _graph()
    mutated = [dict(node) for node in nodes]
    mutated[0][field] = value
    assert graph_fingerprint(mutated, edges).digest != graph_fingerprint(nodes, edges).digest


def test_fingerprint_changes_with_edges() -> None:
    nodes, edges = _graph()
    base = graph_fingerprint(nodes, edges).digest

    heavier = [dict(edge) for edge in edges]
    heavier[0]["weight"] = 99.0
    assert graph_fingerprint(nodes, heavier).digest != base
    assert graph_fingerprint(nodes, edges[:-1]).digest != base


def test_fingerprint_ignores_genes() -> None:
    """`genes` 不进渲染，改它不该换 key。

    真实 payload 几乎都带 genes（demo 与端点调用方都传），把它算进指纹不但浪费，
    还会让"同一张图只改了注释"这种请求白跑一次 0.7s。
    """
    nodes, edges = _graph()
    mutated = [dict(node) for node in nodes]
    mutated[0]["genes"] = ["NOT-A-REAL-GENE"]
    assert graph_fingerprint(mutated, edges).digest == graph_fingerprint(nodes, edges).digest


def test_real_payload_fingerprint_stays_canonical() -> None:
    """真实形状的 payload（带 genes）不应被判成"有未知字段"。

    这条是防漏闸门：将来节点上多出字段时它可能失败，提醒作者确认"这个字段影响
    渲染吗"——影响就加进 `_FINGERPRINT_NODE_FIELDS`，不影响就加进
    `_FINGERPRINT_BENIGN_FIELDS`。
    """
    nodes, edges = _graph()
    fingerprint = graph_fingerprint(nodes, edges)
    assert fingerprint.coverage == "canonical"
    assert fingerprint.n_nodes == len(nodes)
    assert fingerprint.n_edges == len(edges)


def test_unknown_node_field_is_flagged_but_not_hashed() -> None:
    """未知字段只打标记：``extended`` 是给人看的信号，不改变哈希行为。"""
    nodes, edges = _graph()
    nodes = [dict(node) for node in nodes]
    nodes[0]["mystery"] = "???"
    assert graph_fingerprint(nodes, edges).coverage == "extended"
    assert (
        graph_fingerprint(nodes, edges).digest
        == graph_fingerprint([dict(node) for node in nodes], edges).digest
    )


def test_fingerprint_is_order_sensitive_by_design() -> None:
    """顺序变了 digest 就变 —— 这是有意的"宁可少命中，不可错命中"。

    按内容排序再哈希要多花约 15ms 排 29 636 条边，而真实链路里顺序本来就稳定
    （SQL 有 ORDER BY、前端合成图是确定性的）。
    """
    nodes, edges = _graph()
    assert (
        graph_fingerprint(list(reversed(nodes)), edges).digest
        != graph_fingerprint(nodes, edges).digest
    )


def test_fingerprint_accepts_pre_normalized_edges() -> None:
    """传入已归一化的边必须与传原始边等价（生产路径复用它省一次归一化）。"""
    nodes, edges = _graph()
    assert (
        graph_fingerprint(nodes, normalized=_normalize_edges(edges)).digest
        == graph_fingerprint(nodes, edges).digest
    )


# --------------------------------------------------------------------------- #
# 缓存容器
# --------------------------------------------------------------------------- #
def test_cache_returns_independent_copies() -> None:
    """取出来的必须是副本：调用方改 `stats` 不能污染缓存。"""
    cache = LargeGraphCache()
    cache.put_result(("k",), ({"value": 1}, [{"id": "c0"}]))

    first = cache.get_result(("k",))
    assert first is not None
    first[0]["value"] = 999

    second = cache.get_result(("k",))
    assert second is not None
    assert second[0]["value"] == 1


def test_ttl_store_expires_entries() -> None:
    store: _TTLStore[int] = _TTLStore(ttl=10.0, max_entries=2)
    store.put("k", 1, now=0.0)
    assert store.get("k", now=5.0) == 1
    assert store.get("k", now=11.0) is None
    # 过期条目被删掉，不再占容量
    assert len(store) == 0


def test_cache_evicts_least_recently_used() -> None:
    cache = LargeGraphCache(max_results=2)
    cache.put_result(("a",), ({"v": "a"}, []))
    cache.put_result(("b",), ({"v": "b"}, []))
    cache.get_result(("a",))  # a 变成"最近使用"
    cache.put_result(("c",), ({"v": "c"}, []))  # 该淘汰 b 而不是 a

    assert cache.get_result(("b",)) is None
    assert cache.get_result(("a",)) is not None


def test_cache_clear_resets_counters() -> None:
    cache = LargeGraphCache()
    cache.put_result(("k",), ({"v": 1}, []))
    cache.get_result(("k",))
    assert cache.stats()["result_hits"] == 1

    cache.clear()
    assert cache.stats() == {
        "backend": "local",
        "partition_entries": 0,
        "partition_hits": 0,
        "partition_misses": 0,
        "result_entries": 0,
        "result_hits": 0,
        "result_misses": 0,
        "errors": 0,
    }


def test_concurrent_access_never_raises() -> None:
    """线程池里并发读写不能抛异常。

    FastAPI 的同步端点跑在线程池里。不加锁时最典型的崩法是 `put` 的淘汰循环
    删到已被另一线程删掉的 key（`KeyError`），而且只在并发下偶发。
    """
    cache = LargeGraphCache(max_partitions=2, max_results=2)
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            for step in range(200):
                slot = (index + step) % 4
                cache.put_result(("k", slot), ({"v": index}, []))
                cache.get_result(("k", slot))
                cache.put_partition(("p", slot), {"v": index})
                cache.get_partition(("p", slot))
        except BaseException as exc:  # 线程里的异常不会自动冒到主线程
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, errors[:3]


# --------------------------------------------------------------------------- #
# 与 `build_large_graph_layers` 的集成
# --------------------------------------------------------------------------- #
def test_cache_is_off_by_default() -> None:
    """不传 cache 时不建指纹、不缓存，`cache_status` 明确写 off。"""
    nodes, edges = _graph()
    spec, _ = build_large_graph_layers(nodes, edges, title="t")
    assert spec.stats["cache_status"] == "off"


def test_cache_does_not_change_output() -> None:
    """带缓存 / 不带缓存 / 命中，三者输出必须逐字段相同。**这是缓存的核心契约。**"""
    nodes, edges = _graph()
    cache = LargeGraphCache()

    plain, plain_clusters = build_large_graph_layers(nodes, edges, title="t")
    cold, cold_clusters = build_large_graph_layers(nodes, edges, cache=cache, title="t")
    warm, warm_clusters = build_large_graph_layers(nodes, edges, cache=cache, title="t")

    assert plain.stats["cache_status"] == "off"
    assert cold.stats["cache_status"] == "miss"
    assert warm.stats["cache_status"] == "hit"

    assert _strip(plain.stats) == _strip(cold.stats) == _strip(warm.stats)
    assert plain.data == cold.data == warm.data
    assert plain_clusters == cold_clusters == warm_clusters


def test_second_identical_call_hits() -> None:
    nodes, edges = _graph()
    cache = LargeGraphCache()

    build_large_graph_layers(nodes, edges, cache=cache, title="t")
    second, _ = build_large_graph_layers(nodes, edges, cache=cache, title="t")

    assert second.stats["cache_status"] == "hit"
    assert cache.stats()["result_hits"] == 1


def test_changing_max_nodes_reuses_partition_only() -> None:
    """`max_nodes` 不影响社区划分 → 只该复用划分，不该复用整份结果。

    这正是分两级的理由：用户拖动"最多显示节点数"时，那 5 次 Louvain 不该白跑。
    """
    nodes, edges = _graph()
    cache = LargeGraphCache()

    build_large_graph_layers(nodes, edges, cache=cache, title="t", max_nodes=150)
    # 180 仍 < 200（节点数），所以还是聚合路径；只是"最多显示多少节点"变了
    second, _ = build_large_graph_layers(nodes, edges, cache=cache, title="t", max_nodes=180)

    assert second.stats["cache_status"] == "partial"
    assert cache.stats()["partition_hits"] == 1
    assert cache.stats()["result_misses"] == 2  # 两次请求的结果 key 不同


def test_changing_title_recomputes_layout() -> None:
    """标题进 spec，改它必须重做结果（但划分仍可复用）。"""
    nodes, edges = _graph()
    cache = LargeGraphCache()

    first, _ = build_large_graph_layers(nodes, edges, cache=cache, title="标题 A")
    second, _ = build_large_graph_layers(nodes, edges, cache=cache, title="标题 B")

    assert second.stats["cache_status"] == "partial"
    assert cache.stats()["result_misses"] == 2
    # 标题落在 encoding 里（`viz/network.py` 不把它放 data）—— 确实进了输出
    assert first.encoding["title"] == "标题 A"
    assert second.encoding["title"] == "标题 B"


@pytest.mark.parametrize("change", [{"resolution": 1.0}, {"zoom": "node"}])
def test_render_params_invalidate_result(change: dict[str, Any]) -> None:
    """换 γ 或换层级必须整体重算：它们改变的是节点集合本身，不只是显示参数。"""
    nodes, edges = _graph()
    cache = LargeGraphCache()

    build_large_graph_layers(nodes, edges, cache=cache, title="t")
    second, _ = build_large_graph_layers(nodes, edges, cache=cache, title="t", **change)

    assert second.stats["cache_status"] in {"miss", "partial"}
    if change.get("resolution") == 1.0:
        # 换 γ 连划分都不能复用
        assert second.stats["cache_status"] == "miss"


def test_result_key_rejects_uncomparable_params() -> None:
    """参数里有对象时放弃缓存：宁可慢，也不能拼出会撞的 key。"""
    assert (
        _result_key(
            "digest",
            zoom="community",
            max_nodes=150,
            max_edges=450,
            resolution=1.0,
            kwargs={"callback": object()},
        )
        is None
    )
    # 可比较的嵌套结构照常生成
    assert (
        _result_key(
            "digest",
            zoom="community",
            max_nodes=150,
            max_edges=450,
            resolution=1.0,
            kwargs={"nested": [1, {"a": 2}], "mode": "auto"},
        )
        is not None
    )


def test_result_key_accepts_none_valued_params() -> None:
    """`None` 是合法参数值（`bundle=None` = 用默认强度），不能当"不可比较"处理。

    这条盯的是一个很隐蔽的写法陷阱：如果 `_hashable` 用 `None` 表示失败，
    带 `bundle=None` 的请求就永远不缓存 —— 而且表现为"缓存时好时坏"。
    """
    assert (
        _result_key(
            "digest",
            zoom="community",
            max_nodes=150,
            max_edges=450,
            resolution="auto",
            kwargs={"bundle": None, "title": None},
        )
        is not None
    )


def test_cache_does_not_swallow_validation_errors() -> None:
    """缓存不能把坏参数变成静默命中。"""
    cache = LargeGraphCache()
    with pytest.raises(ValueError, match="resolution"):
        build_large_graph_layers([{"id": "a"}], [], resolution=0.0, cache=cache)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_resolution_rejected(bad: float) -> None:
    """NaN / inf 也拒绝：`nan <= 0` 是 False，只判 `<= 0` 会让它一路进 Louvain。"""
    with pytest.raises(ValueError, match="有限"):
        build_large_graph_spec(
            [{"id": "a"}, {"id": "b"}], [{"source": "a", "target": "b"}], resolution=bad
        )


def test_small_graph_passthrough_is_cached_too() -> None:
    """小图直通也走结果缓存：没聚合不代表不值得复用。"""
    nodes, edges = _graph(node_count=40, community_count=4)
    cache = LargeGraphCache()

    first, _ = build_large_graph_layers(nodes, edges, cache=cache, title="t")
    second, _ = build_large_graph_layers(nodes, edges, cache=cache, title="t")

    assert first.stats["cache_status"] == "miss"
    assert second.stats["cache_status"] == "hit"
    assert first.data == second.data


# --------------------------------------------------------------------------- #
# 端点接线
# --------------------------------------------------------------------------- #
@pytest.mark.integration
def test_endpoint_reports_cache_status(client: Any) -> None:
    """路由必须真的把进程级缓存传下去 —— 否则上面的测试全绿但线上从不命中。"""
    nodes, edges = _graph()
    body = {"nodes": nodes, "edges": edges, "title": "缓存接线"}

    first = client.post("/api/viz/large-graph", json=body)
    second = client.post("/api/viz/large-graph", json=body)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["data"]["spec"]["stats"]["cache_status"] == "miss"
    assert second.json()["data"]["spec"]["stats"]["cache_status"] == "hit"
    # 命中不该改变内容
    assert first.json()["data"]["spec"]["data"] == second.json()["data"]["spec"]["data"]
