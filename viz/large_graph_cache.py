"""viz/large_graph_cache.py — 大图渲染的两级进程内缓存（社区划分 / 完整结果）。

## 为什么需要它

5k 图一次 ``resolution="auto"`` 要跑 5 次全图 Louvain（约 0.55s），端到端 0.70s。
而真实交互里**同一份图会被反复提交**：

* 前端从展开的子图退回社区层，会把父图重新 POST 一遍（`demo/semantic_zoom.html`
  的"返回"路径）；
* 社区层 / 节点层视图是同一张图的两个 `zoom`，切换时图不变；
* 多人同时看同一张图（报告嵌入、分享链接）。

这些请求的计算结果逐字节相同，重算是纯浪费。

## 为什么分两级，而不是只缓存最终结果

两级解决的失效范围不同：

============  ==================================  ==========================
缓存          命中条件                             命中后省掉
============  ==================================  ==========================
划分         图不变 + γ 策略不变                   0.55s（5 次 Louvain）
结果         图不变 + **全部渲染参数**不变          剩余全部（约 0.14s）
============  ==================================  ==========================

只用结果缓存：用户把"最多显示节点数"从 150 拖到 200，整条链路重算，包括那 5 次
Louvain —— 但那 5 次跟 `max_nodes` 一点关系都没有。
只用划分缓存：完全相同的重复请求还要重做聚合 + LOD + 布局（0.14s）。

## key 用图指纹，不用请求体哈希

请求体 3.8MB，`json.dumps` 一遍再哈希要 40ms 以上；图指纹只遍历节点字段和**已经
归一化好的**边，约 30ms，而且归一化本来就要做。指纹覆盖的字段见
`viz.large_graph._FINGERPRINT_NODE_FIELDS`。

## 边界

* 本地版 `LargeGraphCache` **进程内**，不跨 worker。多 worker 部署时每个进程一份，
  命中率按 worker 数摊薄。要真共享用 `RedisLargeGraphCache`。
* **TTL 15 分钟**与 `LayoutCache` 一致：图数据本身不变，过期只为回收内存。
* 存进去和取出来都**深拷贝**。缓存条目一旦与调用方共享引用，调用方改一下
  `spec.stats` 就把缓存写脏了，而且症状是"第二次请求结果不对"，极难查。
  共享版不需要这一步：序列化本身就是快照（见该类文档）。
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import pickle
import threading
import time
from typing import Any, Generic, TypeVar

__all__ = ["LargeGraphCache", "RedisLargeGraphCache"]

_T = TypeVar("_T")


class _TTLStore(Generic[_T]):
    """带 TTL 与容量上限的 LRU（与 `viz.stability.LayoutCache` 同构）。

    没有复用它：那里的 TTL 判断读的是条目自身的时间戳字段（`LayoutSnapshot`
    的 ``created_at``），而这里要缓存的是任意值。为省 40 行去改 P1.4 的稳定路径
    要重新论证它的语义，不划算。

    ⚠️ 加锁：FastAPI 的同步端点跑在线程池里，两个请求会同时进出。不加锁时
    `put` 的淘汰循环可能删到已被另一线程删掉的 key（`KeyError`）；`get` 的
    "删过期项 + 挪到末尾"也可能撞上 `put`。锁只包住 dict 操作，深拷贝在外面做，
    争用可以忽略（每个请求 2–3 次进出）。
    """

    __slots__ = ("_entries", "_hits", "_lock", "_max_entries", "_misses", "_ttl")

    def __init__(self, *, ttl: float, max_entries: int) -> None:
        if ttl <= 0:
            raise ValueError("ttl 必须为正")
        if max_entries <= 0:
            raise ValueError("max_entries 必须为正")
        self._ttl = ttl
        self._max_entries = max_entries
        # key -> (写入时刻, 值)。dict 保序：末尾是最近使用，头部是最久未用。
        self._entries: dict[Any, tuple[float, _T]] = {}
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    def get(self, key: Any, *, now: float | None = None) -> _T | None:
        moment = time.monotonic() if now is None else now
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            stored_at, value = entry
            if moment - stored_at > self._ttl:
                # 过期就删：留着既占内存，又会在 key 复用时返回"陈旧但看起来有效"
                # 的结果。
                del self._entries[key]
                self._misses += 1
                return None
            # 命中后挪到末尾，实现 LRU 淘汰顺序。
            self._entries.pop(key)
            self._entries[key] = entry
            self._hits += 1
            return value

    def put(self, key: Any, value: _T, *, now: float | None = None) -> None:
        moment = time.monotonic() if now is None else now
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = (moment, value)
            while len(self._entries) > self._max_entries:
                oldest = next(iter(self._entries))
                del self._entries[oldest]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0

    def __len__(self) -> int:
        return len(self._entries)


def _clone(value: _T) -> _T | None:
    """深拷贝；拷不动就返回 ``None``（调用方按"不缓存"处理）。

    为什么不在 put 时直接抛：缓存是**加速手段**，它自己的失败不该让正常请求 500。
    """
    try:
        return copy.deepcopy(value)
    except Exception:  # 任意"不可深拷贝"都降级为不缓存
        return None


class LargeGraphCache:
    """大图渲染的两级缓存：社区划分 + 完整渲染结果。

    :param ttl: 条目存活秒数（默认 15 分钟）。
    :param max_partitions: 划分缓存容量。单条只是 5k 个 int，32 条约 0.5MB。
    :param max_results: 结果缓存容量。单条约 0.4–0.8MB（含 5k 个成员 id），
        8 条上限对应约 6MB —— 超过这个量级就该上 Redis 而不是继续加内存。
    """

    def __init__(
        self,
        *,
        ttl: float = 900.0,
        max_partitions: int = 32,
        max_results: int = 8,
    ) -> None:
        self._partitions: _TTLStore[Any] = _TTLStore(ttl=ttl, max_entries=max_partitions)
        self._results: _TTLStore[Any] = _TTLStore(ttl=ttl, max_entries=max_results)

    # ---- 划分（社区 → 节点映射 + 它怎么被定下来的） ----

    def get_partition(self, key: Any) -> Any | None:
        """返回划分对象。**不做深拷贝**：划分是只读的（`_Partition` 是 frozen
        dataclass，内部 dict 从未被调用方改写），拷一份 5k 项 dict 纯属浪费。"""
        return self._partitions.get(key)

    def put_partition(self, key: Any, value: Any) -> None:
        self._partitions.put(key, value)

    # ---- 完整结果（(VizSpec, clusters)） ----

    def get_result(self, key: Any) -> Any | None:
        """命中时返回**深拷贝**：调用方会往 `stats` 里加字段、改 warnings，
        共享引用会让缓存悄悄变脏。"""
        value = self._results.get(key)
        if value is None:
            return None
        return _clone(value)

    def put_result(self, key: Any, value: Any) -> None:
        cloned = _clone(value)
        if cloned is None:
            return
        self._results.put(key, cloned)

    def clear(self) -> None:
        self._partitions.clear()
        self._results.clear()

    def stats(self) -> dict[str, int | str]:
        """命中/未命中统计。测试用它断言"第二次真的走了缓存"。"""
        return {
            "backend": "local",
            "partition_entries": len(self._partitions),
            "partition_hits": self._partitions.hits,
            "partition_misses": self._partitions.misses,
            "result_entries": len(self._results),
            "result_hits": self._results.hits,
            "result_misses": self._results.misses,
            # 本地版没有"远端调用"，恒为 0；与共享版保持同一组键，调用方不用分支。
            "errors": 0,
        }


def _bucket_key(key: Any) -> str:
    """把 tuple key 压成定长 hex。

    ``protocol=4`` 写死：不同 Python 版本的默认协议不同，而这里的 bytes 直接决定
    缓存 key。换版本时宁可全体未命中一次，也不要"看起来同 key、实际不同"。
    """
    return hashlib.blake2b(pickle.dumps(key, protocol=4), digest_size=16).hexdigest()


class RedisLargeGraphCache:
    """两级缓存的**跨进程**实现：状态放 Redis，进程里只剩计数器。

    接口与 :class:`LargeGraphCache` 完全一致（`get_partition` / `put_partition` /
    `get_result` / `put_result` / `clear` / `stats`），所以
    `build_large_graph_layers(cache=...)` 不需要知道接的是哪一个。

    :param client: 具备 ``get / set(ex=) / delete / scan_iter`` 的客户端。**外部
        注入**、不 import `redis` —— `viz/` 是纯算法层，不能因为缓存把 redis 变成
        硬依赖（与 `utils.cache.RedisBackend` 同一约定）。任何鸭子类型对象都行，
        测试里就是一个 dict 包出来的假客户端。
    :param ttl: 条目存活秒数，直接传给 Redis 的 ``EX``。过期交给服务端，进程重启
        或多实例之间不会出现"本地时钟不同 → 各自的过期判断不一致"。
    :param prefix: 命名空间。共用实例时必须与其他应用分开（`clear()` 只清本前缀）。

    ## 为什么不用深拷贝

    本地版必须双向 `deepcopy`，否则调用方改 `stats` 会写脏缓存条目。这里
    ``pickle.dumps`` 在 put 时就把对象图**冻结成 bytes**，``loads`` 每次都造一棵
    全新的对象树 —— 隔离由序列化本身提供，再拷一遍纯属浪费（那 3ms 省掉了）。

    ## 为什么用 pickle（以及它的代价）

    与 `utils.cache` 一致，且实测够快：5k 图的结果集 74.8 KiB，
    `pickle.dumps` 0.66ms / `loads` 0.53ms。

    ⚠️ **但 pickle 不是无害的**：能写这个 Redis 键的人等于能在本进程里执行代码。
    前提是"Redis 与写入方同等可信"（自有实例、有网络隔离、密码保护）。如果这个
    实例要与不受信方共用，就该换成 JSON —— 结果集不大，`model_dump_json` 只要
    0.24ms，代价可接受。这一条不是理论洁癖：`pickle.loads` 对恶意 payload 没有
    任何防线。

    ## 失败即降级

    缓存是加速手段，它自己的故障不该让请求 500。所以所有 Redis 调用都包了
    ``except Exception``：读失败 → 当作未命中（照常重算），写失败 → 当作没缓存。
    次数记在 ``stats()["errors"]``，让"缓存一直没生效"这件事可见，而不是悄悄恶化
    成"每次都要 0.7s"。
    """

    #: 划分与结果分开命名：图指纹相同但 γ 策略不同时，划分 key 也不同。
    _PARTITION = "p"
    _RESULT = "r"

    def __init__(self, client: Any, *, ttl: int = 900, prefix: str = "lgg:") -> None:
        if ttl <= 0:
            raise ValueError("ttl 必须为正")
        self._client = client
        self._ttl = int(ttl)
        self._prefix = prefix
        self._hits = {self._PARTITION: 0, self._RESULT: 0}
        self._misses = {self._PARTITION: 0, self._RESULT: 0}
        self._errors = 0
        self._lock = threading.Lock()

    def _bucket_prefix(self, bucket: str) -> str:
        return f"{self._prefix}{bucket}:"

    def _path(self, bucket: str, key: Any) -> str:
        return f"{self._bucket_prefix(bucket)}{_bucket_key(key)}"

    def _count(self, bucket: str, *, hit: bool) -> None:
        with self._lock:
            (self._hits if hit else self._misses)[bucket] += 1

    def _note_error(self, bucket: str) -> None:
        with self._lock:
            self._errors += 1
            self._misses[bucket] += 1

    def _read(self, bucket: str, key: Any) -> Any | None:
        path = self._path(bucket, key)
        try:
            raw = self._client.get(path)
        except Exception:
            self._note_error(bucket)
            return None
        if raw is None:
            self._count(bucket, hit=False)
            return None
        try:
            value = pickle.loads(raw)
        except Exception:
            # 反序列化失败通常意味着"序列化格式变过"（比如以后改了 pickle 协议）。
            # 只当未命中会留下一个永远踩雷的键，所以顺手删掉。
            self._note_error(bucket)
            self._forget(path)
            return None
        self._count(bucket, hit=True)
        return value

    def _write(self, bucket: str, key: Any, value: Any) -> None:
        try:
            payload = pickle.dumps(value, protocol=4)
        except Exception:
            with self._lock:
                self._errors += 1
            return
        try:
            self._client.set(self._path(bucket, key), payload, ex=self._ttl)
        except Exception:
            with self._lock:
                self._errors += 1

    def _forget(self, path: str) -> None:
        # 删不掉也不影响本次结果（已经按未命中处理），只是下次还会踩到同一个坏键。
        with contextlib.suppress(Exception):
            self._client.delete(path)

    def get_partition(self, key: Any) -> Any | None:
        return self._read(self._PARTITION, key)

    def put_partition(self, key: Any, value: Any) -> None:
        self._write(self._PARTITION, key, value)

    def get_result(self, key: Any) -> Any | None:
        return self._read(self._RESULT, key)

    def put_result(self, key: Any, value: Any) -> None:
        self._write(self._RESULT, key, value)

    def _count_entries(self, bucket: str) -> int:
        """返回条目数；``-1`` 表示问不到（Redis 不可用）。

        **不计入 ``errors``**：观察不该改变被观察的对象。否则运维每读一次
        `/health` 就让错误计数上涨，看起来像故障在恶化，实际只是有人在看。
        """
        try:
            return sum(1 for _ in self._client.scan_iter(match=f"{self._bucket_prefix(bucket)}*"))
        except Exception:
            return -1

    def clear(self) -> None:
        """只清本前缀下的键，不 `FLUSHDB`：同实例可能还放着别人的数据。"""
        try:
            keys = list(self._client.scan_iter(match=f"{self._prefix}*"))
            if keys:
                self._client.delete(*keys)
        except Exception:
            with self._lock:
                self._errors += 1
        with self._lock:
            self._hits = {self._PARTITION: 0, self._RESULT: 0}
            self._misses = {self._PARTITION: 0, self._RESULT: 0}
            self._errors = 0

    def stats(self) -> dict[str, int | str]:
        """与本地版同键名。``*_entries`` 要 SCAN，调用频率低才划算（健康检查用）。"""
        return {
            "backend": "redis",
            "partition_entries": self._count_entries(self._PARTITION),
            "partition_hits": self._hits[self._PARTITION],
            "partition_misses": self._misses[self._PARTITION],
            "result_entries": self._count_entries(self._RESULT),
            "result_hits": self._hits[self._RESULT],
            "result_misses": self._misses[self._RESULT],
            "errors": self._errors,
        }
