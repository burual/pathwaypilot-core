"""eval/check_shared_cache.py — 跨进程共享缓存的端到端验证（不需要 Redis 服务）。

## 为什么要单独跑这个

`RedisLargeGraphCache` 的客户端是**注入**的鸭子类型对象，只需要
`get / set(ex=) / delete / scan_iter` 四个方法。所以"它能不能跨进程共享"这件事，
可以完全脱离 Redis 协议来验证：用 `multiprocessing.Manager().dict()` 当后端，
两个**真进程**各建一个缓存实例指向同一份数据 —— 这就是多 worker 的形态。

这证明的是"共享后端 → 两个进程只算一次"，不证明"我们实现了 Redis 协议"
（那不是本项目的代码）。真部署时把 client 换成 `redis.Redis.from_url(...)` 即可。

## 跑法

    .venv/Scripts/python.exe -m eval.check_shared_cache

用 `-m` 而不是直接跑文件：直接跑时 `sys.path[0]` 是 `eval/` 目录，`from eval...`
会失败。输出每个进程的 `cache_status`、耗时、结果摘要；两者数据摘要必须相同。
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import multiprocessing as mp
import time
from typing import Any

from eval.gen_large_graph import generate
from viz.large_graph import build_large_graph_layers
from viz.large_graph_cache import RedisLargeGraphCache

NODE_COUNT = 5000
COMMUNITY_COUNT = 40


class SharedDictClient:
    """把 `multiprocessing.Manager().dict()` 包成缓存需要的四个方法。

    TTL 不在这里实现：真 Redis 由服务端管过期，这里只是为了验证共享语义，
    条目会活到进程结束（脚本是短命进程，够用）。
    """

    def __init__(self, shared: Any) -> None:
        self._shared = shared
        self.set_calls = 0

    def get(self, key: str) -> bytes | None:
        return self._shared.get(key)

    def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        self.set_calls += 1
        self._shared[key] = value

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self._shared:
                del self._shared[key]
                removed += 1
        return removed

    def scan_iter(self, match: str | None = None):
        for key in list(self._shared.keys()):
            if match is None or fnmatch.fnmatch(key, match):
                yield key


def _digest(spec_data: dict[str, Any], clusters: list[dict[str, Any]]) -> str:
    """结果摘要：两边必须一致，否则"共享"就变成了"串味"。"""
    payload = json.dumps(
        {"nodes": spec_data["nodes"], "edges": spec_data["edges"], "clusters": clusters},
        sort_keys=True,
        default=str,
    )
    return hashlib.blake2b(payload.encode(), digest_size=8).hexdigest()


def _worker(name: str, shared: Any, sink: Any) -> None:
    graph = generate(node_count=NODE_COUNT, community_count=COMMUNITY_COUNT)
    cache = RedisLargeGraphCache(SharedDictClient(shared), ttl=900)

    started = time.perf_counter()
    spec, clusters = build_large_graph_layers(
        graph.nodes, graph.edges, cache=cache, title="跨进程验证"
    )
    elapsed = (time.perf_counter() - started) * 1000

    sink.put(
        {
            "worker": name,
            "cache_status": spec.stats["cache_status"],
            "elapsed_ms": round(elapsed, 1),
            "n_shown": spec.stats["n_shown"],
            "cluster_count": spec.stats["cluster_count"],
            "digest": _digest(spec.data, clusters),
            "result_hits": cache.stats()["result_hits"],
            "set_calls": cache._client.set_calls,
        }
    )


def main() -> int:
    context = mp.get_context("spawn")
    with context.Manager() as manager:
        shared = manager.dict()
        sink = manager.Queue()

        # 串行启动：先让 A 算完写入，再启 B —— 这才等价于"worker A 已经处理过
        # 这张图，worker B 接到了同一个请求"。
        processes = []
        for name in ("worker-A", "worker-B"):
            process = context.Process(target=_worker, args=(name, shared, sink))
            process.start()
            process.join()
            processes.append(process)

        results = [sink.get() for _ in processes]

    for item in results:
        print(
            f"{item['worker']}: cache_status={item['cache_status']:<6} "
            f"{item['elapsed_ms']:8.1f} ms  n_shown={item['n_shown']} "
            f"clusters={item['cluster_count']}  writes={item['set_calls']}  "
            f"digest={item['digest']}"
        )

    first, second = results
    checks = [
        ("A 走了计算（miss）", first["cache_status"] == "miss"),
        ("B 命中了 A 的结果（hit）", second["cache_status"] == "hit"),
        ("两边结果逐字节相同", first["digest"] == second["digest"]),
        ("B 比 A 快 3 倍以上", second["elapsed_ms"] * 3 < first["elapsed_ms"]),
    ]
    print()
    for label, ok in checks:
        print(f"  {'✓' if ok else '✗'} {label}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
