"""eval/bench_render.py — 服务端单次渲染耗时的可复跑基准。

对应验收表「单次渲染服务端耗时 p95 ≤ 300ms（K_vis=150）」。此前该项只写了
「10 节点约 30–50ms」的随手观察，没有方法学；本脚本固定口径：

* **预热**：先渲染一次，排除 numpy/first-call 的冷启动；
* **采样**：每档 15 次完整渲染，取 p50 / p95 / max；
* **输入**：确定性合成图（固定 seed 与基因集），与 `viz.retrieval_graph` 的
  真实构图路径一致 —— 不直接喂随机 numpy 坐标，那会绕过 Jaccard 建边与
  `_MAX_EDGES_PER_NODE` 截断，测的不是用户实际拿到的图；
* **口径**：只测 `build_network_spec`（布局 + 度量 + 质量门），不含 HTTP 序列化
  与检索耗时。这是服务端 CPU 主成本，验收表的 K_vis 指的就是这一段。

⚠️ 不写 pytest 硬断言：CI 机器性能差异会让绝对时间 flaky。本脚本产出数字供
  人工核对验收表；算法等价性由 `tests/test_viz_perf_equivalence.py` 钉住。

用法::

    python -m eval.bench_render
    python -m eval.bench_render --sizes 10,40,150 --samples 30 --json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from typing import Any

from viz.network import build_network_spec
from viz.retrieval_graph import RetrievalHit, build_retrieval_graph

__all__ = ["bench", "build_synthetic_hits", "main", "percentile"]

#: 验收表目标（毫秒）
TARGET_P95_MS = 300.0
#: 验收表口径的视觉容量上限
DEFAULT_SIZES = (10, 40, 150)


def percentile(sorted_values: list[float], fraction: float) -> float:
    """最近秩分位数（样本已升序）。小样本下比插值法更保守。"""
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, int(fraction * len(sorted_values)))
    return sorted_values[index]


def build_synthetic_hits(count: int, seed: int = 42) -> list[RetrievalHit]:
    """确定性造 `count` 条检索命中，基因集大小 10–40（贴近真实通路）。"""
    rng = random.Random(seed)
    genes = [f"G{index}" for index in range(200)]
    return [
        RetrievalHit(
            pathway_id=f"hsa{index:05d}",
            name=f"Pathway {index}",
            score=1.0 - index / count,
            genes=frozenset(rng.sample(genes, rng.randint(10, 40))),
        )
        for index in range(count)
    ]


def bench(count: int, *, samples: int, seed: int = 42) -> dict[str, Any]:
    hits = build_synthetic_hits(count, seed=seed)
    nodes, edges = build_retrieval_graph(hits)
    build_network_spec(nodes, edges)  # 预热

    elapsed: list[float] = []
    for _ in range(samples):
        start = time.perf_counter()
        build_network_spec(nodes, edges)
        elapsed.append((time.perf_counter() - start) * 1000.0)
    elapsed.sort()

    spec = build_network_spec(nodes, edges)
    return {
        "nodes": count,
        "edges": len(edges),
        "samples": samples,
        "p50_ms": round(statistics.median(elapsed), 1),
        "p95_ms": round(percentile(elapsed, 0.95), 1),
        "max_ms": round(max(elapsed), 1),
        "quality_status": spec.stats.get("quality_status"),
        "meets_target": percentile(elapsed, 0.95) <= TARGET_P95_MS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        default=",".join(str(size) for size in DEFAULT_SIZES),
        help="逗号分隔的节点数，默认 10,40,150",
    )
    parser.add_argument("--samples", type=int, default=15, help="每档采样次数，默认 15")
    parser.add_argument("--json", action="store_true", help="输出 JSON 而非表格")
    args = parser.parse_args()

    sizes = [int(part) for part in args.sizes.split(",") if part.strip()]
    if not sizes or args.samples < 1:
        parser.error("sizes 不能为空，samples 必须 ≥ 1")

    results = [bench(size, samples=args.samples) for size in sizes]
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    print(f"{'节点':>6} {'边':>6} {'p50(ms)':>10} {'p95(ms)':>10} {'max(ms)':>10} {'达标':>6}")
    for row in results:
        mark = "是" if row["meets_target"] else "否"
        print(
            f"{row['nodes']:>6} {row['edges']:>6} {row['p50_ms']:>10} "
            f"{row['p95_ms']:>10} {row['max_ms']:>10} {mark:>6}"
        )
    print(
        f"\n目标：p95 ≤ {TARGET_P95_MS:.0f}ms（验收表 §8.1）；口径为 build_network_spec，不含检索与序列化。"
    )


if __name__ == "__main__":
    main()
