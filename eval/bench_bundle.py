"""eval/bench_bundle.py — 边捆绑"到底捆住了没有"的可复跑量化。

对应文档 §7.14。捆绑是个视觉技巧，很容易"看着像捆住了"其实只是把线画弯了。
所以这里量三件事，缺一不可：

* **束内中点离散度**：同一对分组之间所有边中点的平均两两距离。捆绑的唯一目的
  就是让它下降；不降就是没捆住。
* **偏离弦的距离**：曲线到原直线的最大垂直距离。这是为可读性付的**几何失真**
  代价，必须同时报出来（只报"离散度降了 67%"而不说线歪了多少是不诚实的）。
* **耗时**：捆绑在服务端是纯几何计算，应当远低于布局本身。

分组口径与 `build_network_spec` 一致：不给分组时按度数枢纽退让，所以这里
直接用 `hub_groups`，量的是"用户不开分组也能得到的效果"。

用法::

    python -m eval.bench_bundle
    python -m eval.bench_bundle --nodes 150 --strengths 0.25,0.45,0.6 --json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from typing import Any, Sequence

from eval.bench_render import build_synthetic_hits
from viz.bundling import bundle_edges, hub_groups
from viz.network import build_network_spec
from viz.retrieval_graph import build_retrieval_graph

__all__ = ["DEFAULT_STRENGTHS", "bench", "main"]

#: 验收表口径的节点数（K_vis）
DEFAULT_NODES = 150
#: 候选强度：0.45 是节点级大图的默认，两侧各测一档看趋势
DEFAULT_STRENGTHS = (0.25, 0.45, 0.6)


def _mean_pairwise(points: Sequence[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for index, left in enumerate(points):
        for right in points[index + 1 :]:
            total += math.hypot(left[0] - right[0], left[1] - right[1])
            pairs += 1
    return total / pairs


def _dispersion(
    polylines: Sequence[Sequence[tuple[float, float]]],
    links: Sequence[tuple[str, str]],
    groups: dict[str, int],
) -> float:
    """同一对分组之间边中点的平均两两距离（按分组对取中位数，抗长尾）。"""
    buckets: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for polyline, (source, target) in zip(polylines, links, strict=True):
        left, right = sorted((groups[source], groups[target]))
        key = (left, right)
        if left == right:
            continue
        buckets[key].append(polyline[len(polyline) // 2])
    values = [_mean_pairwise(points) for points in buckets.values() if len(points) >= 3]
    return statistics.median(values) if values else 0.0


def _deviation(
    polylines: Sequence[Sequence[tuple[float, float]]],
    positions: dict[str, tuple[float, float]],
    links: Sequence[tuple[str, str]],
) -> list[float]:
    """曲线各点到原直线的垂直距离（像素）。"""
    distances: list[float] = []
    for polyline, (source, target) in zip(polylines, links, strict=True):
        start, end = positions[source], positions[target]
        length = math.hypot(end[0] - start[0], end[1] - start[1]) or 1e-9
        for point in polyline[1:-1]:
            cross = (end[0] - start[0]) * (start[1] - point[1]) - (start[0] - point[0]) * (
                end[1] - start[1]
            )
            distances.append(abs(cross) / length)
    return distances


def bench(
    nodes: int = DEFAULT_NODES,
    *,
    seed: int = 42,
    strengths: Sequence[float] = DEFAULT_STRENGTHS,
) -> dict[str, Any]:
    hits = build_synthetic_hits(nodes, seed=seed)
    graph_nodes, graph_edges = build_retrieval_graph(hits)
    spec = build_network_spec(graph_nodes, graph_edges)
    positions = {node["id"]: (node["x"], node["y"]) for node in spec.data["nodes"]}
    links = [(edge["source"], edge["target"]) for edge in graph_edges]
    groups = hub_groups(positions, links)

    xs = [point[0] for point in positions.values()]
    ys = [point[1] for point in positions.values()]
    canvas = math.hypot(max(xs) - min(xs), max(ys) - min(ys)) or 1.0

    straight = [(positions[u], positions[v]) for u, v in links]
    baseline = _dispersion(straight, links, groups)

    rows: list[dict[str, Any]] = []
    for strength in strengths:
        start = time.perf_counter()
        result = bundle_edges(positions, links, strength=strength, groups=groups)
        cost_ms = (time.perf_counter() - start) * 1000.0
        after = _dispersion(result.polylines, links, groups)
        deviations = _deviation(result.polylines, positions, links)
        rows.append(
            {
                "strength": strength,
                "group_count": result.group_count,
                "bundled_edges": result.bundled,
                "straight_edges": result.straight,
                "dispersion_before": round(baseline, 1),
                "dispersion_after": round(after, 1),
                "dispersion_reduction": round(1.0 - after / baseline, 3) if baseline else 0.0,
                "deviation_median_px": round(statistics.median(deviations), 1),
                "deviation_p95_px": round(sorted(deviations)[int(0.95 * len(deviations))], 1),
                "deviation_pct_canvas": round(statistics.median(deviations) / canvas, 4),
                "cost_ms": round(cost_ms, 1),
            }
        )

    return {
        "nodes": nodes,
        "edges": len(links),
        "group_count": len(set(groups.values())),
        "canvas_diagonal_px": round(canvas, 1),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=DEFAULT_NODES, help="节点数，默认 150")
    parser.add_argument(
        "--strengths",
        default=",".join(str(value) for value in DEFAULT_STRENGTHS),
        help="逗号分隔的捆绑强度，默认 0.25,0.45,0.6",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 而非表格")
    args = parser.parse_args()

    strengths = [float(part) for part in args.strengths.split(",") if part.strip()]
    if not strengths or args.nodes < 2:
        parser.error("strengths 不能为空，nodes 必须 ≥ 2")

    report = bench(nodes=args.nodes, strengths=strengths)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    print(
        f"{report['nodes']} 节点 / {report['edges']} 边 / "
        f"{report['group_count']} 个枢纽组 / 画布对角线 {report['canvas_diagonal_px']}px"
    )
    header = (
        f"{'强度':>5} {'束内离散':>10} {'降幅':>7} "
        f"{'偏离弦(中位)':>12} {'占画布':>8} {'p95':>8} {'耗时(ms)':>9}"
    )
    print(header)
    for row in report["rows"]:
        print(
            f"{row['strength']:>5} {row['dispersion_after']:>10} "
            f"{row['dispersion_reduction'] * 100:>6.0f}% "
            f"{row['deviation_median_px']:>12} "
            f"{row['deviation_pct_canvas'] * 100:>7.1f}% "
            f"{row['deviation_p95_px']:>8} {row['cost_ms']:>9}"
        )
    print(
        f"\n基线（直线）束内离散 {report['rows'][0]['dispersion_before']}，"
        "越接近 0 说明同一对分组之间的连线越聚拢。"
    )


if __name__ == "__main__":
    main()
