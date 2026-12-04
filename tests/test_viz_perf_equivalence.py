"""tests/test_viz_perf_equivalence.py — 布局熱路径向量化的等价性回归。

P3 性能工作把两处 Python 双层循环改成了 numpy 批量计算：

1. ``_crossing_density``：250 条边两两判定 → orient 矩阵批量判定；
2. ``_layout_metrics`` 的距离对：逐对 ``np.linalg.norm`` → 一次预计算距离矩阵。

向量化唯一允许的收益是**速度**，不允许改变任何指标。本文件用"原始逐对实现"
作为参照钉住语义一致性 —— 一旦有人改成近似算法（抽样更少、放宽相交判定），
这些测试会立刻失败。

同时覆盖一个真实踩过的坑：``_neighborhood_preservation`` 的参数名若叫
``distances``，会被函数体内的 BFS 局部变量覆盖，导致按图跳数而非像素距离
排序，preservation 从 0.88 掉到 0.06。
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from viz.network import (
    _crossing_density,
    _layout_metrics,
    _neighborhood_preservation,
    _segments_cross,
)


# --------------------------------------------------------------------------- #
# 参照实现（改写前的逐对逻辑，逐字保留作 golden）
# --------------------------------------------------------------------------- #
def _reference_crossing_density(pos: np.ndarray, links: list[tuple[int, int]]) -> float:
    rng = np.random.default_rng(0)
    sample = list(range(len(links)))
    if len(sample) > 250:
        sample = sorted(rng.choice(len(sample), size=250, replace=False).tolist())
    pairs = 0
    crossings = 0
    for left in range(len(sample)):
        a, b = links[sample[left]]
        for right in range(left + 1, len(sample)):
            c, d = links[sample[right]]
            if len({a, b, c, d}) < 4:
                continue
            pairs += 1
            if _segments_cross(pos[a], pos[b], pos[c], pos[d]):
                crossings += 1
    return crossings / pairs * 1000.0 if pairs else 0.0


def _reference_metrics(
    pos: np.ndarray, links: list[tuple[int, int]], count: int
) -> dict[str, float | int]:
    from viz.network import _adjacency, _bfs, _components

    adjacency = _adjacency(count, links)
    components = _components(adjacency)
    rng = np.random.default_rng(0)

    stress_total = 0.0
    stress_weight = 0.0
    measured_nodes = 0
    for component in components:
        if len(component) < 3:
            continue
        measured_nodes += len(component)
        graph_dist: list[float] = []
        screen_dist: list[float] = []
        for source in component:
            distances = _bfs(adjacency, source)
            for target, hops in distances.items():
                if target <= source or hops == 0:
                    continue
                graph_dist.append(float(hops))
                screen_dist.append(float(np.linalg.norm(pos[source] - pos[target])))
        if not graph_dist:
            continue
        g = np.array(graph_dist)
        d = np.array(screen_dist)
        optimum = float((d * g).sum() / max((g * g).sum(), 1e-12))
        stress = float(np.sqrt(((d - optimum * g) ** 2).sum() / max((d * d).sum(), 1e-12)))
        stress_total += stress * len(graph_dist)
        stress_weight += len(graph_dist)

    sampled = [node for component in components for node in component]
    if len(sampled) > 40:
        sampled = sorted(rng.choice(sampled, size=40, replace=False).tolist())
    preservation = _neighborhood_preservation(pos, adjacency, sampled, k=5)
    return {
        "stress": round(stress_total / stress_weight, 4) if stress_weight else 0.0,
        "stress_coverage": round(measured_nodes / count, 4) if count else 0.0,
        "neighborhood_preservation": round(preservation, 4),
        "crossings_per_1k_pairs": round(_reference_crossing_density(pos, links), 3),
        "components": len(components),
    }


def _random_graph(seed: int, count: int, density: float = 0.12):
    rng = random.Random(seed)
    pos = np.array([[rng.random(), rng.random()] for _ in range(count)])
    links = [(i, j) for i in range(count) for j in range(i + 1, count) if rng.random() < density]
    return pos, links


# --------------------------------------------------------------------------- #
# 交叉密度等价
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [1, 7, 42, 2026])
def test_crossing_density_matches_pairwise_reference(seed: int) -> None:
    pos, links = _random_graph(seed, count=24)
    assert len(links) >= 2
    assert _crossing_density(pos, links) == pytest.approx(
        _reference_crossing_density(pos, links), abs=1e-9
    )


def test_crossing_density_excludes_shared_endpoints() -> None:
    # 三条边共享同一中心节点：端点相接不算交叉，合法边对为 0。
    pos = np.array([[0.5, 0.5], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    star = [(0, 1), (0, 2), (0, 3), (0, 4)]
    assert _crossing_density(pos, star) == 0.0


def test_crossing_density_uses_same_250_edge_sample_as_reference() -> None:
    # 超过抽样上限：固定种子必须抽同一批边，不能因为向量化换了抽样策略。
    pos, links = _random_graph(99, count=80, density=0.35)
    assert len(links) > 250
    assert _crossing_density(pos, links) == pytest.approx(
        _reference_crossing_density(pos, links), abs=1e-9
    )


# --------------------------------------------------------------------------- #
# 距离矩阵等价
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [3, 11, 77])
def test_layout_metrics_match_reference(seed: int) -> None:
    pos, links = _random_graph(seed, count=30)
    assert _layout_metrics(pos, links, 30) == _reference_metrics(pos, links, 30)


def test_neighborhood_preservation_uses_pixel_distance_not_bfs_hops() -> None:
    """参数名覆盖 bug 的回归：跳数排序会把近邻判成 0.06。"""
    from viz.network import _adjacency, _bfs

    count = 8
    pos = np.array([[float(i), 0.0] for i in range(count)])  # 像素距离 = |i-j|
    links = [(0, 7), (7, 1), (1, 6), (6, 2)]  # 图跳数：0→7→1→6→2
    adjacency = _adjacency(count, links)
    distances = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2))
    sources = list(range(count))

    optimized = _neighborhood_preservation(pos, adjacency, sources, k=5, screen_distances=distances)
    # 独立调用（不传预计算矩阵）是改写前的行为，必须逐位相等。
    independent = _neighborhood_preservation(pos, adjacency, sources, k=5)
    assert optimized == pytest.approx(independent, abs=1e-12)

    # 若参数被 BFS 局部变量覆盖，结果会变成按跳数排序 —— 与本图结果显著不同。
    by_hops = 0.0
    for source in sources:
        hops = _bfs(adjacency, source)
        graph_neighbors = [i for i, _ in sorted(hops.items(), key=lambda x: x[1]) if i != source]
        if not graph_neighbors:
            continue
        limit = min(5, len(graph_neighbors))
        nearest = sorted(range(count), key=lambda i: hops.get(i, 99))[:limit]
        by_hops += len(set(nearest) & set(graph_neighbors[:limit])) / limit
    by_hops /= len(sources)
    assert not np.isclose(optimized, by_hops, atol=1e-6)
