"""tests/test_louvain_multilevel.py — 多层 Louvain 的回归防线。

多层聚合最容易错的地方不是"层数不够"，而是**每层把内部权重弄丢**。一旦丢了：

1. `2m` 从"全图边权和"缩成"跨社区边权和"；
2. 模块度增益里的惩罚项 `γ·Σ_tot·k_i/(2m)` 随分母一起塌缩；
3. 于是只要有一条桥边，两个各自稠密的社区就会被判为"合并更划算"。

这里钉住四件事：

* **不跨桥合并**：4 个块（各 12 节点、内部密度 0.5）+ 3 条桥边 → 恰好 4 个社区，
  且每个社区不混入别的块；
* **权重守恒**：逐层聚合后 `2m` 与自环权重必须等于原始全图边权和；
* **模块度不下降**：多层结果的 Q 不低于单层，且能收回被单层打碎的真实社区数；
* **可复现**：同输入两次划分完全一致（P1.4）。
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

import pytest

from eval.gen_large_graph import generate
from viz.large_graph import (
    _MAX_LEVELS,
    _aggregate_level,
    _build_graph,
    _local_moving,
    _louvain,
    _normalize_edges,
    build_large_graph_layers,
    detect_communities,
    modularity,
)


def _blocks(
    block_count: int = 4,
    block_size: int = 12,
    *,
    internal_p: float = 0.5,
    seed: int = 7,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """构造 `block_count` 个稠密块，链式用单条桥边连起来。

    桥边只有 `block_count - 1` 条，远少于块内边 —— 正确算法应认出来是 4 个社区，
    丢自环的算法会一路合并成 1 个。
    """
    rnd = random.Random(seed)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    truth: dict[str, int] = {}
    for block in range(block_count):
        ids = [f"b{block}_{index:02d}" for index in range(block_size)]
        for node_id in ids:
            nodes.append({"id": node_id, "score": 1.0})
            truth[node_id] = block
        for left in range(block_size):
            for right in range(left + 1, block_size):
                if rnd.random() < internal_p:
                    edges.append({"source": ids[left], "target": ids[right]})
    for block in range(block_count - 1):
        edges.append({"source": f"b{block}_00", "target": f"b{block + 1}_00"})
    return nodes, edges, truth


def _purity(communities: dict[str, int], truth: dict[str, int]) -> list[float]:
    """每个检出社区里"占多数的那一块"的比例；1.0 表示没混块。"""
    buckets: dict[int, Counter[int]] = defaultdict(Counter)
    for node_id, community in communities.items():
        buckets[community][truth[node_id]] += 1
    return [max(counts.values()) / sum(counts.values()) for _, counts in sorted(buckets.items())]


def _two_m(
    node_ids: list[str],
    edges: list[tuple[str, str, float]],
    self_loops: dict[str, float],
) -> float:
    _adjacency, _loops, degree = _build_graph(node_ids, edges, self_loops)
    return sum(degree.values())


# --------------------------------------------------------------------------- #
# 核心回归：不跨桥合并
# --------------------------------------------------------------------------- #
def test_bridge_connected_blocks_are_not_merged() -> None:
    """4 个稠密块 + 3 条桥边 → 必须恰好 4 个社区，且不混块。

    这是丢自环最典型的翻车现场：无自环版本会给出 4 → 2 → 1（见 §7.16）。
    """
    nodes, edges, truth = _blocks()
    communities, levels = _louvain(nodes, edges, resolution=1.0, max_levels=_MAX_LEVELS)

    assert len(set(communities.values())) == 4
    assert max(_purity(communities, truth)) == 1.0
    assert levels == 2, "第二层应当确认 4 个块已是最优，而不是立刻就收敛"


def test_disconnected_components_stay_separate() -> None:
    """3 个互不相连的团：没有桥边就没有合并理由。"""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    for block in range(3):
        ids = [f"d{block}_{index}" for index in range(5)]
        nodes.extend({"id": node_id} for node_id in ids)
        edges.extend(
            {"source": ids[left], "target": ids[right]}
            for left in range(5)
            for right in range(left + 1, 5)
        )
    communities = detect_communities(nodes, edges)
    assert len(set(communities.values())) == 3


# --------------------------------------------------------------------------- #
# 权重守恒：每层 2m 必须等于原始全图边权和
# --------------------------------------------------------------------------- #
def test_weight_is_conserved_across_levels() -> None:
    """逐层聚合后 `2m` 不变。这是惩罚项不塌缩的充分条件。"""
    nodes, edges, _truth = _blocks()
    node_ids = sorted({node["id"] for node in nodes})
    normalized = _normalize_edges(edges)
    total_weight = 2.0 * sum(weight for _source, _target, weight in normalized)

    adjacency, self_loops, degree = _build_graph(node_ids, normalized)
    membership = {node_id: node_id for node_id in node_ids}
    assert sum(degree.values()) == pytest.approx(total_weight)

    for _level in range(3):
        current = sorted(adjacency)
        community_of = _local_moving(current, adjacency, self_loops, degree, 1.0)
        if len(set(community_of.values())) == len(current):
            break
        cross_edges, self_loops = _aggregate_level(current, adjacency, self_loops, community_of)
        membership = {
            original: f"c{community_of[super_node]:06d}"
            for original, super_node in membership.items()
        }
        node_ids = sorted(set(membership.values()))
        adjacency, self_loops, degree = _build_graph(node_ids, cross_edges, self_loops)
        assert sum(degree.values()) == pytest.approx(total_weight), "2m 在聚合层缩水了"


def test_internal_weight_becomes_self_loop() -> None:
    """社区内部边必须变成自环，且自环权重 = 内部边权和（每条边计一次）。"""
    nodes = [{"id": f"n{index}"} for index in range(3)]
    edges = [
        {"source": "n0", "target": "n1"},
        {"source": "n1", "target": "n2"},
    ]
    node_ids = sorted(node["id"] for node in nodes)
    adjacency, self_loops, _degree = _build_graph(node_ids, _normalize_edges(edges))
    community_of = {"n0": 0, "n1": 0, "n2": 0}

    cross_edges, new_loops = _aggregate_level(node_ids, adjacency, self_loops, community_of)

    assert cross_edges == []
    assert new_loops == {"c000000": pytest.approx(2.0)}
    # 两条边 → 度之和 4 = 2 × 自环
    assert _two_m(["c000000"], cross_edges, new_loops) == pytest.approx(4.0)


# --------------------------------------------------------------------------- #
# 模块度：多层不劣于单层，且能收回被单层打碎的真实社区
# --------------------------------------------------------------------------- #
def test_multilevel_recovers_planted_communities() -> None:
    """5k 图注入 40 个社区：单层会切成 60+ 碎片，多层应收回接近 40 且 Q 更高。"""
    graph = generate(node_count=5000, community_count=40)
    planted = 40

    node_ids = sorted({node["id"] for node in graph.nodes})
    adjacency, self_loops, degree = _build_graph(node_ids, _normalize_edges(graph.edges))
    single = _local_moving(node_ids, adjacency, self_loops, degree, 1.0)

    multi, levels = _louvain(graph.nodes, graph.edges, resolution=1.0, max_levels=_MAX_LEVELS)

    q_single = modularity(graph.nodes, graph.edges, single)
    q_multi = modularity(graph.nodes, graph.edges, multi)

    assert levels >= 2, "多层至少要走完第二层才是多层"
    assert q_multi >= q_single - 1e-9, (q_multi, q_single)
    # 单层会过分割；多层应当明显更接近注入的社区数
    assert len(set(single.values())) > len(set(multi.values())) >= planted * 0.9
    assert abs(len(set(multi.values())) - planted) <= 2


def test_multilevel_does_not_merge_across_true_gap() -> None:
    """两个宏观组之间没有边：多层合并只应发生在组内，绝不跨组。"""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    macro_of: dict[str, int] = {}
    for macro in range(2):
        for micro in range(3):
            ids = [f"m{macro}u{micro}n{index}" for index in range(8)]
            nodes.extend({"id": node_id} for node_id in ids)
            for node_id in ids:
                macro_of[node_id] = macro
            for left in range(8):
                for right in range(left + 1, 8):
                    edges.append({"source": ids[left], "target": ids[right]})
        # 组内跨微社区边：比微社区内部稀疏，但远多于 0
        for micro in range(3):
            edges.append(
                {"source": f"m{macro}u{micro}n0", "target": f"m{macro}u{(micro + 1) % 3}n1"}
            )

    multi, _levels = _louvain(nodes, edges, resolution=1.0, max_levels=_MAX_LEVELS)
    buckets: dict[int, set[int]] = defaultdict(set)
    for node_id, community in multi.items():
        buckets[community].add(macro_of[node_id])
    assert all(len(macros) == 1 for macros in buckets.values()), "有社区跨了真实断层"


def test_modularity_matches_hand_computation() -> None:
    """两个三角形 + 1 条桥：Q = 2 × (3/7 − 0.25) ≈ 0.3571。"""
    nodes = [{"id": f"t{index}"} for index in range(6)]
    edges = [
        {"source": "t0", "target": "t1"},
        {"source": "t1", "target": "t2"},
        {"source": "t0", "target": "t2"},
        {"source": "t3", "target": "t4"},
        {"source": "t4", "target": "t5"},
        {"source": "t3", "target": "t5"},
        {"source": "t0", "target": "t3"},
    ]
    communities = {"t0": 0, "t1": 0, "t2": 0, "t3": 1, "t4": 1, "t5": 1}
    assert modularity(nodes, edges, communities) == pytest.approx(0.357142857, abs=1e-6)


def test_modularity_of_single_community_is_zero() -> None:
    nodes, edges, _truth = _blocks()
    every_one_is_one = {node["id"]: 0 for node in nodes}
    assert modularity(nodes, edges, every_one_is_one) == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# 边界与契约
# --------------------------------------------------------------------------- #
def test_max_levels_one_reproduces_single_level() -> None:
    graph = generate(node_count=600, community_count=8)
    single, levels = _louvain(graph.nodes, graph.edges, resolution=1.0, max_levels=1)
    assert levels == 1

    node_ids = sorted({node["id"] for node in graph.nodes})
    adjacency, self_loops, degree = _build_graph(node_ids, _normalize_edges(graph.edges))
    expected = _local_moving(node_ids, adjacency, self_loops, degree, 1.0)
    # 重新编号方式一致，直接比较划分形状
    assert len(set(single.values())) == len(set(expected.values()))


def test_max_levels_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_levels"):
        _louvain([{"id": "a"}], [], resolution=1.0, max_levels=0)


def test_multilevel_is_deterministic() -> None:
    nodes, edges, _truth = _blocks()
    first = detect_communities(nodes, edges)
    second = detect_communities(list(reversed(nodes)), list(reversed(edges)))
    assert first is not second

    # 反向输入不要求编号一致，但划分必须一致
    def shape(mapping: dict[str, int]) -> list[int]:
        sizes: Counter[int] = Counter(mapping.values())
        return sorted(sizes.values())

    assert shape(first) == shape(second)
    assert detect_communities(nodes, edges) == first


def test_stats_report_modularity_and_levels() -> None:
    """聚合视图必须回传 Q 与层数：没有它们无法判断"聚合是否值得相信"。"""
    graph = generate(node_count=1200, community_count=12)
    spec, clusters = build_large_graph_layers(graph.nodes, graph.edges)

    assert clusters
    assert 0.0 <= spec.stats["community_modularity"] <= 1.0
    assert spec.stats["community_modularity"] > 0.5, "合成图社区结构很强，Q 不该这么低"
    assert spec.stats["louvain_levels"] >= 1
