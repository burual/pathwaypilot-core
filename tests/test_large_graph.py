"""tests/test_large_graph.py — P3 大规模图社区聚合的契约测试。

关键判据不是"恰好检出 N 个社区"（Louvain 对 resolution 敏感，且合成图的
社区内部是随机稀疏图，本身会被继续细分），而是：

* **同社区内聚性**：检测出的社区里，同社区节点对连边比例显著高于随机；
* **确定性**：同输入两次划分完全一致（P1.4 要求）；
* **诚实性契约**：`stats` 回传 n_total/n_shown/cluster_count/aggregation_applied；
* **小图直通**：不超过视觉容量的图不触发聚合，与直接渲染一致。
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict

import pytest

from eval.gen_large_graph import generate
from viz.large_graph import (
    DEFAULT_MAX_EDGES,
    DEFAULT_MAX_NODES,
    aggregate,
    apply_lod,
    build_large_graph_spec,
    detect_communities,
)
from viz.network import build_network_spec


# --------------------------------------------------------------------------- #
# 社区检测
# --------------------------------------------------------------------------- #
def test_detect_communities_is_deterministic() -> None:
    graph = generate(node_count=200, community_count=5)
    first = detect_communities(graph.nodes, graph.edges)
    second = detect_communities(graph.nodes, graph.edges)
    assert first == second


def test_detect_communities_is_order_independent() -> None:
    graph = generate(node_count=200, community_count=5)
    first = detect_communities(graph.nodes, graph.edges)
    reversed_nodes = list(reversed(graph.nodes))
    reversed_edges = [{"source": e["target"], "target": e["source"]} for e in graph.edges]
    second = detect_communities(reversed_nodes, reversed_edges)
    assert first == second


def test_communities_are_cohesive() -> None:
    """检测出的社区内部连边比例应远高于社区之间（Louvain 的基本目标）。

    用 5k 图而不是小图：小图每个社区仅几十个节点、随机抽样后社区内边很少，
    结构信号弱，检出的社区数会被分辨率参数主导；5k 图的社区内聚性才有统计意义。
    """
    graph = generate(node_count=2000, community_count=20, bridge_per_node=0.005)
    communities = detect_communities(graph.nodes, graph.edges)
    assert len(set(communities.values())) >= 2

    edges_by_community: dict[tuple[int, int], int] = Counter()
    for edge in graph.edges:
        source, target = edge["source"], edge["target"]
        pair = tuple(sorted((communities[source], communities[target])))
        edges_by_community[pair] += 1

    internal = sum(count for (left, right), count in edges_by_community.items() if left == right)
    external = sum(count for (left, right), count in edges_by_community.items() if left != right)
    assert internal > external * 3, (internal, external)


def test_detect_communities_no_edges_gives_singletons() -> None:
    nodes = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    result = detect_communities(nodes, [])
    assert len(set(result.values())) == 3


def test_detect_communities_empty_input() -> None:
    assert detect_communities([], []) == {}


def test_resolution_must_be_positive() -> None:
    with pytest.raises(ValueError, match="resolution"):
        detect_communities([{"id": "a"}], [], resolution=0)


# --------------------------------------------------------------------------- #
# 聚合与 LOD
# --------------------------------------------------------------------------- #
def test_aggregate_respects_max_nodes() -> None:
    graph = generate(node_count=600, community_count=30)
    communities = detect_communities(graph.nodes, graph.edges)
    nodes, edges, merged = aggregate(graph.nodes, graph.edges, communities, max_nodes=12)
    assert len(nodes) <= 12
    assert merged >= 0
    # 超边端点必须都是超节点
    ids = {node["id"] for node in nodes}
    assert all(edge["source"] in ids and edge["target"] in ids for edge in edges)


def test_aggregate_preserves_member_count() -> None:
    graph = generate(node_count=120, community_count=4)
    communities = detect_communities(graph.nodes, graph.edges)
    nodes, _, _ = aggregate(graph.nodes, graph.edges, communities, max_nodes=150)
    assert sum(node["member_count"] for node in nodes) == len(graph.nodes)


def test_apply_lod_keeps_top_weighted_edges() -> None:
    edges = [
        {"source": "a", "target": "b", "weight": 1.0},
        {"source": "b", "target": "c", "weight": 5.0},
        {"source": "a", "target": "c", "weight": 3.0},
    ]
    kept, dropped = apply_lod(edges, max_edges=2)
    assert [e["weight"] for e in kept] == [5.0, 3.0]
    assert dropped == 1


def test_apply_lod_negative_limit_rejected() -> None:
    with pytest.raises(ValueError, match="max_edges"):
        apply_lod([], max_edges=-1)


# --------------------------------------------------------------------------- #
# 端到端 spec 契约
# --------------------------------------------------------------------------- #
def test_small_graph_passes_through_without_aggregation() -> None:
    nodes = [{"id": "a"}, {"id": "b"}]
    edges = [("a", "b", 1.0)]
    direct = build_network_spec(nodes, [{"source": "a", "target": "b"}])
    large = build_large_graph_spec(nodes, edges)
    assert large.chart_type == direct.chart_type
    assert large.stats["aggregation_applied"] is False
    assert large.stats["n_total"] == large.stats["n_shown"] == 2
    assert large.stats["dropped_edges"] == 0


def test_large_graph_reports_honest_stats() -> None:
    graph = generate(node_count=5000, community_count=40)
    spec = build_large_graph_spec(graph.nodes, graph.edges)

    assert spec.stats["n_total"] == 5000
    assert spec.stats["n_shown"] <= DEFAULT_MAX_NODES
    assert spec.stats["n_edge_total"] == len(graph.edges)
    assert spec.stats["n_edge_shown"] <= DEFAULT_MAX_EDGES
    assert spec.stats["cluster_count"] >= 2
    assert spec.stats["aggregation_applied"] is True
    assert spec.warnings[0].startswith("已把 5000 个节点聚合成")


def test_large_graph_deterministic() -> None:
    graph = generate(node_count=800, community_count=12)
    first = build_large_graph_spec(graph.nodes, graph.edges)
    second = build_large_graph_spec(graph.nodes, graph.edges)
    assert first.stats == second.stats
    assert first.data == second.data


def test_node_zoom_samples_original_nodes() -> None:
    """node 视图是"按社区轮转抽出的原始节点"，不是 5k 全量（那会卡死）。"""
    graph = generate(node_count=5000, community_count=40)
    spec = build_large_graph_spec(graph.nodes, graph.edges, zoom="node")
    assert spec.stats["n_shown"] <= DEFAULT_MAX_NODES
    assert spec.stats["n_shown"] > 0
    assert spec.stats["aggregation_applied"] is False
    assert spec.stats["n_edge_shown"] <= DEFAULT_MAX_EDGES
    # node 视图的告警说的是 LOD 抽样，不是"已聚合"
    assert any("节点级视图" in warning for warning in spec.warnings)
    assert not any("聚合成" in warning for warning in spec.warnings)


def test_invalid_zoom_rejected() -> None:
    with pytest.raises(ValueError, match="zoom"):
        build_large_graph_spec([{"id": "a"}], [], zoom="galaxy")


@pytest.mark.slow
def test_5k_graph_completes_in_reasonable_time() -> None:
    graph = generate(node_count=5000, community_count=40)
    start = time.perf_counter()
    build_large_graph_spec(graph.nodes, graph.edges)
    elapsed = time.perf_counter() - start
    assert elapsed < 5.0, f"5k 图渲染耗时 {elapsed:.1f}s，超过 5s 预算"
