"""evals/tests — 边捆绑（P3.2）的几何与契约测试。

事件顺序很重要：先钉"端点不动"，再谈"线条靠拢"。边捆绑如果挪了端点，
图就不再是那张图 —— 所以端点逐位相等是第一条断言，而不是最后一条。
"""

from __future__ import annotations

import math

import pytest

from viz.bundling import (
    DEFAULT_BUNDLE_SEGMENTS,
    DEFAULT_HUB_COUNT,
    bundle_edges,
    hub_groups,
)
from viz.large_graph import build_large_graph_spec
from viz.network import build_network_spec

Point = tuple[float, float]


def _mean_pairwise(points: list[Point]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for index, left in enumerate(points):
        for right in points[index + 1 :]:
            total += math.hypot(left[0] - right[0], left[1] - right[1])
            pairs += 1
    return total / pairs


def _two_blocks() -> tuple[dict[str, Point], list[tuple[str, str]], dict[str, int]]:
    """两个 3×1 竖直条带，条带间全连接：直线中点沿 y 摊开，捆绑后应收拢。"""
    positions: dict[str, Point] = {}
    for index in range(3):
        positions[f"a{index}"] = (0.0, index * 20.0)
        positions[f"b{index}"] = (100.0, index * 20.0)
    links = [(f"a{i}", f"b{j}") for i in range(3) for j in range(3)]
    groups = {node: (0 if node.startswith("a") else 1) for node in positions}
    return positions, links, groups


def test_strength_zero_matches_straight_segments() -> None:
    positions, links, groups = _two_blocks()
    result = bundle_edges(positions, links, strength=0.0, groups=groups)
    assert result.bundled == 0
    assert result.straight == len(links)
    for polyline, (source, target) in zip(result.polylines, links, strict=True):
        assert polyline == (positions[source], positions[target])


def test_endpoints_are_preserved_exactly() -> None:
    """端点必须逐位相同 —— 捆绑只改中间走法，不改"连到谁"。"""
    positions, links, groups = _two_blocks()
    result = bundle_edges(positions, links, strength=0.6, groups=groups)
    for polyline, (source, target) in zip(result.polylines, links, strict=True):
        assert polyline[0] == positions[source]
        assert polyline[-1] == positions[target]


def test_polyline_point_count() -> None:
    positions, links, groups = _two_blocks()
    result = bundle_edges(positions, links, strength=0.5, segments=8, groups=groups)
    assert len(result.polylines[0]) == 9  # segments + 1
    assert all(len(polyline) == 9 for polyline in result.polylines)


def test_intra_group_edges_stay_straight() -> None:
    """同组边不该被拉向本组质心（那会变成以质心为心的星形假结构）。"""
    positions = {"a0": (0.0, 0.0), "a1": (10.0, 0.0), "b0": (100.0, 0.0)}
    links = [("a0", "a1"), ("a0", "b0")]
    groups = {"a0": 0, "a1": 0, "b0": 1}
    result = bundle_edges(positions, links, strength=0.8, groups=groups)
    assert result.polylines[0] == (positions["a0"], positions["a1"])
    assert result.straight == 1
    assert result.bundled == 1
    assert len(result.polylines[1]) > 2


def test_curve_moves_toward_anchor() -> None:
    """跨组边中点应向"两组质心的中点"靠拢，这是"成束"的几何来源。"""
    positions = {"a0": (0.0, 0.0), "a1": (0.0, 10.0), "b0": (100.0, 0.0), "b1": (100.0, 10.0)}
    groups = {"a0": 0, "a1": 0, "b0": 1, "b1": 1}
    links = [("a0", "b0")]
    anchor = (50.0, 5.0)  # (centroid0 + centroid1) / 2
    result = bundle_edges(positions, links, strength=0.8, groups=groups)
    middle = result.polylines[0][len(result.polylines[0]) // 2]
    chord_middle = (50.0, 0.0)
    assert math.hypot(middle[0] - anchor[0], middle[1] - anchor[1]) < math.hypot(
        chord_middle[0] - anchor[0], chord_middle[1] - anchor[1]
    )


def test_bundling_reduces_midpoint_dispersion() -> None:
    """同一对分组之间的多条边，中点离散度必须显著下降（否则"捆绑"没发生）。"""
    positions, links, groups = _two_blocks()
    result = bundle_edges(positions, links, strength=0.45, groups=groups)
    bundled_middles = [polyline[len(polyline) // 2] for polyline in result.polylines]
    straight_middles = [
        ((positions[u][0] + positions[v][0]) / 2, (positions[u][1] + positions[v][1]) / 2)
        for u, v in links
    ]
    assert _mean_pairwise(bundled_middles) < _mean_pairwise(straight_middles) * 0.75


def test_strength_monotonic_in_bending() -> None:
    """强度越大越贴锚点：中点离锚点更近，不能忽远忽近。"""
    positions, links, groups = _two_blocks()
    anchor = (50.0, 20.0)
    distances = []
    for strength in (0.2, 0.5, 0.9):
        result = bundle_edges(positions, links, strength=strength, groups=groups)
        middle = result.polylines[0][len(result.polylines[0]) // 2]
        distances.append(math.hypot(middle[0] - anchor[0], middle[1] - anchor[1]))
    assert distances[0] > distances[1] > distances[2]


def test_deterministic_and_order_independent() -> None:
    positions, links, groups = _two_blocks()
    first = bundle_edges(positions, links, strength=0.5, groups=groups)
    second = bundle_edges(positions, links, strength=0.5, groups=groups)
    assert first.polylines == second.polylines
    # 分组字典的插入顺序不该影响结果
    reordered = dict(reversed(list(groups.items())))
    third = bundle_edges(positions, links, strength=0.5, groups=reordered)
    assert third.polylines == first.polylines


def test_hub_groups_is_deterministic_and_self_contained() -> None:
    positions, links, _ = _two_blocks()
    groups = hub_groups(positions, links, hub_count=2)
    assert len(set(groups.values())) == 2
    assert groups == hub_groups(positions, links, hub_count=2)
    # 枢纽自己归自己，且编号来自排序后的下标（与输入顺序无关）
    reversed_links = list(reversed(links))
    assert hub_groups(positions, reversed_links, hub_count=2) == groups


def test_hub_groups_default_count() -> None:
    positions = {f"n{index}": (float(index), 0.0) for index in range(20)}
    links = [("n0", f"n{index}") for index in range(1, 20)]
    groups = hub_groups(positions, links)
    assert len({groups[node] for node in positions}) == DEFAULT_HUB_COUNT


def test_default_segments_constant_is_used() -> None:
    positions, links, groups = _two_blocks()
    result = bundle_edges(positions, links, strength=0.3, groups=groups)
    assert len(result.polylines[0]) == DEFAULT_BUNDLE_SEGMENTS + 1


def test_bundle_falls_back_to_hubs_when_groups_missing() -> None:
    positions, links, _ = _two_blocks()
    result = bundle_edges(positions, links, strength=0.4)
    # 节点只有 6 个，枢纽数按 min(hub_count, 节点数) 收敛
    assert result.group_count == min(DEFAULT_HUB_COUNT, len(positions))
    assert result.bundled + result.straight == len(links)


@pytest.mark.parametrize("strength", [-0.1, 1.1, 2.0])
def test_invalid_strength_raises(strength: float) -> None:
    positions, links, groups = _two_blocks()
    with pytest.raises(ValueError):
        bundle_edges(positions, links, strength=strength, groups=groups)


def test_invalid_segments_raises() -> None:
    positions, links, groups = _two_blocks()
    with pytest.raises(ValueError):
        bundle_edges(positions, links, strength=0.5, segments=0, groups=groups)


def test_missing_position_raises() -> None:
    positions, _links, groups = _two_blocks()
    with pytest.raises(KeyError):
        bundle_edges(positions, [("a0", "ghost")], strength=0.5, groups=groups)


# --------------------------------------------------------------------------- #
# 与 build_network_spec 的契约
# --------------------------------------------------------------------------- #


def _small_graph() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    nodes: list[dict[str, object]] = [
        {"id": f"n{index}", "label": f"N{index}", "kind": "pathway"} for index in range(8)
    ]
    edges: list[dict[str, object]] = [
        {"source": f"n{index}", "target": f"n{(index + 1) % 8}", "relation": "overlap"}
        for index in range(8)
    ]
    edges.append({"source": "n0", "target": "n4", "relation": "overlap"})
    return nodes, edges


def test_spec_off_by_default_keeps_straight_lines() -> None:
    nodes, edges = _small_graph()
    spec = build_network_spec(nodes, edges)
    trace = spec.data["traces"][0]
    assert len(trace["x"]) == 3 * len(spec.data["edges"])  # 两点 + 分隔符
    assert spec.stats["edge_bundle"]["applied"] is False
    assert spec.stats["edge_bundle"]["bundled_edges"] == 0


def test_spec_hover_text_is_aligned_per_point() -> None:
    """旧实现把文案堆在数组开头，第 2 个点会取到下一条边的说明。逐点重复才对。"""
    nodes, edges = _small_graph()
    spec = build_network_spec(nodes, edges, bundle=0.5)
    trace = spec.data["traces"][0]
    xs, texts = trace["x"], trace["text"]
    assert len(texts) == len(xs)

    index = 0
    for edge in spec.data["edges"]:
        start = index
        while xs[index] is not None:
            index += 1
        labels = texts[start:index]
        assert len(set(labels)) == 1, "同一条边的每个点应挂同一段说明"
        assert labels[0].startswith(f"{edge['source']} → {edge['target']}")
        assert texts[index] == ""  # 分隔点不挂文案
        index += 1


def test_spec_stats_account_for_every_edge() -> None:
    nodes, edges = _small_graph()
    spec = build_network_spec(nodes, edges, bundle=0.4)
    bundle_stats = spec.stats["edge_bundle"]
    assert bundle_stats["applied"] is True
    assert (
        bundle_stats["bundled_edges"] + bundle_stats["straight_edges"] == spec.stats["edge_count"]
    )
    assert bundle_stats["segments"] == DEFAULT_BUNDLE_SEGMENTS
    assert any("捆绑" in warning for warning in spec.warnings)
    # ⚠️ 布局指标描述的是直线骨架，捆绑后不得被解读为"交叉更少"
    assert "crossings_per_1k_pairs" in spec.stats


def test_spec_bundle_groups_are_honoured() -> None:
    nodes, edges = _small_graph()
    groups = {f"n{index}": index % 2 for index in range(8)}
    spec = build_network_spec(nodes, edges, bundle=0.5, bundle_groups=groups)
    assert spec.stats["edge_bundle"]["group_count"] == 2


def test_large_graph_bundles_only_node_zoom() -> None:
    from eval.gen_large_graph import generate

    # 必须显式加密桥边（bridge_per_node=0.05）：多层 Louvain 把这张图切得很干净
    # （400 节点 6 社区，默认桥边密度下全图只有 4 条跨社区边，且都不在抽样的
    # 150 个可见节点里），而捆绑**只弯跨组的边**、同组内保持直线 —— 不加桥边时
    # `bundled_edges` 为 0 是正确行为，断言会变成在检查一个不存在的前提。
    graph = generate(node_count=400, community_count=6, bridge_per_node=0.05)
    node_spec = build_large_graph_spec(graph.nodes, graph.edges, zoom="node")
    community_spec = build_large_graph_spec(graph.nodes, graph.edges)
    assert node_spec.stats["edge_bundle"]["applied"] is True
    assert node_spec.stats["edge_bundle"]["bundled_edges"] > 0
    # 社区视图的超节点本身就是一束原始边，再捆绑没有信息增益
    assert community_spec.stats["edge_bundle"]["applied"] is False
