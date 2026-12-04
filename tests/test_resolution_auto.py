"""γ 自动选择（`select_resolution`）的行为测试。

判据不是"Q 最大"，而是"划分在 γ 上最稳定"。这两者在分辨率极限下会给出**相反**
的答案，所以测试必须锚定在"环形团簇"这种经典失败图上，而不是只看 5k 合成图
（那张图对 γ 完全不敏感，任何策略都得到 40，测不出差别）。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import pytest

from eval.gen_large_graph import generate
from viz.large_graph import (
    RESOLUTION_LADDER,
    _louvain,
    _partition_signature,
    build_large_graph_spec,
    detect_communities,
    select_resolution,
)


# --------------------------------------------------------------------------- #
# 构造图
# --------------------------------------------------------------------------- #
def _ring_of_cliques(
    cliques: int, size: int
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, int]]:
    """`cliques` 个完全图首尾相连成环 —— 分辨率极限的标准反例。

    γ=1 会把相邻两个团合并（Fortunato & Barthélemy 2007），且合并后的 Q **更高**，
    所以 argmax Q 稳定地选错；正确答案是每个团一个社区。
    """
    nodes: list[dict[str, str]] = []
    edges: list[dict[str, str]] = []
    truth: dict[str, int] = {}
    for clique in range(cliques):
        ids = [f"c{clique:02d}n{i}" for i in range(size)]
        for node_id in ids:
            nodes.append({"id": node_id})
            truth[node_id] = clique
        for left in range(size):
            for right in range(left + 1, size):
                edges.append({"source": ids[left], "target": ids[right]})
    for clique in range(cliques):
        edges.append({"source": f"c{clique:02d}n0", "target": f"c{(clique + 1) % cliques:02d}n0"})
    return nodes, edges, truth


def _purity(communities: dict[str, int], truth: dict[str, int]) -> float:
    """每个检出社区里占多数的真实团所占比例；1.0 = 完美还原。"""
    buckets: dict[int, Counter[int]] = defaultdict(Counter)
    for node_id, community in communities.items():
        buckets[community][truth[node_id]] += 1
    return sum(max(counter.values()) for counter in buckets.values()) / len(communities)


# --------------------------------------------------------------------------- #
# 核心行为：修好分辨率极限
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("cliques", "size"), [(30, 5), (60, 5), (100, 6)])
def test_auto_recovers_ring_of_cliques(cliques: int, size: int) -> None:
    nodes, edges, truth = _ring_of_cliques(cliques, size)
    choice = select_resolution(nodes, edges)

    assert len(set(choice.communities.values())) == cliques, "自动选择没有还原真实团数"
    assert _purity(choice.communities, truth) == 1.0, "社区与真实团不是一一对应"
    assert choice.resolution > 1.0, "γ=1 在这类图上必然合并，自动选择不该停在 1.0"


def test_fixed_default_would_merge_ring_cliques() -> None:
    """回归见证：固定 γ=1 就是错的，自动选择的存在理由。

    这个断言故意把"错误答案"写死。它是 15 而不是 30 —— 如果哪天 `_louvain` 的
    判据被改坏、γ=1 突然也能切出 30，这个测试会失败，提醒我们重新核对模块度增益。
    """
    nodes, edges, _truth = _ring_of_cliques(30, 5)
    merged = detect_communities(nodes, edges, resolution=1.0)
    assert len(set(merged.values())) == 15


def test_well_separated_graph_stays_on_default_resolution() -> None:
    """结构清楚的图不该被"自动"折腾：5k/40 那张图对 γ 不敏感，结果仍是 40。"""
    graph = generate(node_count=800, community_count=12)
    choice = select_resolution(graph.nodes, graph.edges)

    assert len(set(choice.communities.values())) == 12
    assert choice.resolution == 1.0, "平台跨过 1.0 时应停在默认值，不要跳到 4 或 16"
    assert choice.plateau_width > 0, "这张图在 0.5–16 上划分不变，平台宽度应 > 0"


def test_chosen_resolution_reproduces_its_partition() -> None:
    """stats 里的 γ 必须是"真的能复现这个划分"的那个，不能是平台中点之类的估计值。"""
    nodes, edges, _truth = _ring_of_cliques(30, 5)
    choice = select_resolution(nodes, edges)

    replay, _levels = _louvain(nodes, edges, resolution=choice.resolution, max_levels=8)
    assert _partition_signature(replay) == _partition_signature(choice.communities)


def test_selection_is_deterministic() -> None:
    nodes, edges, _truth = _ring_of_cliques(30, 5)
    first = select_resolution(nodes, edges)
    second = select_resolution(nodes, edges)

    assert first.resolution == second.resolution
    assert first.plateau_width == second.plateau_width
    assert _partition_signature(first.communities) == _partition_signature(second.communities)


def test_ladder_covers_default_and_is_sorted() -> None:
    assert list(RESOLUTION_LADDER) == sorted(RESOLUTION_LADDER)
    assert 1.0 in RESOLUTION_LADDER, "阶梯必须包含默认值，否则平局时无法停在默认行为上"
    assert all(gamma > 0 for gamma in RESOLUTION_LADDER)


# --------------------------------------------------------------------------- #
# stats 契约
# --------------------------------------------------------------------------- #
def test_stats_expose_resolution_evidence() -> None:
    nodes, edges, _truth = _ring_of_cliques(60, 5)
    spec = build_large_graph_spec(nodes, edges, max_nodes=30)

    assert spec.stats["louvain_resolution"] == 4.0
    assert spec.stats["louvain_resolution_policy"] == "auto"
    assert spec.stats["louvain_candidates"] == len(RESOLUTION_LADDER)
    assert spec.stats["louvain_plateau_width"] is not None
    # 证据之间要自洽：选中的社区数必须等于 cluster_count
    assert spec.stats["cluster_count"] == 60


def test_fixed_resolution_skips_scan() -> None:
    graph = generate(node_count=800, community_count=12)
    spec = build_large_graph_spec(graph.nodes, graph.edges, resolution=1.0)

    assert spec.stats["louvain_resolution_policy"] == "fixed"
    assert spec.stats["louvain_resolution"] == 1.0
    assert spec.stats["louvain_candidates"] == 1
    assert spec.stats["louvain_plateau_width"] is None, "没扫阶梯就不能编一个平台宽度"


def test_passthrough_reports_no_louvain() -> None:
    """小图直通没跑 Louvain：不能声称用了某个 γ。"""
    spec = build_large_graph_spec([{"id": "a"}, {"id": "b"}], [{"source": "a", "target": "b"}])
    assert spec.stats["louvain_resolution_policy"] == "none"
    assert spec.stats["louvain_resolution"] is None
    assert spec.stats["louvain_candidates"] == 0


@pytest.mark.parametrize("bad", [0, -1.5])
def test_non_positive_resolution_rejected_even_for_small_graph(bad: float) -> None:
    """小图也要报错：直通路径提前 return，晚校验会让同一份坏参数在小图上静默通过。"""
    with pytest.raises(ValueError, match="resolution 必须 > 0"):
        build_large_graph_spec(
            [{"id": "a"}, {"id": "b"}], [{"source": "a", "target": "b"}], resolution=bad
        )


def test_unknown_resolution_policy_rejected() -> None:
    with pytest.raises(ValueError, match="resolution 只能是"):
        build_large_graph_spec([{"id": "a"}, {"id": "b"}], [], resolution="median")


# --------------------------------------------------------------------------- #
# 端点
# --------------------------------------------------------------------------- #
def _nodes_payload(count: int) -> list[dict[str, str]]:
    return [{"id": f"n{index:04d}"} for index in range(count)]


def _post(client: Any, body: dict[str, Any]) -> Any:
    return client.post("/api/viz/large-graph", json=body)


def test_endpoint_defaults_to_auto(client: Any) -> None:
    nodes, edges, _truth = _ring_of_cliques(30, 5)
    response = _post(client, {"nodes": nodes, "edges": edges, "max_nodes": 30})

    assert response.status_code == 200
    stats = response.json()["data"]["spec"]["stats"]
    assert stats["louvain_resolution_policy"] == "auto"
    assert stats["louvain_resolution"] == 4.0
    assert stats["cluster_count"] == 30


def test_endpoint_accepts_fixed_resolution(client: Any) -> None:
    nodes, edges, _truth = _ring_of_cliques(30, 5)
    response = _post(client, {"nodes": nodes, "edges": edges, "max_nodes": 30, "resolution": 1.0})

    assert response.status_code == 200
    stats = response.json()["data"]["spec"]["stats"]
    assert stats["louvain_resolution_policy"] == "fixed"
    assert stats["cluster_count"] == 15, "固定 1.0 必须忠实复现旧的（合并）结果"


@pytest.mark.parametrize("bad", [0, -1.0, "median"])
def test_endpoint_rejects_invalid_resolution(client: Any, bad: Any) -> None:
    response = _post(client, {"nodes": _nodes_payload(3), "edges": [], "resolution": bad})
    assert response.status_code == 422
