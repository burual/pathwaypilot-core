"""tests/test_semantic_zoom.py — 语义缩放的服务端契约。

前端语义缩放要成立，服务端必须保证三件事，这里逐条钉住：

* **簇索引与画面同源**：`clusters[i].member_ids` 并起来正好是全部节点，
  且 `clusters[i].x/y` 就是 `spec.data.nodes` 里那个超节点的坐标 —— 否则
  "点开的就是我看到的那个点"只是巧合；
* **没有聚合就没有第二层**：小图直通、`zoom=node` 时 `clusters` 必须为空，
  不能让前端点开一个不存在的簇；
* **诚实性字段齐全**：`n_total / n_shown / cluster_count / aggregation_applied /
  zoom_level` 一个都不能少（§4.3 的验收要求）。
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from eval.gen_large_graph import generate
from viz.large_graph import build_large_graph_layers, build_large_graph_spec

pytestmark = pytest.mark.integration


def _payload(node_count: int = 400, community_count: int = 10, **extra: Any) -> dict[str, Any]:
    """合成图 → JSON 友好的 payload（`genes` 是 frozenset，JSON 里必须是数组）。"""
    graph = generate(node_count=node_count, community_count=community_count)
    nodes = [
        {
            key: (sorted(value) if isinstance(value, frozenset) else value)
            for key, value in node.items()
        }
        for node in graph.nodes
    ]
    return {"nodes": nodes, "edges": graph.edges, **extra}


def _post(client: Any, body: dict[str, Any]) -> httpx.Response:
    return client.post("/api/viz/large-graph", json=body)


# --------------------------------------------------------------------------- #
# 层级结构（纯函数）
# --------------------------------------------------------------------------- #
def test_clusters_cover_every_node_exactly_once() -> None:
    """簇索引是"全部节点"的一个划分，不是抽样也不是副本。"""
    payload = _payload()
    spec, clusters = build_large_graph_layers(payload["nodes"], payload["edges"])

    assert len(clusters) == spec.stats["n_shown"]
    members = [node_id for cluster in clusters for node_id in cluster["member_ids"]]
    assert len(members) == len(set(members)), "同一节点出现在两个簇里，展开会重复计数"
    assert set(members) == {str(node["id"]) for node in payload["nodes"]}
    assert sum(cluster["member_count"] for cluster in clusters) == len(payload["nodes"])


def test_cluster_anchor_matches_rendered_supernode() -> None:
    """簇的 x/y 必须等于画面上那个超节点的坐标（展开动画的起点）。"""
    payload = _payload()
    spec, clusters = build_large_graph_layers(payload["nodes"], payload["edges"])
    rendered = {node["id"]: node for node in spec.data["nodes"]}

    for cluster in clusters:
        node = rendered[cluster["id"]]
        assert cluster["x"] == pytest.approx(node["x"])
        assert cluster["y"] == pytest.approx(node["y"])
        assert cluster["label"] == node["label"]


def test_max_nodes_boundary_keeps_every_node_in_some_cluster() -> None:
    """`max_nodes` 卡到社区数以下时，小社区应并入残差组而不是被悄悄丢掉。"""
    payload = _payload(node_count=600, community_count=12)
    spec, clusters = build_large_graph_layers(payload["nodes"], payload["edges"], max_nodes=4)

    assert len(clusters) <= 4
    assert spec.stats["merged_communities"] >= 1
    members = {node_id for cluster in clusters for node_id in cluster["member_ids"]}
    assert members == {str(node["id"]) for node in payload["nodes"]}


def test_small_graph_passthrough_has_no_second_layer() -> None:
    """不超过视觉容量的图直通渲染，没有可展开的簇。"""
    payload = _payload(node_count=40, community_count=4)
    spec, clusters = build_large_graph_layers(payload["nodes"], payload["edges"])

    assert clusters == []
    assert spec.stats["aggregation_applied"] is False
    assert spec.stats["n_shown"] == len(payload["nodes"])


def test_node_zoom_has_no_second_layer() -> None:
    payload = _payload(node_count=800, community_count=8)
    spec, clusters = build_large_graph_layers(
        payload["nodes"], payload["edges"], zoom="node", max_nodes=60
    )

    assert clusters == []
    assert spec.stats["zoom_level"] == "node"
    assert spec.stats["n_shown"] <= 60


def test_build_large_graph_spec_remains_compatible() -> None:
    """旧入口仍返回 VizSpec，不因新接口改动而破坏既有调用方。"""
    payload = _payload()
    spec = build_large_graph_spec(payload["nodes"], payload["edges"])
    assert spec.stats["aggregation_applied"] is True
    assert spec.chart_type.value == "network"


def test_aggregated_edges_expose_weight_plain_edges_do_not() -> None:
    """超边的 weight 是原始边数（前端据此分线宽档）；普通边为 null。"""
    payload = _payload(node_count=600, community_count=8)
    spec, _clusters = build_large_graph_layers(payload["nodes"], payload["edges"])
    weights = [edge["weight"] for edge in spec.data["edges"]]
    assert weights, "聚合视图应当有超边"
    assert all(weight is not None and weight >= 1 for weight in weights)

    plain_payload = _payload(node_count=20, community_count=2)
    plain, _ = build_large_graph_layers(plain_payload["nodes"], plain_payload["edges"])
    assert all(edge["weight"] is None for edge in plain.data["edges"])


# --------------------------------------------------------------------------- #
# 端点契约
# --------------------------------------------------------------------------- #
def test_endpoint_returns_spec_and_clusters(client: Any) -> None:
    response = _post(client, _payload(node_count=600, community_count=10))
    assert response.status_code == 200

    body = response.json()
    assert body["success"] is True
    data = body["data"]
    assert data["spec"]["chart_type"] == "network"
    assert len(data["clusters"]) == data["spec"]["stats"]["n_shown"]
    assert body["meta"]["expandable"] == len(data["clusters"])


def test_endpoint_reports_honest_stats(client: Any) -> None:
    response = _post(client, _payload(node_count=600, community_count=10))
    stats = response.json()["data"]["spec"]["stats"]

    for key in (
        "n_total",
        "n_shown",
        "n_edge_total",
        "n_edge_shown",
        "cluster_count",
        "aggregation_applied",
        "zoom_level",
    ):
        assert key in stats, f"缺少诚实性字段 {key}"
    assert stats["n_total"] == 600
    assert stats["n_shown"] < stats["n_total"]
    assert stats["aggregation_applied"] is True
    warnings = response.json()["data"]["spec"]["warnings"]
    assert any("聚合" in warning for warning in warnings), "必须在 warnings 里说明这是聚合视图"


def test_endpoint_rejects_invalid_payload(client: Any) -> None:
    assert _post(client, {"nodes": [], "edges": []}).status_code == 422
    assert _post(client, {"nodes": [{"id": "a"}], "zoom": "galaxy"}).status_code == 422
    assert _post(client, {"nodes": [{"id": "a"}], "max_nodes": 0}).status_code == 422
    assert _post(client, {"nodes": [{"id": "a"}], "bundle": 1.5}).status_code == 422


def test_expanded_cluster_renders_through_render_endpoint(client: Any) -> None:
    """前端展开路径：用 member_ids 筛子图 → /api/viz/render 出节点级网络图。"""
    payload = _payload(node_count=600, community_count=10)
    clusters = _post(client, payload).json()["data"]["clusters"]
    cluster = clusters[0]
    members = set(cluster["member_ids"])

    nodes = [node for node in payload["nodes"] if str(node["id"]) in members]
    edges = [
        edge for edge in payload["edges"] if edge["source"] in members and edge["target"] in members
    ]
    response = client.post(
        "/api/viz/render",
        json={
            "chart_type": "network",
            "mode": "2d",
            "data": {"nodes": nodes, "edges": edges},
            "encoding": {"layout": "force", "iterations": 60, "label_top_n": 10},
        },
    )

    assert response.status_code == 200
    spec = response.json()["data"]
    assert len(spec["data"]["nodes"]) == cluster["member_count"]
    assert spec["stats"]["node_count"] == cluster["member_count"]
