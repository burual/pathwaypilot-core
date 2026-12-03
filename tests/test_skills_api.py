"""tests/test_skills_api.py — /api/viz 与 /api/skills 的 HTTP 行为测试。

只打真实 FastAPI 应用，但**不需要数据库**：可视化路由是纯计算，
没有 repository / session 依赖。
"""

from __future__ import annotations

from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def viz_client() -> Iterator[TestClient]:
    """独立于集成测试的轻量客户端（不建内存库）。"""
    with TestClient(create_app()) as client:
        yield client


# --------------------------------------------------------------------------- #
# /api/viz
# --------------------------------------------------------------------------- #
def test_list_charts_returns_supported_types(viz_client: TestClient) -> None:
    # Act
    response = viz_client.get("/api/viz/charts")

    # Assert
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    charts = {item["chart_type"]: item for item in body["data"]["charts"]}
    assert charts["volcano"]["implemented"] is True
    assert charts["embedding"]["modes"] == ["2d", "3d"]
    assert charts["network"]["implemented"] is True
    assert charts["network"]["modes"] == ["2d"]


def test_render_volcano_returns_viz_spec(viz_client: TestClient) -> None:
    # Act
    response = viz_client.post(
        "/api/viz/render",
        json={
            "chart_type": "volcano",
            "mode": "2d",
            "data": {"log2FoldChange": [2.5, -2.0], "padj": [0.001, 0.01]},
        },
    )

    # Assert
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["chart_type"] == "volcano"
    assert data["stats"]["total"] == 2
    assert data["stats"]["up"] == 1
    assert data["stats"]["down"] == 1


def test_render_embedding_3d_returns_scatter3d(viz_client: TestClient) -> None:
    # Act
    response = viz_client.post(
        "/api/viz/render",
        json={
            "chart_type": "embedding",
            "mode": "3d",
            "data": {"coords": [[1, 2, 3], [4, 5, 6]]},
        },
    )

    # Assert
    assert response.status_code == 200
    spec = response.json()["data"]
    assert spec["mode"] == "3d"
    assert spec["data"]["traces"][0]["type"] == "scatter3d"


def test_render_invalid_cutoff_returns_422_envelope(viz_client: TestClient) -> None:
    # Act
    response = viz_client.post(
        "/api/viz/render",
        json={
            "chart_type": "volcano",
            "data": {"log2FoldChange": [1.0], "padj": [0.01]},
            "encoding": {"padj_cutoff": 2},
        },
    )

    # Assert
    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"


# --------------------------------------------------------------------------- #
# /api/skills
# --------------------------------------------------------------------------- #
def test_openai_tools_contains_registered_capabilities(viz_client: TestClient) -> None:
    # Act
    response = viz_client.get("/api/skills/openai.json")

    # Assert
    assert response.status_code == 200
    tools = response.json()["data"]["tools"]
    names = {tool["function"]["name"] for tool in tools}
    assert {"render_chart", "render_network", "describe_dataset", "suggest_chart"} <= names


def test_prompt_exports_system_rules(viz_client: TestClient) -> None:
    # Act
    response = viz_client.get("/api/skills/prompt.md")

    # Assert
    assert response.status_code == 200
    prompt = response.json()["data"]["prompt"]
    assert "render_chart" in prompt
    assert "describe_dataset" in prompt


def test_execute_render_chart_runs_core_algorithm(viz_client: TestClient) -> None:
    # Act
    response = viz_client.post(
        "/api/skills/execute",
        json={
            "name": "render_chart",
            "arguments": {
                "chart_type": "heatmap",
                "mode": "3d",
                "data": {"matrix": [[1, 2], [3, 4]]},
            },
        },
    )

    # Assert
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["name"] == "render_chart"
    assert data["result"]["data"]["traces"][0]["type"] == "surface"


def test_execute_render_network_returns_network_spec(viz_client: TestClient) -> None:
    # Act
    response = viz_client.post(
        "/api/skills/execute",
        json={
            "name": "render_network",
            "arguments": {
                "nodes": [
                    {"id": "a", "label": "ATM", "x": 0, "y": 0},
                    {"id": "b", "label": "TP53", "x": 10, "y": 10},
                ],
                "edges": [{"source": "a", "target": "b", "subtype": "activation"}],
            },
        },
    )

    # Assert
    assert response.status_code == 200
    result = response.json()["data"]["result"]
    assert result["chart_type"] == "network"
    assert result["stats"]["node_count"] == 2
    assert result["stats"]["edge_count"] == 1


def test_execute_unknown_capability_returns_422(viz_client: TestClient) -> None:
    # Act
    response = viz_client.post(
        "/api/skills/execute",
        json={"name": "does_not_exist", "arguments": {}},
    )

    # Assert
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert "does_not_exist" in body["error"]["detail"]["name"]


def test_execute_invalid_arguments_returns_422(viz_client: TestClient) -> None:
    # Act：缺少必填的 data
    response = viz_client.post(
        "/api/skills/execute",
        json={"name": "render_chart", "arguments": {"chart_type": "volcano"}},
    )

    # Assert
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


# --------------------------------------------------------------------------- #
# 回归：数据错误必须是 422，不能被打成 500
# --------------------------------------------------------------------------- #
def test_render_heatmap_with_null_and_zscore_false_is_ok(viz_client: TestClient) -> None:
    """回归：曾因 `float(None)` 抛 TypeError 落到 `except Exception` → 500。"""
    response = viz_client.post(
        "/api/viz/render",
        json={
            "chart_type": "heatmap",
            "data": {"matrix": [[1.0, None]]},
            "encoding": {"zscore": False},
        },
    )

    assert response.status_code == 200
    assert response.json()["data"]["data"]["traces"][0]["z"] == [[1.0, None]]


@pytest.mark.parametrize(
    "payload",
    [
        {"chart_type": "volcano", "data": {"log2FoldChange": [1.0], "padj": [-0.1]}},
        {"chart_type": "volcano", "data": {"log2FoldChange": [1.0], "padj": [1.5]}},
        {"chart_type": "heatmap", "data": {"matrix": [["x", 1.0]]}},
        {"chart_type": "embedding", "data": {"coords": [["a", "b"]]}},
        {
            "chart_type": "network",
            "data": {"nodes": [{"id": "a"}, {"id": "b"}], "edges": []},
            "encoding": {"iterations": 100000},
        },
    ],
)
def test_render_maps_bad_numeric_input_to_422(viz_client: TestClient, payload: dict) -> None:
    response = viz_client.post("/api/viz/render", json=payload)

    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"


def test_render_treats_null_encoding_options_as_default(viz_client: TestClient) -> None:
    """回归：`encoding.padj_cutoff: null` 曾因 `float(None)` 抛 TypeError → 500。

    `null` 的语义是"没提供"（用默认值），不是"非法"也不是"关掉"。
    同一批还覆盖 iterations / label_top_n / zscore 三个开关。
    """
    volcano = viz_client.post(
        "/api/viz/render",
        json={
            "chart_type": "volcano",
            "data": {"log2FoldChange": [1.0], "padj": [0.01]},
            "encoding": {"padj_cutoff": None, "lfc_cutoff": None},
        },
    )
    network = viz_client.post(
        "/api/viz/render",
        json={
            "chart_type": "network",
            "data": {"nodes": [{"id": "a"}, {"id": "b"}], "edges": []},
            "encoding": {"iterations": None, "label_top_n": None},
        },
    )
    heatmap = viz_client.post(
        "/api/viz/render",
        json={
            "chart_type": "heatmap",
            "data": {"matrix": [[1, 2], [3, 4]]},
            "encoding": {"zscore": None},
        },
    )

    assert volcano.status_code == 200
    assert volcano.json()["data"]["stats"]["padj_cutoff"] == 0.05
    assert network.status_code == 200
    # zscore: null ≠ false —— 默认仍然做 z-score（数值含义不能被"空值"悄悄改掉）
    assert heatmap.status_code == 200
    assert heatmap.json()["data"]["stats"]["zscore"] is True


def test_render_rejects_unparsable_numeric_encoding(viz_client: TestClient) -> None:
    response = viz_client.post(
        "/api/viz/render",
        json={
            "chart_type": "volcano",
            "data": {"log2FoldChange": [1.0], "padj": [0.01]},
            "encoding": {"padj_cutoff": "abc"},
        },
    )

    assert response.status_code == 422
    assert "encoding.padj_cutoff" in response.json()["message"]
