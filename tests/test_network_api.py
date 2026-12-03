"""tests/test_network_api.py — `/api/viz/network/{pathway_id}` 集成测试。

走真实 FastAPI + 真实 SQLite：拓扑从数据库读、布局在内存算、响应走统一信封。
"""

from __future__ import annotations

from typing import Any

import pytest

from db_models import Gene, Pathway, PathwayEdge, PathwayNode

pytestmark = pytest.mark.integration


def _seed_pathway(session: Any, *, with_topology: bool) -> None:
    """建一条通路；``with_topology=False`` 时只建通路与基因（走二部图兜底）。"""
    session.add(
        Pathway(
            id="hsa04115",
            name="p53 signaling pathway",
            category="Cellular Processes",
            organism="hsa",
            gene_count=2,
        )
    )
    session.add_all(
        [
            Gene(symbol="TP53", name="tumor protein p53", pathway_id="hsa04115"),
            Gene(symbol="MDM2", name="MDM2 proto-oncogene", pathway_id="hsa04115"),
        ]
    )
    if with_topology:
        session.add_all(
            [
                PathwayNode(
                    pathway_id="hsa04115",
                    entry_id="10",
                    kegg_ids="hsa:472",
                    name="ATM",
                    node_type="gene",
                    x=100.0,
                    y=200.0,
                ),
                PathwayNode(
                    pathway_id="hsa04115",
                    entry_id="9",
                    kegg_ids="hsa:7157",
                    name="TP53",
                    node_type="gene",
                    x=300.0,
                    y=200.0,
                ),
            ]
        )
        session.add(
            PathwayEdge(
                pathway_id="hsa04115",
                src_entry="10",
                dst_entry="9",
                rel_type="PPrel",
                subtype="activation",
            )
        )
    session.commit()


def test_network_endpoint_renders_stored_topology(client: Any, db_session: Any) -> None:
    # Arrange
    _seed_pathway(db_session, with_topology=True)

    # Act
    response = client.get("/api/viz/network/hsa04115")

    # Assert
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    spec = body["data"]
    assert spec["chart_type"] == "network"
    assert spec["mode"] == "2d"
    assert spec["encoding"]["title"] == "p53 signaling pathway"
    assert spec["stats"]["source"] == "kgml"
    assert spec["stats"]["node_count"] == 2
    assert spec["stats"]["edge_count"] == 1
    assert spec["stats"]["layout"] == "auto"


def test_network_endpoint_returns_404_for_unknown_pathway(client: Any) -> None:
    # Act
    response = client.get("/api/viz/network/hsa99999")

    # Assert
    assert response.status_code == 404
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "NOT_FOUND"
    assert body["error"]["detail"]["pathway_id"] == "hsa99999"


def test_network_endpoint_falls_back_to_bipartite(client: Any, db_session: Any) -> None:
    # Arrange：只有通路与基因，没有 KGML 拓扑
    _seed_pathway(db_session, with_topology=False)

    # Act
    response = client.get("/api/viz/network/hsa04115")

    # Assert
    assert response.status_code == 200
    spec = response.json()["data"]
    assert spec["stats"]["source"] == "bipartite"
    assert spec["stats"]["node_count"] == 3  # 1 个通路枢纽 + 2 个基因
    assert any("二部图" in warning for warning in spec["warnings"])


def test_network_endpoint_downgrades_3d(client: Any, db_session: Any) -> None:
    # Arrange
    _seed_pathway(db_session, with_topology=True)

    # Act
    response = client.get("/api/viz/network/hsa04115?mode=3d")

    # Assert
    assert response.status_code == 200
    spec = response.json()["data"]
    assert spec["mode"] == "2d"
    assert any("3D" in warning for warning in spec["warnings"])


def test_network_endpoint_rejects_out_of_range_iterations(client: Any, db_session: Any) -> None:
    # Arrange
    _seed_pathway(db_session, with_topology=True)

    # Act
    response = client.get("/api/viz/network/hsa04115?iterations=1")

    # Assert
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
