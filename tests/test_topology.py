"""tests/test_topology.py — 拓扑仓储测试（真实 SQLite 语义，不 mock session）。

覆盖三件事：
1. 整通路替换的往返与幂等（重复导入不累积、旧数据被清掉）；
2. 空结果的语义（空不是错误，`has_layout` 必须为 False）；
3. 二部图兜底：用 `genes.pathway_id` 现算，且**不写库**。
"""

from __future__ import annotations

import pytest

from db_models import Gene, Pathway
from repositories.topology_repository import PathwayTopologyRepository
from sources.kegg import parse_kgml, to_schemas

# 两条基因、一条激活关系的最小通路
_SMALL_KGML = """<?xml version="1.0"?>
<pathway name="path:hsa04115" org="hsa" number="04115" title="p53 signaling pathway">
    <entry id="1" name="hsa:7157" type="gene">
        <graphics name="TP53, P53" x="10" y="20" width="46" height="17"/>
    </entry>
    <entry id="2" name="hsa:4193" type="gene">
        <graphics name="MDM2" x="100" y="120" width="46" height="17"/>
    </entry>
    <relation entry1="1" entry2="2" type="PPrel">
        <subtype name="activation" value="--&gt;"/>
    </relation>
</pathway>
"""


def _payload():
    """解析样本并转成契约（节点列表, 边列表）。"""
    return to_schemas(parse_kgml(_SMALL_KGML))


# --------------------------------------------------------------------------- #
# 1) 整通路替换
# --------------------------------------------------------------------------- #
def test_replace_then_get_returns_persisted_subgraph(in_memory_session) -> None:
    # Arrange
    repo = PathwayTopologyRepository(in_memory_session)
    nodes, edges = _payload()

    # Act
    graph = repo.replace_pathway("hsa04115", nodes, edges)

    # Assert
    assert graph.pathway_id == "hsa04115"
    assert graph.node_count == 2
    assert graph.edge_count == 1
    assert graph.source == "kgml"
    assert graph.has_layout is True  # KEGG 原生坐标齐全
    assert graph.nodes[0].id is not None  # 已落库
    assert graph.nodes[0].name == "TP53"
    assert graph.edges[0].subtype == "activation"


def test_replace_is_idempotent(in_memory_session) -> None:
    # Arrange
    repo = PathwayTopologyRepository(in_memory_session)
    nodes, edges = _payload()

    # Act：连续导入两次
    repo.replace_pathway("hsa04115", nodes, edges)
    graph = repo.replace_pathway("hsa04115", nodes, edges)

    # Assert：不能累积成 4 节点 / 2 边
    assert graph.node_count == 2
    assert graph.edge_count == 1


def test_replace_drops_stale_rows(in_memory_session) -> None:
    # Arrange：先导入完整版本
    repo = PathwayTopologyRepository(in_memory_session)
    nodes, edges = _payload()
    repo.replace_pathway("hsa04115", nodes, edges)

    # Act：新版只剩一个节点、没有边（模拟 KGML 改版删条目）
    graph = repo.replace_pathway("hsa04115", nodes[:1], [])

    # Assert：旧节点与旧边必须被清掉，不能留孤儿边
    assert graph.node_count == 1
    assert graph.edge_count == 0
    assert graph.nodes[0].name == "TP53"


def test_replace_isolates_pathways(in_memory_session) -> None:
    # Arrange
    repo = PathwayTopologyRepository(in_memory_session)
    nodes, edges = _payload()

    # Act：两个通路各导入一次
    repo.replace_pathway("hsa04115", nodes, edges)
    repo.replace_pathway("hsa00010", nodes, edges)

    # Assert：互不影响
    assert repo.get_subgraph("hsa04115").node_count == 2
    assert repo.get_subgraph("hsa00010").node_count == 2


# --------------------------------------------------------------------------- #
# 2) 空结果与存在性
# --------------------------------------------------------------------------- #
def test_get_subgraph_of_unknown_pathway_is_empty_not_error(in_memory_session) -> None:
    # Arrange
    repo = PathwayTopologyRepository(in_memory_session)

    # Act
    graph = repo.get_subgraph("hsa99999")

    # Assert：空结果不是异常，且不能声称"有布局"
    assert graph.node_count == 0
    assert graph.edge_count == 0
    assert graph.has_layout is False


def test_has_topology_reflects_import_state(in_memory_session) -> None:
    # Arrange
    repo = PathwayTopologyRepository(in_memory_session)

    # Assert：导入前
    assert repo.has_topology("hsa04115") is False

    # Act
    repo.replace_pathway("hsa04115", *_payload())

    # Assert：导入后
    assert repo.has_topology("hsa04115") is True


# --------------------------------------------------------------------------- #
# 3) 二部图兜底
# --------------------------------------------------------------------------- #
def _seed_genes(session, symbols: tuple[str, ...]) -> None:
    session.add(
        Pathway(
            id="hsa04115",
            name="p53 signaling pathway",
            category="Cellular Processes",
            organism="hsa",
            gene_count=len(symbols),
        )
    )
    for index, symbol in enumerate(symbols, start=1):
        session.add(Gene(id=index, symbol=symbol, name=f"{symbol} protein", pathway_id="hsa04115"))
    session.commit()


def test_build_bipartite_uses_gene_table(in_memory_session) -> None:
    # Arrange
    _seed_genes(in_memory_session, ("TP53", "MDM2", "BAX"))
    repo = PathwayTopologyRepository(in_memory_session)

    # Act
    graph = repo.build_bipartite("hsa04115")

    # Assert：1 个中心节点 + 3 个基因节点，3 条成员边
    assert graph.source == "bipartite"
    assert graph.node_count == 4
    assert graph.edge_count == 3
    assert graph.nodes[0].node_type == "pathway"
    assert graph.nodes[0].name == "p53 signaling pathway"
    assert [n.name for n in graph.nodes[1:]] == ["TP53", "MDM2", "BAX"]


def test_build_bipartite_computes_coordinates(in_memory_session) -> None:
    # Arrange
    _seed_genes(in_memory_session, ("TP53", "MDM2"))
    repo = PathwayTopologyRepository(in_memory_session)

    # Act
    graph = repo.build_bipartite("hsa04115")

    # Assert：兜底图必须自带坐标，前端拿到即可渲染
    assert graph.has_layout is True
    for node in graph.nodes:
        assert node.x is not None
        assert node.y is not None


def test_build_bipartite_does_not_persist(in_memory_session) -> None:
    # Arrange
    _seed_genes(in_memory_session, ("TP53",))
    repo = PathwayTopologyRepository(in_memory_session)

    # Act
    repo.build_bipartite("hsa04115")

    # Assert：兜底是「现算」，不能污染拓扑表（否则会被误判为已有 KGML）
    assert repo.get_subgraph("hsa04115").node_count == 0
    assert repo.has_topology("hsa04115") is False


def test_build_bipartite_without_genes_returns_hub_only(in_memory_session) -> None:
    # Arrange：通路存在但没有挂基因
    in_memory_session.add(Pathway(id="hsa04115", name="p53 signaling pathway"))
    in_memory_session.commit()
    repo = PathwayTopologyRepository(in_memory_session)

    # Act
    graph = repo.build_bipartite("hsa04115")

    # Assert
    assert graph.node_count == 1
    assert graph.edge_count == 0


def test_build_bipartite_respects_limit(in_memory_session) -> None:
    # Arrange
    _seed_genes(in_memory_session, ("A", "B", "C", "D"))
    repo = PathwayTopologyRepository(in_memory_session)

    # Act
    graph = repo.build_bipartite("hsa04115", limit=2)

    # Assert：中心节点 + 最多 2 个基因
    assert graph.node_count == 3
    assert graph.edge_count == 2
