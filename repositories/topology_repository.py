"""repositories/topology_repository.py — 通路拓扑仓储（P0-a）。

职责：
1. **写入**：按通路整条替换（delete + bulk insert），保证重复导入幂等；
2. **读取**：返回 `PathwaySubgraph` 契约，供网络图渲染直接用；
3. **兜底**：没有 KGML 的通路，用 `genes.pathway_id` 现算一张"通路–基因"二部图。

⚠️ 事务边界：本模块**只 flush 不 commit**，与 `BaseRepository` 一致，
   提交由调用方（`app/db.py::get_db` 或 CLI）负责。

⚠️ ORM 不外泄：所有对外方法只返回 `schemas.py` 的 Pydantic 模型。
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from db_models import Gene, Pathway, PathwayEdge, PathwayNode
from repositories.base import BaseRepository
from schemas import PathwayEdgeSchema, PathwayNodeSchema, PathwaySubgraph

__all__ = [
    "PathwayEdgeRepository",
    "PathwayNodeRepository",
    "PathwayTopologyRepository",
]

#: 二部图布局：中心点与半径（画布坐标，单位 px）
_BIPARTITE_CENTER = (400.0, 400.0)
_BIPARTITE_RADIUS = 260.0

#: 非基因标识前缀：化合物、糖链、通路引用、直系同源。
#: KEGG 的基因标识形如 ``hsa:7157`` / ``mmu:22059``（物种码 + 数字），
#: 上述几类都另有前缀，显式排除比"猜物种码"更稳。
_NON_GENE_PREFIXES = ("cpd:", "gl:", "path:", "ko:", "rn:", "ec:")


def _is_gene_token(token: str) -> bool:
    """KEGG 标识是否为基因（而不是化合物/通路/直系同源）。"""
    lowered = token.lower()
    if lowered.startswith(_NON_GENE_PREFIXES):
        return False
    return ":" in lowered


class PathwayNodeRepository(BaseRepository[PathwayNode, PathwayNodeSchema]):
    """拓扑节点仓储（单表 CRUD 由基类提供）。"""

    model = PathwayNode
    schema = PathwayNodeSchema


class PathwayEdgeRepository(BaseRepository[PathwayEdge, PathwayEdgeSchema]):
    """拓扑边仓储（单表 CRUD 由基类提供）。"""

    model = PathwayEdge
    schema = PathwayEdgeSchema


class PathwayTopologyRepository:
    """组合仓储：拓扑的整条替换、子图读取、二部图兜底。

    不继承 `BaseRepository`：它不是一个单表仓储，而是节点/边两张表的**协同写入**。
    内部仍复用两个单表仓储，保证 schema 转换路径唯一。
    """

    def __init__(self, session: Session) -> None:
        self.session = session
        self.nodes = PathwayNodeRepository(session)
        self.edges = PathwayEdgeRepository(session)

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #
    def replace_pathway(
        self,
        pathway_id: str,
        nodes: list[PathwayNodeSchema],
        edges: list[PathwayEdgeSchema],
    ) -> PathwaySubgraph:
        """整条替换某通路的拓扑（先删后插），返回落库后的子图。

        "整条替换"而非 upsert 的原因：KGML 每次发布都可能增删 entry/relation，
        逐条 upsert 会残留已删除的节点，导致图里出现孤儿边。删除-重建代价低
        （单通路通常 < 200 条），且天然幂等。
        """
        self.session.execute(delete(PathwayEdge).where(PathwayEdge.pathway_id == pathway_id))
        self.session.execute(delete(PathwayNode).where(PathwayNode.pathway_id == pathway_id))

        for node in nodes:
            payload = node.model_dump(exclude={"id"})
            payload["pathway_id"] = pathway_id
            self.session.add(PathwayNode(**payload))

        for edge in edges:
            payload = edge.model_dump(exclude={"id"})
            payload["pathway_id"] = pathway_id
            self.session.add(PathwayEdge(**payload))

        self.session.flush()
        return self.get_subgraph(pathway_id)

    # ------------------------------------------------------------------ #
    # 读取
    # ------------------------------------------------------------------ #
    def get_subgraph(self, pathway_id: str) -> PathwaySubgraph:
        """读取一张通路的节点与边。

        空结果不是错误：返回 `nodes=[]`，`has_topology()` 为 False。
        复用基类 `find_all`（按主键排序），保证 ORM→Schema 的转换路径唯一。
        """
        nodes = self.nodes.find_all(pathway_id=pathway_id, order_by="id")
        edges = self.edges.find_all(pathway_id=pathway_id, order_by="id")

        # 二部图兜底产生的节点带 node_type="pathway"，据此标记来源
        source: Literal["kgml", "bipartite"] = (
            "bipartite" if any(node.node_type == "pathway" for node in nodes) else "kgml"
        )
        return PathwaySubgraph(pathway_id=pathway_id, source=source, nodes=nodes, edges=edges)

    def has_topology(self, pathway_id: str) -> bool:
        """该通路是否已有落库的拓扑（用于决定是否要走 KGML 抓取）。"""
        total = self.session.execute(
            select(func.count())
            .select_from(PathwayNode)
            .where(PathwayNode.pathway_id == pathway_id)
        ).scalar_one()
        return bool(total)

    def gene_sets(self, pathway_ids: Sequence[str]) -> dict[str, frozenset[str]]:
        """批量取每条通路的 KEGG 基因标识集合（用于通路相似度）。

        与 `get_subgraph` 的区别：这里只要"有哪些基因"，不要坐标、名称、边，
        所以走一次窄查询而不是逐条 `find_all` —— N 条通路只发 1 条 SQL。

        ⚠️ 只收基因类标识。`PathwayNode.kegg_ids` 里同时混着化合物
        （``cpd:C00158``）与通路引用（``path:map04115``）：把它们算进 Jaccard
        会让"共享一个代谢物"看起来像"共享一个基因"，相似度语义就被污染了。
        """
        if not pathway_ids:
            return {}
        rows = self.session.execute(
            select(PathwayNode.pathway_id, PathwayNode.kegg_ids).where(
                PathwayNode.pathway_id.in_(list(pathway_ids))
            )
        ).all()

        collected: dict[str, set[str]] = {pathway_id: set() for pathway_id in pathway_ids}
        for pathway_id, kegg_ids in rows:
            if not kegg_ids:
                continue
            collected.setdefault(str(pathway_id), set()).update(
                token for token in str(kegg_ids).split() if _is_gene_token(token)
            )
        return {pathway_id: frozenset(tokens) for pathway_id, tokens in collected.items()}

    # ------------------------------------------------------------------ #
    # 兜底：没有 KGML 时用 genes 表现算二部图
    # ------------------------------------------------------------------ #
    def build_bipartite(self, pathway_id: str, *, limit: int = 200) -> PathwaySubgraph:
        """用 `genes.pathway_id` 现算"通路–基因"二部图（**不落库**）。

        用途：某通路还没导入 KGML 时，至少能画出"这条通路包含哪些基因"。
        代价是丢失方向与语义（没有 activation / inhibition），因此 `source`
        标为 `bipartite`，前端应据此降低视觉承诺（例如不画箭头）。

        坐标用同心圆现算：中心是通路，基因均匀分布在圆周上。这样前端拿到
        即可渲染，不必先跑力导向。
        """
        rows = (
            self.session.execute(
                select(Gene).where(Gene.pathway_id == pathway_id).order_by(Gene.id).limit(limit)
            )
            .scalars()
            .all()
        )

        pathway_name = self.session.get(Pathway, pathway_id)
        hub_label = pathway_name.name if pathway_name is not None else pathway_id

        cx, cy = _BIPARTITE_CENTER
        nodes: list[PathwayNodeSchema] = [
            PathwayNodeSchema(
                pathway_id=pathway_id,
                entry_id=f"pathway:{pathway_id}",
                kegg_ids=pathway_id,
                name=hub_label,
                node_type="pathway",
                x=cx,
                y=cy,
                width=120.0,
                height=40.0,
            )
        ]
        edges: list[PathwayEdgeSchema] = []

        total = len(rows)
        for index, gene in enumerate(rows):
            angle = 2.0 * math.pi * index / total if total else 0.0
            nodes.append(
                PathwayNodeSchema(
                    pathway_id=pathway_id,
                    entry_id=f"gene:{gene.id}",
                    kegg_ids=None,
                    name=gene.symbol,
                    node_type="gene",
                    x=cx + _BIPARTITE_RADIUS * math.cos(angle),
                    y=cy + _BIPARTITE_RADIUS * math.sin(angle),
                    width=36.0,
                    height=16.0,
                )
            )
            edges.append(
                PathwayEdgeSchema(
                    pathway_id=pathway_id,
                    src_entry=f"pathway:{pathway_id}",
                    dst_entry=f"gene:{gene.id}",
                    rel_type="member",
                    subtype=None,
                )
            )

        return PathwaySubgraph(pathway_id=pathway_id, source="bipartite", nodes=nodes, edges=edges)
