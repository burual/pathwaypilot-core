"""db_models.py — SQLAlchemy 2.0 ORM 模型（声明式）。

为什么这个文件此前不存在：`tests/conftest.py` 里挂了一段**等价桩**，让数据层测试
在真实模块落地前就能跑。落地本文件后，conftest 的 `find_spec` 探测会命中真实模块，
桩自动失效 —— 字段/约束与那段桩**逐字对齐**，因此既有单测行为不变。

⚠️ 本仓约定：这是**数据层唯一**的 ORM 入口。业务代码（repositories/ 之上）一律不
直接 import 这里的模型，只接触 `schemas.py` 的 Pydantic 模型。
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

__all__ = ["Analysis", "Base", "Gene", "Pathway", "PathwayEdge", "PathwayNode"]


class Base(DeclarativeBase):
    """所有 ORM 模型的声明基类（`Base.metadata` 是建表入口）。"""


class Gene(Base):
    """基因。主键是数据库自增 int（不是 symbol）。"""

    __tablename__ = "genes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    name: Mapped[str] = mapped_column(String(255))
    pathway_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    chromosome: Mapped[str | None] = mapped_column(String(16), nullable=True)

    def __repr__(self) -> str:
        return f"<Gene id={self.id} symbol={self.symbol!r}>"


class Pathway(Base):
    """生物通路。主键是 KEGG 风格的字符串 id，如 hsa04115。"""

    __tablename__ = "pathways"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    organism: Mapped[str | None] = mapped_column(String(16), nullable=True)
    gene_count: Mapped[int] = mapped_column(Integer, default=0)


class Analysis(Base):
    """差异分析任务/结果记录。"""

    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    method: Mapped[str] = mapped_column(String(32))
    dataset: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="done")


class PathwayNode(Base):
    """通路拓扑节点（KGML `<entry>` 一条一行）。

    ⚠️ 粒度 = **KGML entry**，不是一个基因。KEGG 官方图里一个方框就是一个 entry，
    它可能聚合多个基因（如 `name="hsa:10912 hsa:1647 hsa:4616"`）。保持 entry 粒度
    有两个好处：

    1. `<relation>` 用 `entry1/entry2` 引用 entry id，一一对应，不会因多基因展开
       产生笛卡尔积式边膨胀；
    2. `graphics` 的 x/y 就是该方框在 KEGG 官方图中的坐标，可直接当布局种子。

    基因级别明细放在 `kegg_ids`（空格分隔），需要展开时再拆。
    """

    __tablename__ = "pathway_nodes"
    __table_args__ = (
        UniqueConstraint("pathway_id", "entry_id", name="uq_pathway_node_entry"),
        Index("ix_pathway_nodes_pathway", "pathway_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pathway_id: Mapped[str] = mapped_column(String(32))
    #: KGML 内的 entry id（字符串，relation 用它做引用键）
    entry_id: Mapped[str] = mapped_column(String(16))
    #: 该 entry 覆盖的 KEGG 标识，空格分隔，如 "hsa:7157 hsa:7158"；group/map 可为 None
    kegg_ids: Mapped[str | None] = mapped_column(String(512), nullable=True)
    #: 显示名（取 graphics 的第一个别名，截断 "..." 后缀）
    name: Mapped[str] = mapped_column(String(255))
    #: KGML entry type：gene / compound / group / map / ortholog
    node_type: Mapped[str] = mapped_column(String(16), default="gene")
    x: Mapped[float | None] = mapped_column(Float, nullable=True)
    y: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[float | None] = mapped_column(Float, nullable=True)
    height: Mapped[float | None] = mapped_column(Float, nullable=True)

    def __repr__(self) -> str:
        return f"<PathwayNode {self.pathway_id} entry={self.entry_id} name={self.name!r}>"


class PathwayEdge(Base):
    """通路拓扑边（KGML `<relation>` 一条一行），带方向与语义。

    `src_entry` / `dst_entry` 存的是 **entry_id**（不是数据库主键），与
    `PathwayNode.entry_id` 同域。这样重新导入时不需要先查主键，删除-重建也简单。
    """

    __tablename__ = "pathway_edges"
    __table_args__ = (Index("ix_pathway_edges_pathway", "pathway_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pathway_id: Mapped[str] = mapped_column(String(32))
    src_entry: Mapped[str] = mapped_column(String(16))
    dst_entry: Mapped[str] = mapped_column(String(16))
    #: KGML relation type：PPrel（蛋白-蛋白）/ GErel（基因表达）/ PCrel / maplink
    rel_type: Mapped[str] = mapped_column(String(16), default="PPrel")
    #: 主语义子类型：activation / inhibition / binding / phosphorylation ...
    #: KGML 允许一个 relation 带多个 subtype，这里只保留**第一个**（决定箭头样式）；
    #: 完整列表见解析器 `KgmlEdge.subtypes`。
    subtype: Mapped[str | None] = mapped_column(String(32), nullable=True)

    def __repr__(self) -> str:
        return f"<PathwayEdge {self.src_entry}->{self.dst_entry} {self.subtype!r}>"
