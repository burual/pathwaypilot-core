"""repositories/pathway_search_repository.py — 通路检索数据层（SQLite FTS5 + BM25）。

为什么单独一个仓储：`PathwayRepository` 负责按字段的等值/前缀查询（CRUD 视角），
检索要的是**倒排索引 + 相关性排序**，两者索引结构完全不同。混在一起会让
「导入通路」这条写路径被迫维护倒排索引，职责不清。

设计要点：

1. **索引与业务表分离**：`pathway_fts` 是独立的 FTS5 虚表，`pathway_id` 列设为
   `UNINDEXED`（id 命中走精确分支，不需要倒排，但要能取回）。
2. **触发器自动同步**：`pathways` 的 INSERT/UPDATE/DELETE 由三个触发器镜像到
   FTS 表。这样**任何**写入路径（本仓储、`PathwayRepository.save`、外部 CLI）
   都不会让索引悄悄变旧 —— 比「写完记得手动 rebuild」可靠。
3. **bm25 字段权重**：name 权重 10、category 5。名字命中远比分类命中相关，
   否则搜 "Metabolism" 会被上百条同分类通路挤满前排。
4. **零新增依赖**：只用 SQLite 自带的 FTS5。若运行环境的 SQLite 未编译 FTS5，
   `ensure_index()` 返回 False，检索自动降级为 `LIKE` 扫描（有结果、无相关性排序），
   **不会抛异常**。
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

from sqlalchemy import func, or_, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from db_models import Pathway, PathwayNode
from repositories.base import BaseRepository
from schemas import PathwaySchema

__all__ = ["PathwaySearchRepository", "build_match_query", "escape_like"]

# --------------------------------------------------------------------------- #
# FTS5 DDL
# --------------------------------------------------------------------------- #
#: 倒排表。`rowid` 与 `pathways.rowid` 对齐（pathways 是 TEXT 主键，其隐式 rowid
#: 依然存在，触发器靠它做 upsert）。⚠️ 若将来把 pathways 改成 WITHOUT ROWID，
#: 这里与三个触发器都要重写。
_FTS_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS pathway_fts USING fts5(
    pathway_id UNINDEXED,
    name,
    category,
    tokenize = 'unicode61 remove_diacritics 2'
)
"""

_TRIGGER_DDL: tuple[str, ...] = (
    """CREATE TRIGGER IF NOT EXISTS trg_pathway_fts_ai AFTER INSERT ON pathways BEGIN
         INSERT INTO pathway_fts(rowid, pathway_id, name, category)
         VALUES (new.rowid, new.id, new.name, coalesce(new.category, ''));
       END""",
    """CREATE TRIGGER IF NOT EXISTS trg_pathway_fts_ad AFTER DELETE ON pathways BEGIN
         DELETE FROM pathway_fts WHERE rowid = old.rowid;
       END""",
    """CREATE TRIGGER IF NOT EXISTS trg_pathway_fts_au AFTER UPDATE ON pathways BEGIN
         DELETE FROM pathway_fts WHERE rowid = old.rowid;
         INSERT INTO pathway_fts(rowid, pathway_id, name, category)
         VALUES (new.rowid, new.id, new.name, coalesce(new.category, ''));
       END""",
)

#: bm25 的列权重，顺序必须与 FTS 表列顺序一致：pathway_id / name / category。
#: pathway_id 是 UNINDEXED（不参与打分），权重占位即可；name 10 倍于 category。
_COLUMN_WEIGHTS = "1.0, 10.0, 5.0"

#: 查询模板用 `text()` 预编译；`:match` / `:limit` 由调用方绑定，权重是常量。
_FTS_SQL = text(
    f"""
    SELECT pathway_id, bm25(pathway_fts, {_COLUMN_WEIGHTS}) AS score_raw
    FROM pathway_fts
    WHERE pathway_fts MATCH :match
    ORDER BY score_raw
    LIMIT :limit
    """
)

#: 只保留字母数字下划线作为检索词：既做分词，也顺手消掉 FTS5 的语法字符
#: （`"` `*` `:` `-` `(` 等），避免用户输入直接拼进 MATCH 造成语法错误。
_TOKEN_RE = re.compile(r"[0-9A-Za-z_]+")

#: 单次查询最多取多少个检索词：防止用户粘贴长文本生成巨型 OR 表达式。
_MAX_TOKENS = 12


def build_match_query(query: str) -> str:
    """把自由文本转成安全的 FTS5 MATCH 表达式（各词前缀匹配 + OR）。

    OR 而非 AND 是刻意选择：BM25 会让命中词更多的文档排更前，天然兼顾精确度，
    而 AND 会让「p53 pathway human」这种多打一个词的查询直接零结果。
    前缀 `*` 让 `signaling` 能命中 `signal`，但要求词长 ≥1；服务层已限制
    查询长度 ≥2，真正的「单字母扫全表」风险由 `limit` 兜底。
    """
    tokens = _TOKEN_RE.findall(query or "")[:_MAX_TOKENS]
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"*' for token in tokens)


def escape_like(value: str) -> str:
    """转义 LIKE 通配符，避免用户输入的 `%` / `_` 变成模式。"""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class PathwaySearchRepository(BaseRepository[Pathway, PathwaySchema]):
    """通路检索仓储：`rank()` 给相关性排序，`get_pathways()` 批量补全字段。

    ⚠️ 与 `BaseRepository` 的其他方法一致：只 flush 不 commit，事务边界在调用方。
    """

    model = Pathway
    schema = PathwaySchema

    def __init__(self, session: Session) -> None:
        super().__init__(session)
        #: None=尚未探测 / "ready"=FTS5 可用 / "unavailable"=降级到 LIKE
        self._index_status: Optional[str] = None

    # ------------------------------------------------------------------ #
    # 索引生命周期
    # ------------------------------------------------------------------ #
    def ensure_index(self) -> bool:
        """确保 FTS 表与触发器存在、且已覆盖存量数据（幂等）。

        返回 FTS5 是否可用。首次调用会建对象；若发现索引条数与 `pathways`
        不一致（典型场景：先灌了数据、后建的索引），自动全量重建一次。
        """
        if not self._create_objects():
            return False
        if self._count("pathway_fts") != self._count("pathways"):
            self.rebuild_index()
        return True

    def rebuild_index(self) -> int:
        """全量重建倒排索引，返回写入的条数。

        用于首次初始化、或索引与业务表不一致时修复。日常写入由触发器同步，
        不需要调用它。
        """
        if not self._create_objects():
            return 0
        self.session.execute(text("DELETE FROM pathway_fts"))
        self.session.execute(
            text(
                """
                INSERT INTO pathway_fts(rowid, pathway_id, name, category)
                SELECT rowid, id, name, coalesce(category, '') FROM pathways
                """
            )
        )
        # 用 count 而不是 CursorResult.rowcount：后者在 SQLAlchemy 2.0 的 Result
        # 类型上不可用（mypy 会报 attr-defined），且 FTS5 的 rowcount 也不保证准确。
        return self._count("pathway_fts")

    def index_stats(self) -> dict[str, Any]:
        """索引健康度快照（调试/探针用，不参与业务逻辑）。"""
        available = self.ensure_index()
        return {
            "available": available,
            "backend": "fts5" if available else "like",
            "indexed": self._count("pathway_fts"),
            "total": self._count("pathways"),
        }

    # ------------------------------------------------------------------ #
    # 检索
    # ------------------------------------------------------------------ #
    def rank(self, query: str, limit: int = 50) -> list[tuple[str, float]]:
        """按相关性排序返回 `(pathway_id, score)`。

        `score` 是**本次结果内相对分**：本批最高分归一为 1.0，其余按比例缩放。
        bm25 原值是「越小越相关」的负数，且量级随查询/语料变化，直接外露会被
        误当成绝对相关性，所以在这里就归一化掉。
        """
        if limit < 1:
            return []
        if not self.ensure_index():
            return self._like_fallback(query, limit)

        match = build_match_query(query)
        if not match:
            # 查询里没有任何 ASCII 检索词（典型：纯中文名）。unicode61 也不切分
            # 中文，此时必须直接走子串扫描，否则会静默返回空。
            return self._like_fallback(query, limit)
        rows = self.session.execute(_FTS_SQL, {"match": match, "limit": limit}).all()
        if not rows:
            # FTS 零命中时再走一次子串扫描：unicode61 不切分中文，
            # 且用户可能只记得名字中间一段（"apoptot" 之外的 "ptosis"）。
            return self._like_fallback(query, limit)

        raws = [-float(row[1]) for row in rows]  # bm25 负数取反 -> 越大越相关
        best = max(raws) if raws else 0.0
        if best <= 0:
            return [(str(row[0]), 0.0) for row in rows]
        return [(str(row[0]), round(raw / best, 4)) for row, raw in zip(rows, raws, strict=True)]

    def rank_by_gene(self, symbol: str, limit: int = 50) -> list[tuple[str, float]]:
        """基因符号通道：返回所有包含该基因符号的通路。

        FTS 只索引 `pathways.name/category`，节点表里的 2262 个基因符号完全
        不参与检索 —— 这是基线里 gene 层 6/6 零命中的直接原因。这里用精确
        匹配（不是前缀）查 `pathway_nodes.name`，因为基因符号必须完全一致：
        `STAT3` 不能命中 `STAT3B`，`EGFR` 不能命中 `EGR1`。

        分数按「该通路里同名 entry 的数量」计数后归一到本批最高 1.0。同名
        entry 在一个通路里可能有多条（KGML 复合节点），计数只是弱信号，
        真正的排序由 RRF 融合时各通道的名次决定。无命中返回空列表。
        """
        key = (symbol or "").strip()
        if not key or limit < 1:
            return []
        stmt = (
            select(PathwayNode.pathway_id, func.count())
            .where(func.upper(PathwayNode.name) == key.upper())
            .group_by(PathwayNode.pathway_id)
            .order_by(func.count().desc(), PathwayNode.pathway_id)
            .limit(limit)
        )
        try:
            rows = self.session.execute(stmt).all()
        except OperationalError:
            return []
        if not rows:
            return []
        best = int(rows[0][1])
        if best <= 0:
            return [(str(row[0]), 0.0) for row in rows]
        return [(str(row[0]), round(int(row[1]) / best, 4)) for row in rows]

    def get_pathways(self, pathway_ids: Sequence[str]) -> list[PathwaySchema]:
        """按 id 批量取完整通路（一次查询补全名称/分类/基因数）。

        检索只需要 id + 分数，但渲染需要完整字段；逐条 `find_by_id` 会变成
        N+1 查询，所以单开一个批量入口。返回顺序不保证，由调用方按分数重排。
        """
        unique = list(dict.fromkeys(pathway_ids))
        if not unique:
            return []
        stmt = select(Pathway).where(Pathway.id.in_(unique))
        rows = self.session.execute(stmt).scalars().all()
        return [self._to_schema(row) for row in rows]

    # ------------------------------------------------------------------ #
    # SearchRepositoryProtocol 适配层
    # ------------------------------------------------------------------ #
    # 为什么需要这一层：`BaseRepository` 是**数据视角**（find_by_id / find_all /
    # save），而 `SearchRepositoryProtocol` 是**服务视角**（get_pathway / search /
    # create / update / delete）。两者语义一一对应但命名不同，直接让
    # `SearchService(PathwaySearchRepository(session))` 接线会类型不匹配。
    # 这里做薄适配（纯转调，不加逻辑），让检索服务能直接跑在真实库上。
    def get_pathway(self, pathway_id: str) -> Optional[dict[str, Any]]:
        schema = self.find_by_id(pathway_id)
        return schema.model_dump() if schema is not None else None

    def search(self, **filters: Any) -> list[dict[str, Any]]:
        return [row.model_dump() for row in self.find_all(**filters)]

    def create(self, data: Mapping[str, Any]) -> dict[str, Any]:
        return self.save(data).model_dump()

    def update(self, pathway_id: str, data: Mapping[str, Any]) -> dict[str, Any]:
        # 主键以路径参数为准：payload 里带了 id 也覆盖掉，避免「改 A 却写成 B」。
        return self.save({**dict(data), "id": pathway_id}).model_dump()

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #
    def _create_objects(self) -> bool:
        """建 FTS 表与触发器；SQLite 未编译 FTS5 时静默降级。"""
        if self._index_status is not None:
            return self._index_status == "ready"
        try:
            self.session.execute(text(_FTS_DDL))
            for ddl in _TRIGGER_DDL:
                self.session.execute(text(ddl))
        except OperationalError:
            # 典型原因：no such module: fts5 / pathways 表尚未建。
            # 不 rollback —— 调用方可能还有未提交的写入，DDL 失败不该连带回滚。
            self._index_status = "unavailable"
            return False
        self._index_status = "ready"
        return True

    def _count(self, table: str) -> int:
        """统计表行数；表不存在时按 0 处理（首次启动的常态）。"""
        try:
            return int(self.session.execute(text(f"SELECT count(*) FROM {table}")).scalar_one())
        except OperationalError:
            return 0

    def _like_fallback(self, query: str, limit: int) -> list[tuple[str, float]]:
        """FTS 不可用/零命中的兜底：子串匹配，固定 0.5 分（无相关性区分）。"""
        text_query = (query or "").strip()
        if not text_query:
            return []
        pattern = f"%{escape_like(text_query)}%"
        stmt = (
            select(Pathway.id)
            .where(
                or_(
                    Pathway.name.ilike(pattern, escape="\\"),
                    Pathway.category.ilike(pattern, escape="\\"),
                    Pathway.id.ilike(pattern, escape="\\"),
                )
            )
            .order_by(Pathway.id)
            .limit(limit)
        )
        try:
            ids = self.session.execute(stmt).scalars().all()
        except OperationalError:
            return []
        return [(str(pid), 0.5) for pid in ids]
