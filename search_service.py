"""search_service.py — 检索服务（标识符精确匹配 + 自由文本相关性排序）。

数据访问通过注入的 repository 完成，服务本身不 import 任何具体实现（配合
service_protocols 用）。

P0-b 三项修正（此前版本的问题与对策）：

1. **ID 识别太窄**：旧 `_looks_like_id` 只认「3 字母 + 纯数字」，于是 `GO:0006915`
   这类带分隔符的标识符会被送进模糊检索，拿回一堆无关结果。现改为**标识符族**
   正则 + 按族规范化大小写。
2. **返回字段不足**：旧实现自由文本分支只回 `{id, score}`，节点没名称、没大小、
   没分类，前端无法渲染。现统一走 `PathwaySearchHit`，并**批量**补全字段。
3. **写后脏读**：写操作原本只失效 `"list"` 域，检索缓存（TTL 120s）不动，改完名字
   还能搜到旧值。现通过 `write_invalidates` 把 `"search"` 一并纳入失效范围。
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from base_service import BaseService, CacheProtocol, ValidationError, service_error_handler
from retrieval import expand_with_variants, is_gene_symbol, rrf_fuse
from schemas import PathwaySearchHit
from utils.cache import _MISS

__all__ = ["SearchRepositoryProtocol", "SearchService", "normalize_identifier"]


class SearchRepositoryProtocol(Protocol):
    """数据层契约（只依赖接口，不依赖其实现）。

    ⚠️ 必须覆盖 BaseService 模板方法用到的**全部**数据层钩子：
    `_fetch/_query` 走读写，`_persist/_persist_update/_remove` 也需要
    create/update/delete。协议漏声明会让实现侧只能靠 `type: ignore` 硬压，
    也会让 `MagicMock(spec=...)` 在测试里缺属性。
    """

    # --- 读 ---
    def get_pathway(self, pathway_id: str) -> Optional[dict]: ...
    def get_pathways(self, pathway_ids: Sequence[str]) -> list[Any]: ...
    def search(self, **filters: Any) -> list[dict]: ...
    def rank(self, query: str, limit: int = 50) -> list[tuple[str, float]]: ...
    # --- 写（BaseService 的 create/update/delete 依赖） ---
    def create(self, data: Mapping[str, Any]) -> dict: ...
    def update(self, entity_id: str, data: Mapping[str, Any]) -> dict: ...
    def delete(self, entity_id: str) -> bool: ...


# --------------------------------------------------------------------------- #
# 标识符族：形态 -> 规范化函数
# --------------------------------------------------------------------------- #
#: 正则一律 `fullmatch` 语义（`$` 结尾），部分匹配会把 "p53 signaling" 误判成 id。
#: 规范化方向按各库的官方写法：KEGG 全小写，GO / Reactome / WikiPathways 全大写。
_IDENTIFIER_FAMILIES: tuple[tuple[re.Pattern[str], Callable[[str], str]], ...] = (
    # KEGG 通路：hsa04115 / map04115 / ko04115（2–4 字母物种码 + 5 位数字）
    (re.compile(r"[a-z]{2,4}\d{5}", re.IGNORECASE), str.lower),
    # ⚠️ 顺序即优先级：GO / Reactome / WikiPathways 必须先于通用「前缀:数字」。
    # 否则 `GO:0006915` 会被下面那条 KEGG 基因规则（2 字母 + 7 位数字）抢走。
    # Gene Ontology：GO:0006915
    (re.compile(r"go:\d{7}", re.IGNORECASE), str.upper),
    # Reactome：R-HSA-109582（物种段 3–4 字母）
    (re.compile(r"r-[a-z]{3,4}-\d+", re.IGNORECASE), str.upper),
    # WikiPathways：WP254
    (re.compile(r"wp\d{1,7}", re.IGNORECASE), str.upper),
    # KEGG 基因/化合物：hsa:7157 / cpd:C00158
    (re.compile(r"[a-z]{2,4}:\d{3,7}", re.IGNORECASE), str.lower),
)


def normalize_identifier(query: str) -> Optional[str]:
    """若 `query` 是已知标识符形态，返回规范化后的写法；否则返回 None。

    只做**形态**判断，不校验该 id 是否真的存在 —— 存在性由数据层回答（空结果
    不是错误）。这样 `GO:0006915` 会走精确分支并诚实地返回空列表，而不是被
    拆成词去模糊检索、拿回一堆带 "0006915" 的噪声。
    """
    candidate = (query or "").strip()
    if not candidate:
        return None
    for pattern, normalize in _IDENTIFIER_FAMILIES:
        if pattern.fullmatch(candidate):
            return normalize(candidate)
    return None


class SearchService(BaseService[dict, str]):
    # ---- 基类可复用配置 ----
    entity_name = "pathway"
    enable_cache = True
    cache_ttl = 120
    #: 写操作要连检索缓存一起失效。检索结果是按 query 缓存的，只失效 "list"
    #: 会留下最长 120s 的脏窗口（改完名字还能搜到旧名字）。
    write_invalidates = ("list", "search")

    def __init__(
        self,
        repository: SearchRepositoryProtocol,
        *,
        cache: Optional[CacheProtocol] = None,
    ) -> None:
        """`cache` 必须能从外部注入，否则检索缓存等于没有。

        ⚠️ FastAPI 每个请求都会新建 service 实例。基类默认给的是
        `SimpleTTLCache()`（随实例创建），不注入进程级后端时，每个请求各持
        一份空缓存、`cache_ttl=120` 永不命中 —— 与 `GeneService` 踩过的是同一个坑
        （见 `app/deps.py` 里 `_shared_cache` 的说明）。装配方负责传共享后端。
        """
        super().__init__(cache=cache)
        self._repo = repository

    # ------------------------------------------------------------------ #
    # 1) 覆写数据层钩子（供基类 CRUD 复用）
    # ------------------------------------------------------------------ #
    def _fetch(self, entity_id: str) -> Optional[dict]:
        return self._repo.get_pathway(entity_id)

    def _query(self, filters: Mapping[str, Any]) -> list[dict]:
        return self._repo.search(**filters)

    def _persist(self, data: Mapping[str, Any]) -> dict:
        return self._repo.create(data)

    def _persist_update(self, entity_id: str, data: Mapping[str, Any], current: dict) -> dict:
        return self._repo.update(entity_id, data)

    def _remove(self, entity_id: str, current: dict) -> bool:
        return self._repo.delete(entity_id)

    # ------------------------------------------------------------------ #
    # 2) 覆写校验钩子（可选）
    # ------------------------------------------------------------------ #
    def _validate_create(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if not payload.get("id"):
            raise ValidationError("pathway id is required", detail={"field": "id"})
        return payload

    # ------------------------------------------------------------------ #
    # 3) 领域方法：直接复用基类的异常包装 + 日志耗时 + 缓存钩子
    # ------------------------------------------------------------------ #
    @service_error_handler
    def search(self, query: str, limit: int = 20, exact: bool = False) -> list[dict]:
        """检索通路，返回 `PathwaySearchHit` 形状的字典列表（按相关性降序）。

        - 标识符形态（`hsa04115` / `GO:0006915` / `R-HSA-109582` / `WP254`）
          或显式 `exact=True`：走主键精确匹配，命中记为 1.0；
        - 其余走数据层相关性排序（FTS5 bm25），再批量补全展示字段。
        """
        q = (query or "").strip()
        if len(q) < 2:
            raise ValidationError("query too short", detail={"min_length": 2})
        if limit < 1:
            raise ValidationError("limit must be >= 1", detail={"field": "limit"})

        key = self.cache_key("search", q.lower(), limit, exact)
        cached = self.cache_get(key)
        if cached is not _MISS:  # 哨兵判断：不能写 `is not None`
            return cached

        identifier = normalize_identifier(q)
        if exact or identifier is not None:
            results = self._exact(identifier if identifier is not None else q.lower())
        else:
            results = self._fuzzy(q, limit)

        self.cache_set(key, results, self.cache_ttl)
        return results

    # ------------------------------------------------------------------ #
    # 4) 缓存维护
    # ------------------------------------------------------------------ #
    def invalidate(self) -> None:
        """显式失效本服务的读写缓存。

        适用场景：**绕过 Service 的批量写入**（CLI 导入、外部脚本直接调
        repository、手工改库）。`create/update/delete` 已自动失效，不需要调用。

        ⚠️ 这是应用层缓存，无法感知库外变更；没有显式调用时的兜底只有
        `cache_ttl`（120s）。批量导入完成后请务必调一次。
        """
        self._invalidate_scopes(self.write_invalidates)

    # ------------------------------------------------------------------ #
    # 5) 纯内部工具：不需要统一兜底/日志，用私有方法即可
    # ------------------------------------------------------------------ #
    @staticmethod
    def _looks_like_id(q: str) -> bool:
        """兼容旧调用点：是否像标识符（判断逻辑已收敛到 `normalize_identifier`）。"""
        return normalize_identifier(q) is not None

    def _exact(self, pathway_id: str) -> list[dict]:
        rows = self._query({"id": pathway_id})
        return [self._as_hit(row, 1.0) for row in rows]

    def _fuzzy(self, q: str, limit: int) -> list[dict]:
        """多通道召回 + RRF 融合 + 批量补全。

        ⚠️ `limit` 必须**传给**每个通道的 rank，不能只在本层切片：`rank()` 内部
        还有一次 `LIMIT`（默认 50）。此前写成 `rank(q)[:limit]`，于是
        `search(limit=100)` 永远只能拿到 50 条 —— 静默截断，调用方无从察觉。

        通道（每个都独立取 top-`limit`）：
        1. 原文 BM25 —— 永远执行，保证精确查询不被改写顶掉；
        2. 中文 / 别名 / 拼写纠正变体 —— `retrieval.expand_with_variants()`；
        3. 基因符号通道 —— 仅当查询形如 `BRCA1` 且仓储实现了 `rank_by_gene()`。

        融合策略：**只有 ≥2 个通道有结果时才做 RRF**。单通道时保留该通道原始
        分数，理由有二：① `score` 的既有语义是「BM25 本批相对分」（测试与前端
        都依赖，例如单条命中=1.0）；② 融合单通道只会把分数改写成名次函数，
        丢掉相关性强度信息而无收益。exact 层 MRR=1.0 也因此不受影响。

        补全走一次 `get_pathways(ids)` 批量查询，**不是**逐条 `_fetch`：20 条结果
        逐条回查就是 20 次往返（N+1）。数据层没提供批量入口时才退回逐条模式。
        """
        channels: list[list[tuple[str, float]]] = []
        primary = list(self._repo.rank(q, limit))[:limit]
        if primary:
            channels.append(primary)

        for variant in expand_with_variants(q):
            if variant == q:
                continue
            ranked = list(self._repo.rank(variant, limit))[:limit]
            if ranked:
                channels.append(ranked)

        gene_ranker = getattr(self._repo, "rank_by_gene", None)
        if callable(gene_ranker) and is_gene_symbol(q):
            gene_hits = list(gene_ranker(q, limit))[:limit]
            if gene_hits:
                channels.append(gene_hits)

        if not channels:
            return []
        scored = channels[0] if len(channels) == 1 else rrf_fuse(channels, limit=limit)

        hydrated = self._hydrate([pathway_id for pathway_id, _ in scored])
        hits: list[dict] = []
        for pathway_id, score in scored:
            # 排序结果与业务表可能短暂不一致（并发删除）：宁可回一个占位节点，
            # 也不要让整次检索因为一条脏 id 直接 500。
            row = hydrated.get(pathway_id) or {"id": pathway_id, "name": ""}
            hits.append(self._as_hit(row, score))
        return hits

    def _hydrate(self, pathway_ids: Sequence[str]) -> dict[str, Any]:
        """批量取完整通路，返回 `{id: row}`。"""
        if not pathway_ids:
            return {}
        batch = getattr(self._repo, "get_pathways", None)
        if callable(batch):
            rows = list(batch(list(pathway_ids)))
        else:  # pragma: no cover - 仅极简替身会走到
            rows = [row for row in (self._fetch(pid) for pid in pathway_ids) if row]
        return {self._row_id(row): row for row in rows}

    @staticmethod
    def _row_id(row: Any) -> str:
        if isinstance(row, dict):
            return str(row.get("id", ""))
        return str(getattr(row, "id", ""))

    def _as_hit(self, row: Any, score: float) -> dict:
        """把数据层返回的行统一翻译成 `PathwaySearchHit` 字典。

        走 Pydantic 校验而不是手工拼 dict：字段缺失/类型错误在这里就炸，
        不会把半成品形状漏给前端。
        """
        payload = dict(row) if isinstance(row, dict) else row.model_dump()
        payload["score"] = round(float(score), 4)
        return PathwaySearchHit.model_validate(payload).model_dump()
