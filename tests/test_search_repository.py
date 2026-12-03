"""tests/test_search_repository.py — FTS5 检索数据层（真实内存 SQLite）。

覆盖四类风险：
1. **相关性排序**：名字命中必须排在分类命中之前（验证 bm25 字段权重真的生效）；
2. **字段补全**：检索结果要能直接渲染节点（name / category / gene_count 齐全）；
3. **索引一致性**：增删改由触发器自动同步，不依赖调用方记得 rebuild；
4. **降级路径**：FTS 零命中 / 不切分中文时回落到 LIKE，而不是返回空。

全部跑真实 SQLite（FTS5 是 3.9+ 内置模块），不需要网络。
"""

from __future__ import annotations

from typing import Any

import pytest

from db_models import Pathway
from repositories.pathway_search_repository import (
    PathwaySearchRepository,
    build_match_query,
)
from search_service import SearchService


def _add(session: Any, pathway_id: str, name: str, category: str = "", gene_count: int = 0) -> None:
    session.add(
        Pathway(
            id=pathway_id,
            name=name,
            category=category or None,
            organism="hsa",
            gene_count=gene_count,
        )
    )


@pytest.fixture
def seeded(in_memory_session: Any) -> Any:
    """三条通路：两条同分类、一条跨分类，够验证权重与排序。"""
    _add(in_memory_session, "hsa04115", "p53 signaling pathway", "Cellular Processes", 68)
    _add(in_memory_session, "hsa04210", "Apoptosis", "Cellular Processes", 136)
    _add(in_memory_session, "hsa00010", "Glycolysis / Gluconeogenesis", "Metabolism", 67)
    in_memory_session.flush()
    return in_memory_session


# --------------------------------------------------------------------------- #
# 1. 相关性排序与字段权重
# --------------------------------------------------------------------------- #
def test_rank_puts_name_hit_first_with_full_score(seeded: Any) -> None:
    repo = PathwaySearchRepository(seeded)

    ranked = repo.rank("p53")

    assert ranked, "p53 应命中 p53 signaling pathway"
    assert ranked[0][0] == "hsa04115"
    assert ranked[0][1] == 1.0  # 本批最高分归一为 1.0


def test_name_match_outranks_category_match(in_memory_session: Any) -> None:
    """同一次查询里，名字命中必须高于仅分类命中（bm25 权重 name 10 / category 5）。"""
    # Arrange: 词 "apoptosis" 同时出现在一条的 name 和另一条的 category
    _add(in_memory_session, "hsa04210", "Apoptosis", "Cellular Processes", 136)
    _add(in_memory_session, "hsa04115", "p53 signaling pathway", "Apoptosis", 68)
    in_memory_session.flush()
    repo = PathwaySearchRepository(in_memory_session)

    # Act
    ranked = repo.rank("apoptosis")

    # Assert
    assert [pid for pid, _ in ranked] == ["hsa04210", "hsa04115"]
    assert ranked[0][1] > ranked[1][1]


def test_rank_is_empty_for_no_match(seeded: Any) -> None:
    repo = PathwaySearchRepository(seeded)

    assert repo.rank("nonexistentterm") == []


# --------------------------------------------------------------------------- #
# 2. 服务层：补全字段（可直接渲染）
# --------------------------------------------------------------------------- #
def test_service_returns_renderable_hits(seeded: Any) -> None:
    service = SearchService(PathwaySearchRepository(seeded))

    hits = service.search("p53")

    assert len(hits) == 1
    hit = hits[0]
    assert hit["id"] == "hsa04115"
    assert hit["name"] == "p53 signaling pathway"
    assert hit["category"] == "Cellular Processes"
    assert hit["organism"] == "hsa"
    assert hit["gene_count"] == 68
    assert hit["score"] == 1.0


def test_service_exact_id_hit_is_case_insensitive(seeded: Any) -> None:
    service = SearchService(PathwaySearchRepository(seeded))

    hits = service.search("HSA04115")

    assert [hit["id"] for hit in hits] == ["hsa04115"]
    assert hits[0]["score"] == 1.0


def test_service_returns_empty_list_for_unknown_identifier(seeded: Any) -> None:
    """空结果不是错误：未知 id 走精确分支，诚实返回空列表。"""
    service = SearchService(PathwaySearchRepository(seeded))

    assert service.search("hsa99999") == []


def test_service_applies_limit(seeded: Any) -> None:
    service = SearchService(PathwaySearchRepository(seeded))

    hits = service.search("pathway signaling apoptosis", limit=2)

    assert len(hits) == 2


# --------------------------------------------------------------------------- #
# 3. 索引一致性（触发器自动同步）
# --------------------------------------------------------------------------- #
def test_index_tracks_insert_update_delete(seeded: Any) -> None:
    # Arrange
    repo = PathwaySearchRepository(seeded)
    assert repo.ensure_index() is True

    # Act 1: 新增
    _add(seeded, "hsa04010", "MAPK signaling pathway", "Cellular Processes", 294)
    seeded.flush()

    # Assert 1
    assert [pid for pid, _ in repo.rank("mapk")] == ["hsa04010"]

    # Act 2: 改名（旧词应失效、新词应可搜）
    row = seeded.get(Pathway, "hsa04010")
    row.name = "Mitogen-activated protein kinase cascade"
    seeded.flush()

    # Assert 2
    assert repo.rank("mapk") == []
    assert [pid for pid, _ in repo.rank("cascade")] == ["hsa04010"]

    # Act 3: 删除
    seeded.delete(row)
    seeded.flush()

    # Assert 3
    assert repo.rank("cascade") == []
    assert repo.index_stats()["indexed"] == repo.index_stats()["total"]


def test_ensure_index_backfills_rows_inserted_before_index_existed(seeded: Any) -> None:
    """先灌数据、后建索引：ensure_index 必须自动补齐（而不是静默返回空）。"""
    # Arrange: seeded 里的三行是在建 FTS 表之前插入的
    repo = PathwaySearchRepository(seeded)

    # Act
    stats = repo.index_stats()

    # Assert
    assert stats["available"] is True
    assert stats["indexed"] == stats["total"] == 3
    assert repo.rank("glycolysis")


def test_rebuild_index_is_idempotent(seeded: Any) -> None:
    repo = PathwaySearchRepository(seeded)
    repo.ensure_index()

    first = repo.rebuild_index()
    second = repo.rebuild_index()

    assert first == second == 3
    assert repo.index_stats()["indexed"] == 3


# --------------------------------------------------------------------------- #
# 4. 降级路径
# --------------------------------------------------------------------------- #
def test_like_fallback_finds_mid_word_substring(seeded: Any) -> None:
    """unicode61 按词切分，词中片段搜不到；此时应回落到子串扫描而非返回空。"""
    # Arrange
    service = SearchService(PathwaySearchRepository(seeded))

    # Act: "ignaling" 不是完整 token；P2 拼写纠正通道会改写成 "signaling"
    hits = service.search("ignaling")

    # Assert
    assert [hit["id"] for hit in hits] == ["hsa04115"]
    # P2 起走的是改写后的 FTS 命中，不再是无区分度的兜底 0.5。
    # 这条用例仍验证「词中片段能找到目标」，只是实现路径变了。
    assert hits[0]["score"] > 0.0


def test_escape_like_protects_wildcards() -> None:
    """`%` / `_` / `\\` 必须被转义，不能变成 LIKE 通配符。"""
    from repositories.pathway_search_repository import escape_like

    assert escape_like("100%") == "100\\%"
    assert escape_like("a_b") == "a\\_b"
    assert escape_like("c\\d") == "c\\\\d"


def test_service_finds_chinese_name_via_like_fallback(in_memory_session: Any) -> None:
    """纯中文查询提不出 ASCII 检索词，必须回落到子串扫描而不是返回空。"""
    # Arrange
    _add(in_memory_session, "hsa04115", "p53 signaling pathway", "Cellular Processes", 68)
    _add(in_memory_session, "hsa90001", "细胞凋亡通路", "Cellular Processes", 12)
    in_memory_session.flush()
    service = SearchService(PathwaySearchRepository(in_memory_session))

    # Act
    hits = service.search("细胞凋亡")

    # Assert
    assert [hit["id"] for hit in hits] == ["hsa90001"]


def test_invalidate_drops_cached_search_results(seeded: Any, monkeypatch: Any) -> None:
    """绕过 Service 的写库（CLI 导入）无法自动失效，必须能用 invalidate() 手动清。"""
    # Arrange
    repo = PathwaySearchRepository(seeded)
    service = SearchService(repo)
    calls = {"n": 0}
    original_rank = repo.rank

    def counting_rank(query: str, limit: int = 50) -> list[tuple[str, float]]:
        calls["n"] += 1
        return original_rank(query, limit)

    monkeypatch.setattr(repo, "rank", counting_rank)
    service.search("p53")
    service.search("p53")
    assert calls["n"] == 1  # 第二次命中缓存

    # Act
    service.invalidate()
    service.search("p53")

    # Assert
    assert calls["n"] == 2


def test_service_create_then_search_sees_new_row(seeded: Any) -> None:
    """闭环：真实仓储满足 SearchRepositoryProtocol，写后立刻可检索到。"""
    # Arrange
    service = SearchService(PathwaySearchRepository(seeded))
    assert service.search("hsa04010") == []

    # Act
    service.create(
        {
            "id": "hsa04010",
            "name": "MAPK signaling pathway",
            "category": "Cellular Processes",
            "organism": "hsa",
            "gene_count": 294,
        }
    )
    hits = service.search("hsa04010")

    # Assert
    assert [hit["id"] for hit in hits] == ["hsa04010"]
    assert hits[0]["name"] == "MAPK signaling pathway"


def test_build_match_query_quotes_tokens_and_drops_syntax() -> None:
    # Act
    expr = build_match_query('p53" AND (DROP: *')

    # Assert: 语法字符被滤掉，只剩带引号的前缀词，用 OR 连接
    assert expr == '"p53"* OR "AND"* OR "DROP"*'


def test_build_match_query_returns_empty_for_symbol_only_query() -> None:
    assert build_match_query('"*():') == ""
