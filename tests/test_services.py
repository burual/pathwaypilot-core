"""tests/test_services.py — 服务层测试模板（≥3 个用例）。

策略：**把数据层（repository）mock 掉**，测真实的 `BaseService` / `SearchService`：
CRUD 模板方法、缓存命中、异常映射、未知异常包装（保留 `__cause__`）、
装饰器的日志/耗时、以及 `ServiceContainer` 的懒加载契约。

被测对象是本仓库真实存在的 `base_service.py` / `search_service.py`，
所以这些用例是真跑逻辑，不是占位。
"""

from __future__ import annotations

import logging
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from base_service import NotFoundError, ServiceError, ValidationError
from schemas import GeneSchema, Page
from search_service import SearchRepositoryProtocol, SearchService
from utils.cache import _MISS


def _count(repository, method: str) -> int:
    """统计替身数据层被调用某方法的次数。"""
    return [name for name, _ in repository.calls].count(method)


# --------------------------------------------------------------------------- #
# 用例 1：CRUD 模板 + 缓存命中（数据层只被调一次）
# --------------------------------------------------------------------------- #
def test_get_returns_entity_and_second_call_is_served_from_cache(
    search_service, fake_search_repository
) -> None:
    # Arrange
    entity_id = "hsa04115"

    # Act
    first = search_service.get(entity_id)
    second = search_service.get(entity_id)

    # Assert
    assert first == second == {"id": "hsa04115", "name": "p53 signaling pathway"}
    assert _count(fake_search_repository, "get_pathway") == 1  # 第二次走缓存


def test_disabling_cache_sends_every_call_to_repository(fake_search_repository) -> None:
    # Arrange: 复用同一个数据层替身，但关掉缓存
    service = SearchService(fake_search_repository)
    service.enable_cache = False

    # Act
    service.get("hsa04115")
    service.get("hsa04115")

    # Assert
    assert _count(fake_search_repository, "get_pathway") == 2


# --------------------------------------------------------------------------- #
# 用例 1b（回归）：哨兵模式 —— 「未命中」与「命中但值是 None」必须可区分
# --------------------------------------------------------------------------- #
def test_cache_get_returns_sentinel_on_miss_and_none_on_cached_none() -> None:
    """回归：`cache_get` 命中 None 时不能再被当成未命中。

    旧实现 `return self._cache.get(key) if self.enable_cache else None` 用 None
    兼任「未命中」，于是「缓存了 None」和「没缓存」不可分辨。
    """
    # Arrange
    from base_service import BaseService

    service = BaseService()  # 无数据层钩子也要能测缓存契约

    # Act / Assert
    assert service.cache_get("k") is _MISS  # 默认 enable_cache=False -> 哨兵
    service.enable_cache = True
    assert service.cache_get("k") is _MISS  # 已启用但没写过 -> 仍是哨兵
    service.cache_set("k", None)
    assert service.cache_get("k") is None  # 命中，且值就是 None
    assert service.cache_get("k") is not _MISS


def test_service_caches_none_result_and_second_lookup_hits_cache() -> None:
    """回归：服务层把 None（负结果）缓存下来后，第二次调用不该再回源。"""
    # Arrange
    from base_service import BaseService

    class _NegativeLookup(BaseService[dict, str]):
        """模拟「上游确认查无此人」的负结果缓存。"""

        entity_name = "gene"
        enable_cache = True

        def __init__(self) -> None:
            super().__init__()
            self.upstream_calls = 0

        def resolve(self, symbol: str) -> dict | None:
            key = self.cache_key("resolve", symbol)
            cached = self.cache_get(key)
            if cached is not _MISS:  # 关键：不能写 `is not None`
                return cached
            self.upstream_calls += 1
            self.cache_set(key, None)  # 负结果也缓存，避免反复回源
            return None

    service = _NegativeLookup()

    # Act
    first = service.resolve("NOPE")
    second = service.resolve("NOPE")

    # Assert
    assert first is None and second is None
    assert service.upstream_calls == 1  # 第二次命中缓存的 None，未再回源


# --------------------------------------------------------------------------- #
# 用例 2：未命中 -> NotFoundError（带 code / http_status）
# --------------------------------------------------------------------------- #
def test_get_raises_not_found_for_unknown_id(search_service) -> None:
    # Arrange
    unknown_id = "hsa99999"

    # Act / Assert
    with pytest.raises(NotFoundError) as excinfo:
        search_service.get(unknown_id)

    assert excinfo.value.code == "NOT_FOUND"
    assert excinfo.value.http_status == 404
    assert unknown_id in excinfo.value.message


# --------------------------------------------------------------------------- #
# 用例 3：领域方法 search —— 精确 ID 分支（必须小写化，KEGG id 是小写）
# --------------------------------------------------------------------------- #
def test_search_with_id_style_query_lowercases_and_hits_exact_field(
    search_service, fake_search_repository
) -> None:
    # Arrange
    query = "HSA04115"

    # Act
    results = search_service.search(query)

    # Assert：精确命中固定 1.0，且已补全展示字段（可直接渲染节点）
    assert len(results) == 1
    assert results[0]["id"] == "hsa04115"
    assert results[0]["name"] == "p53 signaling pathway"
    assert results[0]["score"] == 1.0
    assert ("search", {"id": "hsa04115"}) in fake_search_repository.calls


# --------------------------------------------------------------------------- #
# 用例 4：领域方法 search —— 自由文本分支（走 rank，且 limit 生效）
# --------------------------------------------------------------------------- #
def test_search_free_text_falls_back_to_ranking_and_applies_limit(
    search_service, fake_search_repository
) -> None:
    # Arrange
    query = "p53 signaling"

    # Act
    results = search_service.search(query, limit=1)

    # Assert：排序结果被批量补全成完整命中（不再只有 id + score）
    assert len(results) == 1
    assert results[0]["id"] == "hsa04115"
    assert results[0]["name"] == "p53 signaling pathway"
    assert results[0]["score"] == 0.87
    assert ("rank", query) in fake_search_repository.calls
    # 补全走一次批量查询，而不是逐条回查（避免 N+1）
    assert _count(fake_search_repository, "get_pathways") == 1
    assert _count(fake_search_repository, "get_pathway") == 0


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HSA04115", "hsa04115"),  # KEGG 通路：统一小写
        ("map04115", "map04115"),
        ("hsa:7157", "hsa:7157"),  # KEGG 基因：保留冒号
        ("go:0006915", "GO:0006915"),  # GO：前缀大写
        ("r-hsa-109582", "R-HSA-109582"),  # Reactome：全大写
        ("wp254", "WP254"),  # WikiPathways
    ],
)
def test_normalize_identifier_recognises_id_families(raw: str, expected: str) -> None:
    # Arrange / Act
    from search_service import normalize_identifier

    # Assert
    assert normalize_identifier(raw) == expected


@pytest.mark.parametrize(
    "query",
    ["p53 signaling", "apoptosis pathway", "DNA repair", "p53", "a b"],
)
def test_normalize_identifier_leaves_free_text_alone(query: str) -> None:
    from search_service import normalize_identifier

    assert normalize_identifier(query) is None


def test_identifier_queries_bypass_fuzzy_ranking(search_service, fake_search_repository) -> None:
    """回归：GO / Reactome 形态不能再掉进模糊分支。"""
    # Act
    results = search_service.search("GO:0006915")

    # Assert
    assert results == []  # 替身里没这条，诚实返回空
    assert ("search", {"id": "GO:0006915"}) in fake_search_repository.calls
    assert _count(fake_search_repository, "rank") == 0


def test_write_invalidates_search_cache(search_service, fake_search_repository) -> None:
    """回归：写操作必须连检索缓存一起失效，否则改完还能搜到旧值。"""
    # Arrange：先把检索结果缓存上
    search_service.search("p53 signaling")
    search_service.search("p53 signaling")
    assert _count(fake_search_repository, "rank") == 1

    # Act
    search_service.create({"id": "hsa04010", "name": "MAPK signaling pathway"})
    search_service.search("p53 signaling")

    # Assert：缓存被清掉，第三次重新回源
    assert _count(fake_search_repository, "rank") == 2


def test_search_rejects_non_positive_limit(search_service) -> None:
    # Act / Assert
    with pytest.raises(ValidationError) as excinfo:
        search_service.search("p53", limit=0)

    assert excinfo.value.http_status == 422
    assert excinfo.value.detail == {"field": "limit"}


def test_search_rejects_too_short_query(search_service) -> None:
    # Arrange
    query = "a"

    # Act / Assert
    with pytest.raises(ValidationError) as excinfo:
        search_service.search(query)

    assert excinfo.value.http_status == 422
    assert excinfo.value.detail == {"min_length": 2}


# --------------------------------------------------------------------------- #
# 用例 5：校验钩子 _validate_create 被模板方法调用
# --------------------------------------------------------------------------- #
def test_create_rejects_payload_without_id(search_service) -> None:
    # Arrange
    bad_payload = {"name": "no id here"}

    # Act / Assert
    with pytest.raises(ValidationError) as excinfo:
        search_service.create(bad_payload)

    assert excinfo.value.detail == {"field": "id"}


def test_create_update_delete_round_trip(search_service) -> None:
    # Arrange
    payload = {"id": "hsa00010", "name": "Glycolysis"}

    # Act
    created = search_service.create(payload)
    updated = search_service.update("hsa00010", {"name": "Glycolysis (rev)"})
    removed = search_service.delete("hsa00010")

    # Assert
    assert created["id"] == "hsa00010"
    assert updated["name"] == "Glycolysis (rev)"
    assert removed is True
    with pytest.raises(NotFoundError):
        search_service.get("hsa00010")


# --------------------------------------------------------------------------- #
# 用例 6：未知异常被包装为 ServiceError，且 __cause__ 保留原始异常
# --------------------------------------------------------------------------- #
def test_unexpected_repository_error_is_wrapped_preserving_cause() -> None:
    # Arrange: 纯 mock 数据层，模拟底层炸掉
    repository = MagicMock(spec=SearchRepositoryProtocol, name="MockRepo")
    repository.get_pathway.side_effect = RuntimeError("db connection reset")
    service = SearchService(repository)

    # Act / Assert
    with pytest.raises(ServiceError) as excinfo:
        service.get("hsa04115")

    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert excinfo.value.code == "SERVICE_ERROR"
    assert excinfo.value.http_status == 500
    # 展示名在运行期按 type(self) 解析，因此继承来的模板方法也会显示真实子类名
    assert "SearchService.get" in excinfo.value.message
    assert "db connection reset" in excinfo.value.message


def test_wrap_unexpected_false_lets_raw_error_escape() -> None:
    # Arrange: 直接测装饰器开关（@service_error_handler(wrap_unexpected=False)）
    from base_service import service_error_handler

    class Boom:
        @service_error_handler(wrap_unexpected=False)
        def explode(self) -> None:
            raise ValueError("raw db error")

    # Act / Assert
    with pytest.raises(ValueError, match="raw db error"):
        Boom().explode()


# --------------------------------------------------------------------------- #
# 用例 7：装饰器自动记录「方法名 + 耗时」
# --------------------------------------------------------------------------- #
def test_decorator_logs_method_name_and_elapsed_ms(search_service, caplog) -> None:
    # Arrange
    caplog.set_level(logging.DEBUG)

    # Act: 用子类自己定义（而非继承）的领域方法，qualname 才是子类名
    search_service.search("hsa04115")

    # Assert
    messages = [record.getMessage() for record in caplog.records]
    assert any("SearchService.search" in message and "ms" in message for message in messages)
    # 用的是实例自己的 logger（service.<ClassName>），不是模块级 logger
    assert any(record.name == "service.SearchService" for record in caplog.records)


def test_log_call_records_duration_without_wrapping_errors() -> None:
    # Arrange: @log_call 只记录耗时，不做异常兜底
    from base_service import log_call

    class Sample:
        @log_call(level=logging.DEBUG)
        def read(self) -> str:
            return "ok"

        @log_call(level=logging.DEBUG)
        def explode(self) -> None:
            raise ValueError("raw db error")

    # Act / Assert: 成功路径正常返回，异常原样上抛（不被包装成 ServiceError）
    assert Sample().read() == "ok"
    with pytest.raises(ValueError, match="raw db error"):
        Sample().explode()


def test_error_path_also_logs_method_name_and_elapsed_ms(search_service, caplog) -> None:
    # Arrange
    caplog.set_level(logging.WARNING)

    # Act: 走 NotFoundError 分支
    with pytest.raises(NotFoundError):
        search_service.get("hsa99999")

    # Assert: 失败路径同样记录了方法名 + 耗时
    messages = [record.getMessage() for record in caplog.records]
    assert any("failed in" in message and "ms" in message for message in messages)


# --------------------------------------------------------------------------- #
# 用例 8：ServiceContainer 懒加载契约（service 之间只认 Protocol）
# --------------------------------------------------------------------------- #
def test_service_container_resolves_implementation_lazily_as_singleton(monkeypatch) -> None:
    # Arrange: 把一个假实现塞进 sys.modules，验证容器「首次访问才 import 且只建一次」
    import service_protocols

    class _StubSearchService:
        def search(self, query: str, limit: int = 20) -> list:
            return []

    package = ModuleType("services")
    package.__path__ = []  # type: ignore[attr-defined]
    module = ModuleType("services.search_service")
    module.SearchService = _StubSearchService  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "services", package)
    monkeypatch.setitem(sys.modules, "services.search_service", module)
    monkeypatch.setattr(service_protocols.services, "_instances", {})

    # Act
    first = service_protocols.services.search
    second = service_protocols.services.search

    # Assert
    assert isinstance(first, _StubSearchService)
    assert first is second  # 进程内单例
    assert isinstance(first, service_protocols.SearchServiceProtocol)  # 结构匹配 Protocol


# --------------------------------------------------------------------------- #
# 用例 9（回归）：基类模板方法必须显示**子类名**，不能退化成 BaseService.xxx
# --------------------------------------------------------------------------- #
def test_base_template_method_reports_subclass_name(search_service, caplog) -> None:
    # Arrange
    caplog.set_level(logging.DEBUG)

    # Act: get() 定义在 BaseService 上，但由 SearchService 实例调用
    search_service.get("hsa04115")

    # Assert: 展示名按 type(self) 运行期解析
    messages = [record.getMessage() for record in caplog.records]
    assert any("SearchService.get" in message for message in messages)
    assert not any("BaseService.get" in message for message in messages)


# --------------------------------------------------------------------------- #
# 用例 10（回归）：example_gene_service 的两个真实缺陷
# --------------------------------------------------------------------------- #
def test_gene_service_partial_update_accepts_payload_containing_id(
    in_memory_session,
) -> None:
    """回归：data 里带 "id" 时不能再抛 TypeError，且字符串主键要能命中 int 主键。"""
    # Arrange
    from example_gene_service import GeneService
    from repositories import GeneRepository, get_repository

    service = GeneService(get_repository(GeneRepository, in_memory_session))
    created = service.create(
        {"symbol": "TP53", "name": "tumor protein p53", "pathway_id": "hsa04115"}
    )

    # Act: 主键以字符串传入（模拟 URL 路径参数），payload 里又重复带了一次 id
    updated = service.update(str(created["id"]), {"id": created["id"], "name": "p53 (renamed)"})

    # Assert
    assert updated["name"] == "p53 (renamed)"
    assert updated["symbol"] == "TP53"  # 未提供的字段由 current 合并回填，未被抹掉
    assert service.get(str(created["id"]))["name"] == "p53 (renamed)"


def test_gene_service_rejects_non_integer_id_as_422(in_memory_session) -> None:
    # Arrange
    from example_gene_service import GeneService
    from repositories import GeneRepository, get_repository

    service = GeneService(get_repository(GeneRepository, in_memory_session))

    # Act / Assert: 非法主键归为 422（而不是漏成 500）
    with pytest.raises(ValidationError) as excinfo:
        service.get("not-a-number")
    assert excinfo.value.http_status == 422
    assert excinfo.value.detail == {"field": "id"}


def test_base_service_paginate_delegates_to_query_page_and_caches() -> None:
    """回归：`paginate()` 走 `_query_page` 钩子、原样返回 Page、且二次调用命中缓存。"""
    # Arrange: 纯 fake 子类，只实现 _query_page（不碰任何数据库）
    from base_service import BaseService

    class _PageService(BaseService[dict, str]):
        entity_name = "gene"
        enable_cache = True

        def __init__(self) -> None:
            super().__init__()
            self.page_calls = 0

        def _query_page(self, filters, *, limit, offset):  # type: ignore[override]
            self.page_calls += 1
            items = [GeneSchema(id=1, symbol="TP53", name="tumor protein p53")]
            return Page[GeneSchema](items=items, total=7, limit=limit, offset=offset)

    svc = _PageService()

    # Act
    first = svc.paginate(limit=20, offset=0)
    second = svc.paginate(limit=20, offset=0)

    # Assert
    assert first.total == 7
    assert first.limit == 20 and first.offset == 0
    assert first.page == 1 and first.pages == 1
    assert svc.page_calls == 1  # 第二次命中缓存，钩子只调一次
    assert first is second  # 缓存返回同一对象


def test_repository_protocol_declares_all_write_methods() -> None:
    """回归：SearchRepositoryProtocol 必须覆盖 BaseService 用到的写入钩子。"""
    # Arrange
    from unittest.mock import MagicMock

    # Act
    mock_repo = MagicMock(spec=SearchRepositoryProtocol, name="MockRepo")

    # Assert: 协议漏声明时，spec 会拦掉这些属性
    for method in ("get_pathway", "search", "rank", "create", "update", "delete"):
        assert hasattr(mock_repo, method)


# --------------------------------------------------------------------------- #
# 回归：检索 limit 必须透传数据层，而不是在服务层切片
# --------------------------------------------------------------------------- #
def test_search_forwards_limit_to_rank_instead_of_truncating_locally() -> None:
    """回归：`_fuzzy` 写成 `rank(q)[:limit]`，而 `rank()` 自带 LIMIT 50。

    于是 `search(limit=80)` 永远只回 50 条，且不报错不告警；更隐蔽的是 BM25
    只在前 50 条内归一化最高分，`score` 的代表性也随之失真。
    """
    # Arrange：80 条候选，rank 像真实实现一样按 limit 截断
    from search_service import SearchService

    class _WideRepository:
        def __init__(self, total: int) -> None:
            self.rows = {
                f"hsa{i:05d}": {"id": f"hsa{i:05d}", "name": f"pathway {i}"} for i in range(total)
            }
            self.rank_limits: list[int] = []

        def get_pathway(self, pathway_id: str) -> dict | None:
            return self.rows.get(pathway_id)

        def get_pathways(self, pathway_ids):
            return [self.rows[pid] for pid in pathway_ids if pid in self.rows]

        def search(self, **filters):
            return [
                row
                for row in self.rows.values()
                if all(row.get(k) == v for k, v in filters.items())
            ]

        def rank(self, query: str, limit: int = 50):
            self.rank_limits.append(limit)
            return [(pid, 1.0) for pid in list(self.rows)[:limit]]

    repository = _WideRepository(80)
    service = SearchService(repository)

    # Act
    hits = service.search("mapk cascade", limit=80)

    # Assert
    assert repository.rank_limits == [80]  # 上限由调用方决定，不被数据层默认值截断
    assert len(hits) == 80


def test_gene_service_write_invalidates_search_cache(in_memory_session) -> None:
    """回归：`GeneService.search` 缓存域是 "search"，但 `write_invalidates` 只有 "list"。

    结果是改完 symbol 后，旧关键词仍能命中缓存里的旧行（最长 cache_ttl=60s）。
    这正是 `base_service` 里写明的那条约束：「检索型服务必须扩展这一项」。
    """
    # Arrange
    from example_gene_service import GeneService
    from repositories import GeneRepository, get_repository
    from utils.cache import MemoryBackend

    cache = MemoryBackend()
    service = GeneService(get_repository(GeneRepository, in_memory_session), cache=cache)
    # name 里刻意不含 "TP53"，否则改完 symbol 后旧关键词仍会通过 name 命中
    created = service.create({"symbol": "TP53", "name": "tumor protein"})

    assert [g.id for g in service.search("TP53")] == [created["id"]]  # 首次查询写入缓存

    # Act
    service.update(str(created["id"]), {"symbol": "P53"})

    # Assert：旧关键词不得再返回旧行；新关键词要能查到
    assert service.search("TP53") == []
    assert [g.id for g in service.search("P53")] == [created["id"]]
