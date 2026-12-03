"""tests/test_search_api.py — `GET /api/search` 的 HTTP 契约测试。

这些用例全部跑真实链路：真实路由 → 真实 service → 真实 repository → 内存
SQLite（含 FTS5）。只有会话来源被 `client` fixture 换掉，所以能同时验证
「检索排序」「字段补全」「错误码」三件事。
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.integration


def _seed(db_engine: Any) -> None:
    """写入三条通路（直接走 ORM，模拟 KGML CLI 的导入结果）。"""
    from sqlalchemy.orm import Session

    from db_models import Pathway

    with Session(db_engine) as session:
        session.add_all(
            [
                Pathway(
                    id="hsa04115",
                    name="p53 signaling pathway",
                    category="Cellular processes",
                    organism="hsa",
                    gene_count=86,
                ),
                Pathway(
                    id="hsa04210",
                    name="Apoptosis",
                    category="Cellular processes",
                    organism="hsa",
                    gene_count=136,
                ),
                Pathway(
                    id="hsa04110",
                    name="Cell cycle",
                    category="Cellular processes",
                    organism="hsa",
                    gene_count=124,
                ),
            ]
        )
        session.commit()


def _hits(response: Any) -> list[dict[str, Any]]:
    body = response.json()
    assert body["success"] is True
    return body["data"]


# --------------------------------------------------------------------------- #
# 正常路径
# --------------------------------------------------------------------------- #
def test_search_returns_display_fields_needed_by_network_viz(client: Any, db_engine: Any) -> None:
    """检索结果必须自带渲染字段，否则前端拿到 id 只能画一排编号。

    `name` 是节点标签、`category` 是分组着色、`gene_count` 是节点大小 ——
    P0 验收里"检索结果可渲染"指的就是这三个字段不缺。
    """
    _seed(db_engine)

    hits = _hits(client.get("/api/search", params={"q": "p53"}))

    assert hits, "FTS 索引应能命中 p53 signaling pathway"
    top = hits[0]
    assert top["id"] == "hsa04115"
    assert top["name"] == "p53 signaling pathway"
    assert top["category"] == "Cellular processes"
    assert top["gene_count"] == 86
    assert top["score"] == 1.0  # 本批最高分归一化为 1.0


def test_search_orders_by_relevance(client: Any, db_engine: Any) -> None:
    """`cell cycle` 应把 hsa04110 排在前面，而不是按主键/插入顺序。"""
    _seed(db_engine)

    hits = _hits(client.get("/api/search", params={"q": "cell cycle"}))

    assert hits[0]["id"] == "hsa04110"
    scores = [hit["score"] for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_exact_identifier_matches_primary_key(client: Any, db_engine: Any) -> None:
    _seed(db_engine)

    hits = _hits(client.get("/api/search", params={"q": "hsa04210"}))

    assert [hit["id"] for hit in hits] == ["hsa04210"]
    assert hits[0]["score"] == 1.0


def test_search_exact_flag_forces_id_lookup(client: Any, db_engine: Any) -> None:
    """`exact=true` 允许调用方跳过形态判断，直接把 q 当 id（大小写不敏感）。"""
    _seed(db_engine)

    hits = _hits(client.get("/api/search", params={"q": "HSA04110", "exact": True}))

    assert [hit["id"] for hit in hits] == ["hsa04110"]


def test_search_meta_echoes_request(client: Any, db_engine: Any) -> None:
    _seed(db_engine)

    body = client.get("/api/search", params={"q": "p53", "limit": 5}).json()

    assert body["meta"] == {
        "query": "p53",
        "limit": 5,
        "exact": False,
        "count": len(body["data"]),
    }


def test_search_empty_result_is_not_an_error(client: Any, db_engine: Any) -> None:
    """空结果 = 200 + `[]`。把"没命中"当错误会让前端把正常情况当故障处理。

    ⚠️ 检索词要选**任何通路都不含**的 token：`no-such-pathway-xyz` 会被切成
    `no/such/pathway/xyz` 后以 OR 连接，其中的 `pathway` 会命中所有通路名 ——
    这不是 bug，是"部分命中也要给结果"的召回语义（分数会随命中 token 数下降）。
    """
    _seed(db_engine)

    response = client.get("/api/search", params={"q": "zzzqqq"})

    assert response.status_code == 200
    assert _hits(response) == []


def test_search_limit_caps_result_length(client: Any, db_engine: Any) -> None:
    _seed(db_engine)

    hits = _hits(client.get("/api/search", params={"q": "pathway", "limit": 1}))

    assert len(hits) == 1


# --------------------------------------------------------------------------- #
# 错误路径：入参问题一律 422，且带统一错误信封
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({"q": "a"}, "q 少于 2 个字符"),
        ({"q": ""}, "q 为空"),
        ({"q": "p53", "limit": 0}, "limit 下界"),
        ({"q": "p53", "limit": 51}, "limit 上界"),
    ],
)
def test_search_rejects_invalid_query_params(
    client: Any, params: dict[str, Any], reason: str
) -> None:
    response = client.get("/api/search", params=params)

    assert response.status_code == 422, reason
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"


def test_search_requires_q(client: Any) -> None:
    response = client.get("/api/search")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


# --------------------------------------------------------------------------- #
# 装配：缓存必须来自进程级后端
# --------------------------------------------------------------------------- #
def test_search_service_is_wired_with_shared_cache() -> None:
    """回归：`SearchService.__init__` 曾只接收 repository，cache 参数被吞掉。

    后果不是"慢一点"而是**缓存完全失效**：FastAPI 每请求新建 service，
    默认的 `SimpleTTLCache()` 随实例创建、随请求销毁，`cache_ttl=120`
    永远等不到第二次命中。
    """
    from app.deps import get_search_service, shared_cache
    from base_service import SimpleTTLCache
    from repositories import PathwaySearchRepository

    class _FakeSession:
        pass

    service = get_search_service(_FakeSession())  # type: ignore[arg-type]

    assert service.enable_cache is True
    assert service._cache is shared_cache()
    assert not isinstance(service._cache, SimpleTTLCache)
    # 仓储类型也要对：不能因为注入缓存而把 repository 拼错
    assert isinstance(service._repo, PathwaySearchRepository)
