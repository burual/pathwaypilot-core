"""app/routes/search.py — 通路检索路由（/api/search）。

分工与 `/api/genes` 一致：路由只解析入参、调 service、套信封；排序在
`repositories/pathway_search_repository.py`（FTS5 + bm25），字段补全在
`search_service.py`。

⚠️ 为什么单独一条路由而不是塞进 `/api/viz/*`：检索是**数据能力**，不属于渲染。
`/api/viz/network/{id}` 吃的是 id，本接口负责把"用户输入的自然语言"变成
"可渲染的 id + 展示字段"，两者串起来才是 P0 的端到端链路。
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from app.deps import get_search_service
from app.routes.search_docs import OK_SEARCH, QUERY_ERROR, SEARCH_DESC, SEARCH_TAG
from search_service import SearchService
from utils.response import success

__all__ = ["router"]

router = APIRouter(prefix="/api/search")

ServiceDep = Annotated[SearchService, Depends(get_search_service)]


@router.get(
    "",
    tags=[SEARCH_TAG],
    summary="检索通路（相关性排序）",
    response_description="检索成功，data 为按相关性降序的通路列表",
    description=SEARCH_DESC,
    responses={**OK_SEARCH, **QUERY_ERROR},
)
def search_pathways(
    svc: ServiceDep,
    q: Annotated[
        str,
        Query(
            min_length=2,
            max_length=200,
            description="检索词。支持自由文本（走 BM25）与标识符（走精确匹配）。",
            examples=["p53", "apoptosis", "hsa04115", "GO:0006915"],
        ),
    ],
    limit: Annotated[
        int,
        Query(ge=1, le=50, description="最多返回条数，1–50。", examples=[20]),
    ] = 20,
    exact: Annotated[
        bool,
        Query(
            description="强制走主键精确匹配（把 `q` 当作通路 id）。默认按形态自动判断。",
            examples=[False],
        ),
    ] = False,
) -> Any:
    """检索通路。

    ⚠️ `limit` 上限卡在 50 不是随意定的：FTS5 的 bm25 排序在深翻页时分数会
    随批次漂移，而本接口不提供 `offset` —— 超过 50 条的结果集对"选一条路径
    去看图"这个用途没有增量价值，只会让 LLM 的 tool 调用拿到一屏噪声。
    """
    hits = svc.search(q, limit=limit, exact=exact)
    return success(
        hits,
        "ok",
        query=q,
        limit=limit,
        exact=exact,
        count=len(hits),
    )
