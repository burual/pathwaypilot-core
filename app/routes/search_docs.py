"""app/routes/search_docs.py — `/api/search` 的文档载荷。

与 `genes_docs.py` / `viz_docs.py` 同一约定：路由是**逻辑**，文档是**数据**。
"""

from __future__ import annotations

from typing import Any

from app.openapi_models import ApiEnvelope
from schemas import PathwaySearchHit

__all__ = [
    "OK_SEARCH",
    "QUERY_ERROR",
    "SEARCH_DESC",
    "SEARCH_TAG",
]

SEARCH_TAG = "search"

SEARCH_DESC = """
按自由文本检索通路，返回**带展示字段的相关性排序结果**。

与 `/api/genes` 的分页列表不同，本接口是**相关性检索**：结果按分数降序，
`limit` 是"最多返回几条"，不提供 `offset`（相关性排序的分页收益很低，且
BM25 分数会随页漂移，翻页看到的分数不可比较）。

### 排序语义

- **标识符形态**（`hsa04115` / `GO:0006915` / `R-HSA-109582` / `WP254`）或
  显式 `exact=true`：走主键精确匹配，命中分数固定 `1.0`；
- **其余输入**：走 SQLite FTS5 的 BM25，字段权重为
  `name 10 / category 5 / organism 1`，分数按本批最高分归一化到 `1.0`；
- 索引不可用时降级为 `LIKE` 子串扫描（有结果、**无相关性**，分数固定 `0.5`）。

### 结果的用途

`PathwaySearchHit` 直接提供渲染网络图所需的三个字段：

| 字段 | 视觉用途 |
|---|---|
| `name` | 节点/列表标签 |
| `category` | 分组着色 |
| `gene_count` | 节点大小（表达"这条通路有多重"） |

拿到 `id` 后可继续调 `GET /api/viz/network/{id}` 取该通路的拓扑图。

### 边界

- `q` 长度不足 2 时返回 `422`（单字符查询只会命中大半个库，没有检索意义）；
- 空结果**不是错误**：返回 `200` + `data: []`；
- 结果是进程级缓存（TTL 120s）。绕过 Service 的批量导入（如 KGML CLI）后，
  需要显式失效检索缓存，否则最长 120s 内看到旧结果。
"""

_EX_SEARCH: dict[str, Any] = {
    "success": True,
    "data": [
        {
            "id": "hsa04115",
            "name": "p53 signaling pathway",
            "category": "Cellular community - eukaryotes",
            "organism": "hsa",
            "gene_count": 86,
            "score": 1.0,
        },
        {
            "id": "hsa04210",
            "name": "Apoptosis",
            "category": "Cell growth and death",
            "organism": "hsa",
            "gene_count": 136,
            "score": 0.6231,
        },
    ],
    "message": "ok",
    "meta": {"query": "p53", "limit": 20, "exact": False, "count": 2},
    "error": None,
}

OK_SEARCH: dict[int | str, dict[str, Any]] = {
    200: {
        "model": ApiEnvelope[list[PathwaySearchHit]],
        "description": "检索成功，data 为按相关性降序的通路列表（含 name/category/gene_count）",
        "content": {"application/json": {"example": _EX_SEARCH}},
    }
}

QUERY_ERROR: dict[int | str, dict[str, Any]] = {
    422: {
        "description": "参数不合法：`q` 少于 2 个字符、`limit` 越界（1–50）。",
        "content": {
            "application/json": {
                "example": {
                    "success": False,
                    "data": None,
                    "message": "query too short",
                    "meta": {
                        "errors": [
                            {
                                "loc": ["query", "q"],
                                "msg": "String should have at least 2 characters",
                            }
                        ]
                    },
                    "error": {
                        "code": "VALIDATION_ERROR",
                        "message": "query too short",
                        "detail": {"min_length": 2},
                    },
                }
            }
        },
    }
}
