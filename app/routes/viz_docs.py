"""app/routes/viz_docs.py — `viz` / `skills` 两条路由的文档载荷。

路由是**逻辑**，文档是**数据** —— 与 `genes_docs.py` 同一约定：
markdown 说明、JSON 示例、`responses` 条目集中在这里，路由文件只保留接口形状。
"""

from __future__ import annotations

from typing import Any

from app.openapi_models import ApiEnvelope
from viz.spec import VizSpec

__all__ = [
    "CHARTS_DESC",
    "EXECUTE_DESC",
    "LARGE_GRAPH_DESC",
    "NETWORK_DESC",
    "OK_CHARTS",
    "OK_EXECUTE",
    "OK_LARGE_GRAPH",
    "OK_NETWORK",
    "OK_PROMPT",
    "OK_RENDER",
    "OK_SEARCH_GRAPH",
    "OK_TOOLS",
    "PROMPT_DESC",
    "RENDER_DESC",
    "SEARCH_GRAPH_DESC",
    "SKILLS_TAG",
    "TOOLS_DESC",
    "VIZ_TAG",
]

VIZ_TAG = "viz"
SKILLS_TAG = "skills"


# --------------------------------------------------------------------------- #
# 示例报文（真实运行时结构；null 在 /docs 里会被框架剥掉，以 description 为准）
# --------------------------------------------------------------------------- #
_EX_CHARTS: dict[str, Any] = {
    "success": True,
    "data": {
        "charts": [
            {
                "chart_type": "volcano",
                "modes": ["2d"],
                "implemented": True,
                "description": "火山图：log2FC 对 -log10(padj)，按显著性着色。",
            },
            {
                "chart_type": "embedding",
                "modes": ["2d", "3d"],
                "implemented": True,
                "description": "PCA/t-SNE/UMAP 散点；3D 可旋转观察。",
            },
        ]
    },
    "message": "ok",
    "meta": {},
    "error": None,
}

_EX_RENDER: dict[str, Any] = {
    "success": True,
    "data": {
        "chart_type": "volcano",
        "mode": "2d",
        "data": {
            "traces": [
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": "Up",
                    "x": [2.1],
                    "y": [3.0],
                    "text": ["TP53"],
                    "marker": {"color": "#D73027", "size": 8},
                }
            ]
        },
        "encoding": {"x": "log2FoldChange", "y": "-log10(padj)", "title": "Volcano"},
        "stats": {
            "up": 1,
            "down": 0,
            "ns": 1,
            "total": 2,
            "padj_cutoff": 0.05,
            "lfc_cutoff": 1.0,
        },
        "warnings": [],
    },
    "message": "rendered",
    "meta": {},
    "error": None,
}

_EX_NETWORK: dict[str, Any] = {
    "success": True,
    "data": {
        "chart_type": "network",
        "mode": "2d",
        "data": {
            "nodes": [
                {"id": "10", "label": "ATM", "kind": "gene", "x": 320.0, "y": 260.0, "degree": 2}
            ],
            "edges": [
                {"source": "10", "target": "9", "relation": "PPrel", "subtype": "activation"}
            ],
            "traces": [
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "relations",
                    "x": [320.0, 420.0, None],
                    "y": [260.0, 300.0, None],
                },
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": "gene",
                    "x": [320.0],
                    "y": [260.0],
                    "text": ["ATM"],
                },
            ],
        },
        "encoding": {
            "x": "x",
            "y": "y",
            "label": "label",
            "group": "kind",
            "title": "hsa04115",
            "layout": "auto",
            "seeded": True,
            "label_policy": "top_degree",
        },
        "stats": {
            "node_count": 74,
            "edge_count": 69,
            "layout": "auto",
            "seeded": True,
            "iterations": 30,
            "labelled": 25,
            "stress": 0.18,
            "neighborhood_preservation": 0.62,
            "crossings_per_1k_pairs": 12.5,
            "components": 1,
            "source": "kgml",
        },
        "warnings": [],
    },
    "message": "rendered",
    "meta": {},
    "error": None,
}

_EX_SEARCH_GRAPH: dict[str, Any] = {
    "success": True,
    "data": {
        "chart_type": "network",
        "mode": "2d",
        "data": {
            "nodes": [
                {
                    "id": "hsa04210",
                    "label": "Apoptosis",
                    "kind": "pathway",
                    "x": 402.5,
                    "y": 318.0,
                    "degree": 2,
                    "score": 1.0,
                    "size": 22.0,
                    "opacity": 1.0,
                    "z_order": 4,
                    "label_shown": True,
                },
                {
                    "id": "hsa04215",
                    "label": "Apoptosis - multiple species",
                    "kind": "pathway",
                    "x": 520.0,
                    "y": 402.0,
                    "degree": 1,
                    "score": 0.97,
                    "size": 18.4,
                    "opacity": 0.83,
                    "z_order": 3,
                    "label_shown": True,
                },
            ],
            "edges": [
                {
                    "source": "hsa04210",
                    "target": "hsa04215",
                    "relation": "gene_overlap",
                    "subtype": "Jaccard 0.31",
                }
            ],
        },
        "encoding": {
            "x": "x",
            "y": "y",
            "label": "label",
            "group": "kind",
            "title": "检索「apoptosis」的相关通路",
            "layout": "auto",
            "label_policy": "top_relevance",
            "salience_method": "relevance",
        },
        "stats": {
            "node_count": 8,
            "edge_count": 9,
            "layout": "auto",
            "layout_used": "force",
            "seeded": False,
            "iterations": 120,
            "labelled": 8,
            "selection": "mmr",
            "pool_size": 18,
            "selected": 8,
            "mmr_lambda": 0.6,
            "mmr_threshold": 0.0,
            "mmr_redundancy_floor": 0.2,
            "mmr_stop_reason": "k_reached",
            "mmr_effective": True,
            "mmr_topk_overlap": 6,
            "mmr_dropped": 10,
            "diversity_before": 0.031,
            "diversity_after": 0.024,
            "distinct_scores": 4,
            "salience_method": "relevance",
            "salience_status": "ok",
            "salience_spearman": 1.0,
            "nodes_without_score": 0,
            "relevance_min": 0.41,
            "relevance_max": 1.0,
            "source": "retrieval",
            "quality_status": "ok",
            "quality_severity": 0.0,
            "quality_issues": [],
            "quality_thresholds": {
                "max_stress": 0.45,
                "max_crossings": 150.0,
                "min_neighborhood": 0.3,
                "min_stress_coverage": 0.5,
            },
            "stress_coverage": 0.875,
            "layout_stability": "incremental",
            "prior_matched": 8,
            "drift_budget": 0.15,
            "drift_cost": 0.0172,
            "drift_worst": 0.041,
            "drift_matched": 8,
            "drift_added": 0,
            "drift_removed": 0,
            "drift_within_budget": True,
        },
        "warnings": [],
    },
    "message": "rendered",
    "meta": {"query": "apoptosis", "limit": 8, "pool": 30, "hits": 18, "selected": 8},
    "error": None,
}

_EX_TOOLS: dict[str, Any] = {
    "success": True,
    "data": {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "render_chart",
                    "description": "按图型与 2d/3d 模式渲染，返回 VizSpec。",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
    },
    "message": "ok",
    "meta": {},
    "error": None,
}

_EX_PROMPT: dict[str, Any] = {
    "success": True,
    "data": {
        "prompt": (
            "你是 PathwayPilot 的可视化助手。先调用 describe_dataset，"
            "默认 2D，仅 embedding 使用 3D。"
        )
    },
    "message": "ok",
    "meta": {},
    "error": None,
}

_EX_EXECUTE: dict[str, Any] = {
    "success": True,
    "data": {"name": "render_chart", "result": _EX_RENDER["data"]},
    "message": "executed",
    "meta": {},
    "error": None,
}


# --------------------------------------------------------------------------- #
# responses 条目（`model=` 会注册进 OpenAPI components，供 /docs 展示字段）
# --------------------------------------------------------------------------- #
OK_CHARTS: dict[int | str, dict[str, Any]] = {
    200: {
        "model": ApiEnvelope[Any],
        "description": "查询成功，data.charts 为图型清单（含 modes 与 implemented）",
        "content": {"application/json": {"example": _EX_CHARTS}},
    }
}

OK_RENDER: dict[int | str, dict[str, Any]] = {
    200: {
        "model": ApiEnvelope[VizSpec],
        "description": "渲染成功，data 为 VizSpec（traces + encoding + stats + warnings）",
        "content": {"application/json": {"example": _EX_RENDER}},
    }
}

OK_NETWORK: dict[int | str, dict[str, Any]] = {
    200: {
        "model": ApiEnvelope[VizSpec],
        "description": "渲染成功，data 为 VizSpec（nodes/edges/traces + 布局质量指标）",
        "content": {"application/json": {"example": _EX_NETWORK}},
    }
}

OK_SEARCH_GRAPH: dict[int | str, dict[str, Any]] = {
    200: {
        "model": ApiEnvelope[VizSpec],
        "description": (
            "渲染成功，data 为 VizSpec；stats 含 mmr_*（子图选择）与 salience_*"
            "（相关性守恒）两组指标，每个 node 带 score / size / opacity / z_order"
            " / label_shown"
        ),
        "content": {"application/json": {"example": _EX_SEARCH_GRAPH}},
    }
}

_EX_LARGE_GRAPH: dict[str, Any] = {
    "success": True,
    "message": "aggregated",
    "data": {
        "spec": {
            "chart_type": "network",
            "mode": "2d",
            "data": {
                "nodes": [
                    {
                        "id": "cluster_0",
                        "label": "社区 0（125 节点）",
                        "kind": "cluster",
                        "x": 462.1,
                        "y": 215.3,
                        "degree": 7,
                        "score": 0.93,
                        "size": 20.4,
                        "opacity": 1.0,
                        "z_order": 5,
                        "label_shown": True,
                    }
                ],
                "edges": [
                    {
                        "source": "cluster_0",
                        "target": "cluster_3",
                        "relation": "aggregate",
                        "subtype": "40 条原始边",
                        "weight": 40.0,
                    }
                ],
                "traces": [],
            },
            "encoding": {
                "x": "x",
                "y": "y",
                "label": "label",
                "group": "kind",
                "title": "通路全景（社区视图）",
            },
            "stats": {
                "n_total": 5000,
                "n_shown": 40,
                "n_edge_total": 29636,
                "n_edge_shown": 450,
                "cluster_count": 40,
                "community_modularity": 0.9713,
                "louvain_levels": 3,
                "louvain_resolution": 1.0,
                "louvain_resolution_policy": "auto",
                "louvain_plateau_width": 4.159,
                "louvain_candidates": 5,
                "aggregation_applied": True,
                "zoom_level": "community",
                "cache_status": "miss",
            },
            "warnings": [
                "已把 5000 个节点聚合成 40 个社区视图（原始 29636 条边，显示 450 条）；"
                "这是聚合后的概览，不是全部节点。放大到 node 级别可看个体。"
            ],
        },
        "clusters": [
            {
                "id": "cluster_0",
                "community": 0,
                "label": "社区 0（125 节点）",
                "member_count": 125,
                "member_ids": ["n00000", "n00001"],
                "x": 462.1,
                "y": 215.3,
            }
        ],
    },
    "meta": {"n_total": 5000, "n_shown": 40, "cluster_count": 40, "expandable": 40},
    "error": None,
}

OK_LARGE_GRAPH: dict[int | str, dict[str, Any]] = {
    200: {
        "model": ApiEnvelope[Any],
        "description": (
            "渲染成功，data.spec 为社区视图 VizSpec，data.clusters 为可展开簇索引"
            "（id / member_ids / x / y）；spec.stats 含 n_total / n_shown / "
            "cluster_count / aggregation_applied / zoom_level 五个诚实性字段，"
            "并附 community_modularity（划分 Q）、louvain_levels（实际层数）、"
            "louvain_resolution（选中的 γ）、louvain_plateau_width（该划分在 γ 上的"
            "稳定跨度）与 louvain_candidates（扫了几档）；cache_status 说明本次是"
            "整份复用（hit）/ 只复用划分（partial）/ 全部重算（miss）/ 未启用（off）"
        ),
        "content": {"application/json": {"example": _EX_LARGE_GRAPH}},
    }
}

OK_TOOLS: dict[int | str, dict[str, Any]] = {
    200: {
        "model": ApiEnvelope[Any],
        "description": "导出成功，data.tools 为 OpenAI function-calling 工具数组",
        "content": {"application/json": {"example": _EX_TOOLS}},
    }
}

OK_PROMPT: dict[int | str, dict[str, Any]] = {
    200: {
        "model": ApiEnvelope[Any],
        "description": "导出成功，data.prompt 为系统提示词（markdown）",
        "content": {"application/json": {"example": _EX_PROMPT}},
    }
}

OK_EXECUTE: dict[int | str, dict[str, Any]] = {
    200: {
        "model": ApiEnvelope[Any],
        "description": "执行成功，data.result 为该能力的返回值（通常是 VizSpec）",
        "content": {"application/json": {"example": _EX_EXECUTE}},
    }
}


# --------------------------------------------------------------------------- #
# description（markdown）
# --------------------------------------------------------------------------- #
CHARTS_DESC = """
列出可视化层支持的图型、可用渲染模式与实现状态。

**输出**

`200 OK`，`data.charts` 为数组，每项包含：

* `chart_type`：图型标识（`volcano` / `heatmap` / `embedding` / …）
* `modes`：该图型支持的渲染模式（`2d` / `3d`）
* `implemented`：P0 是否已接入
* `description`：一句话说明

```bash
curl -s http://localhost:8000/api/viz/charts
```
"""

RENDER_DESC = """
按图型与 2D/3D 模式渲染，返回与 Plotly 兼容的 `VizSpec`。

**输入**

* `chart_type`：必填，取值见 `GET /api/viz/charts`。
* `mode`：`2d`（默认）或 `3d`。
* `data`：图型相关 ——
  * `volcano`：`log2FoldChange` + `padj`（或 `records`）；
  * `heatmap`：`matrix`（二维数组）；
  * `embedding`：`coords`（每行一个样本）；
  * `network`：`nodes`（每项含 `id`）+ `edges`（`source`/`target`）。
* `encoding`：阈值（`padj_cutoff` / `lfc_cutoff`）、`zscore`、坐标轴标签等；
  `network` 另支持 `layout` / `iterations` / `label_top_n`。
* `title`：可选标题。

**2D/3D 约定**

* 火山图固定 2D —— 3D 无信息增量，传入 `3d` 会自动降级并在 `warnings` 说明。
* 热图 `3d` 输出 `surface` 曲面，`2d` 输出 `heatmap`。
* 嵌入 `3d` 输出 `scatter3d`，要求每行至少 3 列坐标。

```bash
curl -s -X POST http://localhost:8000/api/viz/render \\
  -H 'Content-Type: application/json' \\
  -d '{"chart_type":"volcano","mode":"2d",
       "data":{"log2FoldChange":[2.1,-0.4],"padj":[0.001,0.4]}}'
```

参数非法（阈值越界、矩阵不矩形、维度不足）返回 `422 VALIDATION_ERROR`。
"""

NETWORK_DESC = """
读取某条通路的拓扑并渲染成网络图，返回与 Plotly 兼容的 `VizSpec`。

**数据从哪来**

* 优先用 `pathway_nodes` / `pathway_edges`（由 `python -m sources.kegg <id>` 导入的
  KGML 拓扑）；
* 该通路还没导入拓扑时，自动回退为「通路–基因」二部图（`stats.source = "bipartite"`，
  并在 `warnings` 里说明缺少方向与激活/抑制语义）。

**布局策略（`layout`）**

* `auto`（默认）：节点带 KEGG 原生坐标时，用坐标作种子 + 少量重叠松弛；
  **质量门判定不达标时会依次尝试力导向、1.6× 迭代的力导向**，按逐指标超额度择优，
  并在 `warnings` 写明"从什么换到什么、应力/交叉各是多少"；
* `seed`：强制使用坐标种子，缺坐标时回退力导向。**显式 `seed` 时质量门不会重排** ——
  用户要的官方坐标不能被偷偷换掉；
* `force`：忽略坐标，从头跑力导向；
* `incremental`：用上一次布局当种子做低温微调（本端点不接管快照，恒为 `fresh`；
  需要稳定性的检索图见 `/api/viz/search-graph` 的 `stable` 参数）。

⚠️ 网络图**只支持 2D**。传 `mode=3d` 会降级为 2D 并写一条 warning ——
三维透视会让「看起来近」误导连通判断。

⚠️ **本端点不写布局快照**：KGML 拓扑图的坐标来自 KEGG 官方图（`layout=seed`），
本来就是稳定的；反复渲染得到同一张图，不需要增量布局。

**布局质量指标与质量门（`stats`）**

| 指标 | 含义 | 期望 |
|------|------|------|
| `stress` | 图距离与屏幕距离的失配程度 | `≤ 0.45` |
| `stress_coverage` | 参与应力计算的节点占比 | `≥ 0.50`；低于它 `stress` 不可信 |
| `neighborhood_preservation` | 布局近邻与图上近邻的重合率 | `≥ 0.30` |
| `crossings_per_1k_pairs` | 每千对边的交叉数（抽样） | `≤ 150`，`E ≥ 8` 才判 |
| `quality_status` / `quality_issues` | 质量门结论与逐条判定 | 见下 |

单看交叉数会被"优化"而非"改善"（把节点挤到角落也能减交叉），必须与 `stress`、
`neighborhood_preservation` 联合判定。`stress = 0.0` 同样不等于"完美" —— 应力只在
连通分量内部有定义，全孤点图的 stress 恰好为 0，此时 `stress_coverage` 也会是 0。

**降级（`on_bad_layout`）**：默认 `degrade`，但只在"一条边都没有且存在可排序的量"时
才真的换成排序条形图。KGML 拓扑图的 0 边（代谢通路底物/产物关系在 `<reaction>` 里、
当前未解析）既没有相关性分数、度数又全为 0，**不会**被降级成 268 根等长条。

```bash
curl -s 'http://localhost:8000/api/viz/network/hsa04115?layout=auto&iterations=60'

# 质量门只报告不降级
curl -s 'http://localhost:8000/api/viz/network/hsa04115?on_bad_layout=report'
```

通路不存在返回 `404 NOT_FOUND`；参数越界返回 `422 VALIDATION_ERROR`。
"""

SEARCH_GRAPH_DESC = """
把一次**检索的结果集**渲染成网络图：节点是命中的通路，边是通路之间的基因重叠度。

**为什么单独一个端点**

`/api/viz/network/{id}` 的节点属于同一条通路 —— 相关性全部相同，没有顺序可
守恒。本端点给出的是"多分数"图：`score` 取自 BM25，因此可以真正检验
**相关性守恒映射**（P1.1）：越相关的通路，点越大、越不透明、越晚绘制（压在上面）、
越优先拿到文字标签。

**节点怎么选（P1.2 MMR）**

先从检索取 `pool` 条候选，再用 MMR 在"相关性"与"基因层面不重复"之间贪心取舍：

```
MMR(p) = argmax [ λ·r(p) − (1−λ)·penalty(p) ]
penalty(p) = max(0, max_{s∈S} sim(p,s) − floor) / (1 − floor)
```

* `λ`（参数名 `lambda`，默认 0.6）：1 严格退化为 top-k，0 为纯多样性；
* `floor`（`redundancy_floor`，默认 0.2）：**只惩罚近重复**。它必须高于连边阈值
  `min_similarity`（0.08），否则去重会把边一起消掉；
* 第一个节点无条件入选，`τ`（边际收益下限）只对后续轮次生效，上界卡在 `λ`。

⚠️ `lambda` 是 Python 保留字，`requests` 里要写 `params={"lambda": 0.6}`。

**节点与边**

* 节点：`id` = 通路 id，`label` = 通路名，`score` = 检索分数，`kind` 固定为 `pathway`；
* 边：`gene_overlap`，权重 = 两条通路基因集合的 Jaccard 相似度；
* 边数上限为 `3 × 节点数`，只保留最强的边 —— 少而准的边比全而糊的边有信息量。

**子图选择诊断（`stats`）**

| 字段 | 含义 |
|------|------|
| `selection` | `mmr` / `top_k`（`mmr=false` 时） |
| `pool_size` / `selected` | 召回池大小 / 实际画出的节点数 |
| `mmr_effective` | 选中集合是否**真的**不同于按分数降序的前 N 个 |
| `mmr_topk_overlap` | 与 top-k 的交集；等于 `selected` 说明 MMR 没起作用 |
| `mmr_stop_reason` | `k_reached` / `below_threshold` / `exhausted` / `empty` |
| `diversity_before` / `diversity_after` | 全池 / 子集的平均两两 Jaccard；`null` = 不足 2 个节点 |
| `distinct_scores` | 池内不同分数个数；远小于 `pool_size` 说明 BM25 大量并列 |

`mmr_effective=false` 不是故障：池子不够大、相似度全为 0、或分数阶梯够陡时，
MMR 与 top-k 结果相同 —— 此时 `warnings` 会明说"没有发生子图选择"。

**相关性守恒（`stats`）**

| 字段 | 含义 |
|------|------|
| `salience_method` | `relevance`（按分数编码）/ `degree`（无分数时按度数） |
| `salience_spearman` | `rank(score)` 与 `rank(视觉显著性)` 的秩相关，验收线 0.80 |
| `salience_status` | `ok` / `degenerate`（分数全同，测不出）/ `violated`（映射被破坏） |
| `nodes_without_score` | 缺分数的节点数（缺失按最低分处理，并在 `warnings` 说明） |

每个节点还会带 `size` / `opacity` / `z_order` / `label_shown`，前端与 LLM 都能
直接读到"这个节点为什么看起来更重要"，不必自己反推。

**布局质量门（P1.3，`stats`）**

渲染后按四个指标逐项判定，问题分两层 —— **能不能靠重排修好**：

| 指标 | 阈值 | 层 |
|------|------|----|
| `stress` | ≤ 0.45 | layout（换布局 / 加迭代可能修好） |
| `crossings_per_1k_pairs` | ≤ 150（`E ≥ 8` 才判） | layout |
| `neighborhood_preservation` | ≥ 0.30（`N ≥ 4` 才判） | layout |
| `stress_coverage` | ≥ 0.50（`N ≥ 6` 才判） | structure（分量划分变了才能改） |
| `edge_count == 0` | — | structure（没边不是布局失败） |

| 字段 | 含义 |
|------|------|
| `quality_status` | `ok` / `repaired` / `degraded` / `unresolved` |
| `quality_severity` | 逐指标超额幅度之和（0 = 达标），用于比较候选布局 |
| `quality_issues` | `{code, layer, metric, value, threshold, excess}` 列表 |
| `quality_thresholds` | 本次阈值，便于复核判定 |

⚠️ `stress = 0.0` 不一定是好事：Kruskal 应力只在连通分量内部有定义，12 个孤点的
`stress` 恰好是 0.0（一个距离对都没算）。**必须同时看 `stress_coverage`。**

**降级**：`on_bad_layout=degrade`（默认）下，若图**一条边都没有**且存在可排序的量
（相关性分数或非零度数），返回按相关性排序的**横向条形图**（`chart_type="bar"`，
`stats.degraded_from="network"`，`stats.ranking` 说明排序口径），`stats` 仍保留全部
网络图诊断字段。有边但画得差**不会**降级 —— 换条形图会丢掉拓扑；
`on_bad_layout=report` 可强制保留网络图、只写 `warnings`。

**稳定性（`stable`，默认开）**

同一查询第二次渲染会沿用上一次的坐标，只做低温微调。`limit` 变化也算"同一查询"：
把 12 调到 14，老节点几乎不动（实测漂移 0.02，预算 0.15）。

| 字段 | 含义 |
|------|------|
| `layout_stability` | `fresh` / `incremental` / `rebuilt` / `not_applicable`（条形图） |
| `prior_matched` | 上一次布局里对上的节点数 |
| `drift_cost` / `drift_worst` | 位移中位数 / p90，按画布对角线归一；无对照时为 `null` |
| `drift_budget` | 预算 `0.15` |

关掉（`stable=false`）会得到"最优画质但不稳定"的布局：同样正确，只是画面会整体
重排。快照只存在进程内 —— 多 worker 部署时各 worker 各一份。

```bash
curl -s 'http://localhost:8000/api/viz/search-graph?q=apoptosis&limit=12&pool=30'

# 对照实验：关掉 MMR，看 top-k 原本会画出什么
curl -s 'http://localhost:8000/api/viz/search-graph?q=apoptosis&limit=12&mmr=false'

# 强制保留网络图，即使质量门判定不达标（只看警告，不换图型）
curl -s 'http://localhost:8000/api/viz/search-graph?q=apoptosis&on_bad_layout=report'

# 每次从头布局（不要稳定性，只要最好看的那张）
curl -s 'http://localhost:8000/api/viz/search-graph?q=apoptosis&stable=false'
```

检索无命中返回 `404 NOT_FOUND`（没有可画的图，不是空数组）；参数越界返回 `422`。
"""

LARGE_GRAPH_DESC = """
把大规模图渲染成**社区视图**，并同时返回可展开的簇索引 —— 这是前端语义缩放
（semantic zoom，§4.3）的服务端一半。

**为什么需要它**

5k 节点的力导向是 O(n²) 斥力 + O(E²) 交叉统计，直接渲染会卡死（实测 56s），
而且画出来是一团毛球，慢只是症状。这里先用 Louvain 做社区检测，压成
≤ `max_nodes` 个超节点，再交给 `build_network_spec`（P1 的相关性守恒、质量门、
稳定性全部复用，不分叉）。

**诚实性契约**

`data.spec.stats` 必须回传 `n_total`（真实节点数）、`n_shown`（画了多少）、
`cluster_count`、`aggregation_applied`、`zoom_level`，并在 `warnings` 里明说
"这是聚合视图"。让人以为"5k 个点都画出来了"比画得慢更糟。

**两层结构**

`data.clusters[]` 是展开入口，每个元素：

| 字段 | 含义 |
|---|---|
| `id` | 与 `spec.data.nodes` 里的超节点 id 同源（`cluster_{c}`） |
| `community` | 社区编号（`-1` 为"其他社区"残差组） |
| `member_ids` | 成员节点 id（前端已持有全量图，自行筛子图） |
| `x` / `y` | 超节点在父图坐标系里的像素位置 —— 展开动画的起点 |

`zoom="node"` 或小图直通时 `clusters` 为空：没有聚合就没有第二层。

**分辨率 γ 是自动选的（`resolution="auto"`，默认）**

γ=1 在**环形团簇**这类图上会踩到分辨率极限：相邻两个稠密团被合并，而合并后
的模块度 Q 反而更高（实测 0.8879 vs 0.8758），所以「取 Q 最大」会稳定地选错。
这里改用**最宽稳定平台**：在 0.25 / 0.5 / 1 / 4 / 16 五档上各跑一次，取同一个
划分连续、最广的那一段 —— 同一张图上平台宽度 2.36（正确切分）对 1.05（被合并）。

自动选 γ **不等于**找到了"统计上正确的社区数"。γ 是模型参数，没有无偏估计；
端点回传 `louvain_resolution` / `louvain_plateau_width` / `louvain_candidates`
把证据一起给出，让调用方自己判断这个划分有多可信。代价是多跑 4 次 Louvain
（5k 图约 +2s）；传固定正数可跳过扫描。

**退化划分不参与平台竞争（重要）**

「最宽平台」有个反直觉的坑：无社区结构的图（随机图、纯相似度矩阵）在低 γ 下
会把**全图合并成 1 个社区**，而 γ=0.25 / 0.5 连续两档都是这同一个划分 →
拼出一条最宽的平台 → 被选中。结果是 5 000 个节点被画成 **1 个点、0 条边**。

所以候选池会先排除两类不含"结构信息"的划分：

* **全塌**（1 个社区）：聚合后只剩一个超节点，社区内部边退化成自环被丢弃；
* **全散**（每个节点一个社区）：等于没做聚类。

只有当所有候选都退化时（完全图、无边图）才退回全体 —— 那时确实没有更好的解。
可用性上还有第二层兜底：若最终划分仍只有 1 个社区，端点**不会**返回单点图，
而是回退成节点级视图（`aggregation_applied=false`、`zoom_level="node"`、
`clusters=[]`），并在 `warnings` 首条说明原因。这样即便调用方显式传了一个
会塌缩的 γ（如 `resolution=0.5`），也拿不到"看起来像加载失败"的空图。

```bash
curl -s -X POST http://localhost:8000/api/viz/large-graph \\
  -H 'Content-Type: application/json' \\
  -d '{"nodes":[{"id":"n1","score":0.9}],"edges":[{"source":"n1","target":"n2"}],
       "max_nodes":150,"max_edges":450}'
```

展开某个簇由前端把 `member_ids` 对应的子图交给 `POST /api/viz/render`
（`chart_type=network`）渲染；本端点不做展开，避免服务端保存跨请求状态。
"""

TOOLS_DESC = """
把能力注册表投影成 **OpenAI function-calling** 的 `tools` 数组。

**用法（前端持 Key 直连，Key 不进服务端）**

1. 请求本端点拿到 `data.tools`；
2. 在调用 LLM 时原样传入 `tools=[...]`；
3. LLM 返回 `tool_calls` 后，把 `name` 与 `arguments` 转给
   `POST /api/skills/execute`；
4. 把执行结果以 `role: "tool"` 回填，继续对话。

```bash
curl -s http://localhost:8000/api/skills/openai.json
```

同一份 JSON Schema 也可直接用于 MCP 工具声明，无需另写一套。
"""

PROMPT_DESC = """
导出配套的系统提示词（角色 + 工具清单 + 规则 + few-shot）。

**建议调用方式**

* 作为 `messages` 的第一条 `system` 消息；
* 与 `GET /api/skills/openai.json` 的 tools 一起使用；
* 提示词里已约定「先 describe_dataset、默认 2D、只走工具取数」，
  能显著减少大模型编造参数与数值。

```bash
curl -s http://localhost:8000/api/skills/prompt.md
```
"""

EXECUTE_DESC = """
执行一次大模型 `tool_call`，由服务端校验参数并运行核心算法。

**输入**

* `name`：能力名，取自 `data.tools[*].function.name`；
* `arguments`：LLM 返回的 JSON 参数对象。

**安全边界**

* 只接受注册表内的能力名，**不会**执行任意代码/SQL；
* 参数经 Pydantic 校验，越界或未知字段直接 `422`；
* 用户的大模型 API Key 始终留在浏览器，本端点不需要也不接收 Key。

```bash
curl -s -X POST http://localhost:8000/api/skills/execute \\
  -H 'Content-Type: application/json' \\
  -d '{"name":"render_chart",
       "arguments":{"chart_type":"volcano",
                    "data":{"log2FoldChange":[2.1],"padj":[0.001]}}}'
```

未知能力或参数非法返回 `422 VALIDATION_ERROR`（`detail` 含可用能力/字段提示）。
"""
