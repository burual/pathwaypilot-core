"""app/routes/viz.py — 可视化渲染路由（/api/viz）。

路由只做三件事：解析/校验入参、调能力注册表、套统一响应信封。
真正的算法仍在 ``viz/``，本文件不含任何绘图逻辑。
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Path, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_search_service
from app.deps import large_graph_cache as get_large_graph_cache
from app.deps import layout_cache as get_layout_cache
from app.routes.viz_docs import (
    CHARTS_DESC,
    LARGE_GRAPH_DESC,
    NETWORK_DESC,
    OK_CHARTS,
    OK_LARGE_GRAPH,
    OK_NETWORK,
    OK_RENDER,
    OK_SEARCH_GRAPH,
    RENDER_DESC,
    SEARCH_GRAPH_DESC,
    VIZ_TAG,
)
from base_service import NotFoundError, ServiceError, ValidationError
from db_models import Pathway
from repositories.topology_repository import PathwayTopologyRepository
from search_service import SearchService
from utils.response import success
from viz.capabilities import RenderChartParams, execute_capability, list_charts
from viz.large_graph import (
    DEFAULT_MAX_EDGES,
    DEFAULT_MAX_NODES,
    build_large_graph_layers,
)
from viz.large_graph_cache import LargeGraphCache
from viz.mmr import MMRSelection, relevance_order, select_diverse, topk_summary
from viz.network import LayoutMode, LayoutTrace, build_network_spec
from viz.retrieval_graph import (
    DEFAULT_MIN_SIMILARITY,
    RetrievalHit,
    build_retrieval_graph,
)
from viz.spec import RenderMode, VizSpec

__all__ = ["router"]

router = APIRouter(prefix="/api/viz")

SearchDep = Annotated[SearchService, Depends(get_search_service)]

#: 单次请求的规模硬上限。5k 节点 / 30k 边（P3 基准图的量级）已是浏览器一次
#: 序列化全量图的现实极限；再大的图就不该每次 POST 全量，而应先在服务端建图
#: 并返回 graph_id —— 那是另一套状态管理，不在本端点范围内。
_MAX_LARGE_NODES = 20_000
_MAX_LARGE_EDGES = 200_000


class LargeGraphParams(BaseModel):
    """语义缩放第一层：把大图聚合成社区视图（§4.3）。"""

    model_config = ConfigDict(extra="forbid")

    nodes: list[dict[str, Any]] = Field(
        min_length=1,
        max_length=_MAX_LARGE_NODES,
        description="节点数组，每项至少含 `id`，可选 `label` / `score` / `genes`。",
        examples=[[{"id": "n00001", "label": "Apoptosis", "score": 0.92}]],
    )
    edges: list[dict[str, Any]] = Field(
        default_factory=list,
        max_length=_MAX_LARGE_EDGES,
        description=(
            "边数组，每项含 `source` / `target`，可选 `weight`（默认 1）。"
            "`weight` 可省略或为 `null`（按 1 处理），但**必须是有限非负数**："
            "`inf` / `nan` / 负数 / 非数值字符串一律 `422` —— 它们会让模块度变成 "
            "nan，最终在响应里序列化成 null。"
        ),
        examples=[[{"source": "n00001", "target": "n00002", "weight": 3.0}]],
    )
    max_nodes: int = Field(
        default=DEFAULT_MAX_NODES,
        ge=1,
        le=1000,
        description="超节点数上限（社区数超过它时，小社区并入「其他社区」）。",
        examples=[150],
    )
    max_edges: int = Field(
        default=DEFAULT_MAX_EDGES,
        ge=0,
        le=20_000,
        description="LOD 保留的边数上限，按权重降序截断。",
        examples=[450],
    )
    zoom: Literal["community", "node"] = Field(
        default="community",
        description=(
            "`community` 聚合为超节点并返回 clusters；`node` 不聚合，"
            "仅对密集边做 LOD（此时 clusters 为空）。"
        ),
        examples=["community"],
    )
    resolution: float | Literal["auto"] = Field(
        default="auto",
        description=(
            "Louvain 分辨率 γ。`auto`（默认）在候选阶梯 0.25 / 0.5 / 1 / 4 / 16 上"
            "选「同一划分连续出现最久」的那个 γ —— 稳定平台比单点最优更不容易踩到"
            "分辨率极限。给正数则直接使用该 γ 并跳过扫描（延迟更低）。"
        ),
        examples=["auto", 1.0],
    )
    bundle: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "边捆绑强度，只在 `zoom=node` 时生效（社区视图里的超边本身已是"
            "「一束原始边」，再捆绑没有信息增益）。"
        ),
        examples=[0.45],
    )
    title: str | None = Field(default=None, description="图表标题。", examples=["通路全景"])
    iterations: int = Field(
        default=120,
        ge=10,
        le=500,
        description="超图力导向的迭代上限。",
        examples=[120],
    )


@router.get(
    "/charts",
    tags=[VIZ_TAG],
    summary="列出支持的图型与渲染模式",
    response_description="查询成功，data.charts 为图型清单",
    description=CHARTS_DESC,
    responses={**OK_CHARTS},
)
def list_charts_endpoint() -> Any:
    """返回图型清单。"""
    return success({"charts": list_charts()}, "ok")


@router.post(
    "/render",
    tags=[VIZ_TAG],
    summary="按 2D/3D 模式渲染图表规格",
    response_description="渲染成功，data 为 VizSpec（traces + encoding + stats + warnings）",
    description=RENDER_DESC,
    responses={**OK_RENDER},
)
def render_chart_endpoint(payload: RenderChartParams) -> Any:
    """渲染入口。参数已由 FastAPI 按 RenderChartParams 校验过一遍。"""
    try:
        spec = execute_capability("render_chart", payload)
    except ServiceError:
        raise
    except ValueError as exc:
        raise ValidationError(
            str(exc), detail={"hint": "检查 data/encoding 的类型与取值范围"}
        ) from exc
    except Exception as exc:  # pragma: no cover - 兜底为 500 信封
        raise ServiceError(f"render_chart failed: {exc}") from exc
    return success(spec, "rendered")


@router.get(
    "/network/{pathway_id}",
    tags=[VIZ_TAG],
    summary="读取通路拓扑并渲染网络图",
    response_description="渲染成功，data 为 VizSpec（nodes/edges/traces + 布局质量指标）",
    description=NETWORK_DESC,
    responses={**OK_NETWORK},
)
def network_endpoint(
    pathway_id: Annotated[
        str,
        Path(description="通路 id（KEGG 风格）。", examples=["hsa04115"]),
    ],
    db: Annotated[Session, Depends(get_db)],
    mode: Annotated[
        RenderMode,
        Query(description="渲染维度；网络图仅支持 2d，传 3d 会降级并写 warning。"),
    ] = RenderMode.TWO_D,
    layout: Annotated[
        LayoutMode,
        Query(description="布局策略：auto（有坐标即用种子）/ seed / force。"),
    ] = LayoutMode.AUTO,
    iterations: Annotated[
        int,
        Query(ge=10, le=500, description="布局迭代上限；种子布局实际迭代数封顶 30。"),
    ] = 120,
    label_top_n: Annotated[
        int,
        Query(ge=0, le=200, description="显示文字标签的节点数（按度数取 Top-N）。"),
    ] = 25,
    on_bad_layout: Annotated[
        Literal["degrade", "report"],
        Query(
            description=(
                "布局质量不达标时的处理：degrade（默认，没有任何边时改出排序条形图）"
                " / report（保留网络图，只把问题写进 warnings）。"
            )
        ),
    ] = "degrade",
) -> Any:
    """数据库 → 拓扑仓储 → 布局 → VizSpec。算法全部在 `viz/network.py`。"""
    try:
        pathway = db.get(Pathway, pathway_id)
        if pathway is None:
            raise NotFoundError(f"通路 {pathway_id!r} 不存在", detail={"pathway_id": pathway_id})

        repository = PathwayTopologyRepository(db)
        subgraph = repository.get_subgraph(pathway_id)
        if not subgraph.nodes:
            # 没有 KGML 时退化为「通路–基因」二部图（带同心圆坐标，可直接当种子）。
            subgraph = repository.build_bipartite(pathway_id)

        spec = build_network_spec(
            subgraph.nodes,
            subgraph.edges,
            mode=mode,
            title=pathway.name,
            layout=layout,
            iterations=iterations,
            label_top_n=label_top_n,
            source=subgraph.source,
            on_bad_layout=on_bad_layout,
        )
    except ServiceError:
        raise
    except ValueError as exc:
        raise ValidationError(str(exc), detail={"pathway_id": pathway_id}) from exc
    except Exception as exc:  # pragma: no cover - 兜底为 500 信封
        raise ServiceError(f"network render failed: {exc}") from exc

    return success(spec, "rendered")


@router.get(
    "/search-graph",
    tags=[VIZ_TAG],
    summary="把检索结果渲染成通路相似度网络图（MMR 选子图 + 相关性守恒）",
    response_description="渲染成功，data 为 VizSpec；stats 含 salience_* 与 mmr_* 两组指标",
    description=SEARCH_GRAPH_DESC,
    responses={**OK_SEARCH_GRAPH},
)
def search_graph_endpoint(
    svc: SearchDep,
    db: Annotated[Session, Depends(get_db)],
    q: Annotated[
        str,
        Query(
            min_length=2,
            max_length=200,
            description="检索词；结果集（召回池）经过 MMR 后就是图的节点集。",
            examples=["apoptosis", "p53", "dna repair"],
        ),
    ],
    limit: Annotated[
        int,
        Query(ge=2, le=40, description="画多少个节点（视觉容量 K_vis）。"),
    ] = 12,
    pool: Annotated[
        int,
        Query(
            ge=2,
            le=50,
            description=(
                "召回池大小：先从检索里取 `pool` 条候选，再由 MMR 从中挑 `limit` 个。"
                "必须显著大于 `limit`，否则 MMR 没有选择余地（会退化为 top-k 并在 "
                "warnings 里说明）。"
            ),
        ),
    ] = 30,
    mmr: Annotated[
        bool,
        Query(description="是否做 MMR 子图选择。`false` 退回纯相关性 top-k，便于对照。"),
    ] = True,
    lambda_: Annotated[
        float,
        Query(
            alias="lambda",
            ge=0.0,
            le=1.0,
            description="相关性权重 λ：1 等于 top-k，0 等于纯多样性，默认 0.6。",
        ),
    ] = 0.6,
    redundancy_floor: Annotated[
        float,
        Query(
            ge=0.0,
            lt=1.0,
            description=(
                "重复下限：Jaccard 低于它不计入冗余惩罚。必须高于 `min_similarity`"
                "（连边阈值），否则去重会把边一起消掉。默认 0.2。"
            ),
        ),
    ] = 0.2,
    min_similarity: Annotated[
        float,
        Query(
            ge=0.0,
            le=1.0,
            description="连边阈值：两条通路基因集合的 Jaccard 相似度下限（默认 0.08）。",
        ),
    ] = DEFAULT_MIN_SIMILARITY,
    label_top_n: Annotated[
        int,
        Query(ge=0, le=200, description="显示文字标签的节点数（按相关性取 Top-N）。"),
    ] = 20,
    iterations: Annotated[
        int,
        Query(ge=10, le=500, description="力导向迭代上限。"),
    ] = 120,
    bundle: Annotated[
        float,
        Query(
            ge=0.0,
            le=1.0,
            description=(
                "边捆绑强度：0 = 关闭（默认，连线是直线）；0.3–0.6 把同一对分组之间的"
                "连线拉成互相靠拢的曲线。只改画法，不改 `edges` 里的端点。"
            ),
        ),
    ] = 0.0,
    on_bad_layout: Annotated[
        Literal["degrade", "report"],
        Query(
            description=(
                "布局质量不达标时的处理：degrade（默认，检索结果之间没有连边时改出"
                "按相关性排序的条形图） / report（保留网络图，只写 warnings）。"
            )
        ),
    ] = "degrade",
    stable: Annotated[
        bool,
        Query(
            description=(
                "是否复用上一次布局（默认 true）。关掉则每次从头布局：同一批节点会得到"
                "另一张同样正确的图，但画面整体重排，用户会以为数据变了。"
            )
        ),
    ] = True,
) -> Any:
    """检索 → MMR 选子图 → 通路相似度图 → 相关性守恒映射。

    ⚠️ 布局用 ``auto``：这里的节点是**通路**，没有 KGML 坐标可用，所以实际走
    力导向；``auto`` 的意义在于"有上一次布局就走增量"（P1.4），否则从头布局。
    用坐标种子反而会把语义邻近打散。
    """
    try:
        # 召回与展示必须分开：MMR 的输入是池、输出是子集。若两者相等，
        # "选择"就退化成"全选"，P1.2 形同不存在。
        pool_size = max(pool, limit)
        hits = svc.search(q, limit=pool_size)
        if not hits:
            raise NotFoundError(
                f"检索词 {q!r} 没有命中任何通路，无法成图",
                detail={"query": q, "hint": "先用 /api/search 确认有候选再画图"},
            )

        repository = PathwayTopologyRepository(db)
        pathway_ids = [str(hit["id"]) for hit in hits]
        gene_sets = repository.gene_sets(pathway_ids)
        candidates = [
            RetrievalHit(
                pathway_id=pathway_id,
                name=str(hit.get("name") or pathway_id),
                score=float(hit.get("score") or 0.0),
                genes=gene_sets.get(pathway_id, frozenset()),
            )
            for pathway_id, hit in zip(pathway_ids, hits, strict=True)
        ]

        selection = (
            select_diverse(
                candidates,
                k=limit,
                lambda_=lambda_,
                redundancy_floor=redundancy_floor,
            )
            if mmr
            else None
        )
        # ⚠️ 关闭 MMR 时也**不能**直接用 `candidates[:limit]`：那是 BM25 的返回
        # 顺序，分数并列时由 SQLite 执行计划决定，同一份数据可能两次不同。用显式
        # 排序（分数降序 + id）才能保证 `lambda=1` 与 `mmr=false` 选出同一批节点。
        chosen = (
            list(selection.hits)
            if selection is not None
            else [candidates[index] for index in relevance_order(candidates)[:limit]]
        )

        nodes, edges = build_retrieval_graph(chosen, min_similarity=min_similarity)
        # 稳定性（P1.4）：键里**不放 limit/pool**。放了就只有完全相同的请求能命中，
        # 而"把 limit 从 12 调到 13，画面别整体重排"正是这里要的效果；节点集变化
        # 过大时由 `LayoutSnapshot.coverage` 兜底改为重建，不会硬套一个坏种子。
        cache_key = f"{q.strip().lower()}|{min_similarity:.3f}"
        prior = get_layout_cache().get(cache_key) if stable else None
        trace = LayoutTrace()
        spec = build_network_spec(
            nodes,
            edges,
            title=f"检索「{q}」的相关通路",
            layout=LayoutMode.AUTO,
            iterations=iterations,
            label_top_n=label_top_n,
            source="retrieval",
            on_bad_layout=on_bad_layout,
            prior=prior,
            trace=trace,
            bundle=bundle,
        )
        # 只有真的画出了网络图才留快照：降级成条形图时 `trace.snapshot` 是 None，
        # 拿条形图的"位置"当下一次的网络图种子会把两个坐标系混起来。
        if stable and trace.snapshot is not None:
            get_layout_cache().put(cache_key, trace.snapshot)

        if selection is None:
            # 字段集必须与 MMR 模式一致，否则调用方读 `stats["mmr_lambda"]`
            # 会在 mmr=false 时直接 KeyError（实测踩过一次）。
            spec.stats.update(
                topk_summary(
                    candidates,
                    k=limit,
                    lambda_=lambda_,
                    redundancy_floor=redundancy_floor,
                )
            )
        else:
            spec.stats.update(selection.summary())

        # 这一条只有路由知道（它同时掌握检索结果与注释覆盖情况），
        # 要放在"为什么全是孤点"的解释之前。
        if not any(item.genes for item in candidates):
            spec.warnings.insert(
                0,
                "命中的通路都没有基因注释（KGML 未导入，或节点只含化合物），"
                "相似度全为 0，因此图里不会有连边。",
            )

        spec.warnings.extend(_selection_warnings(selection, spec, limit, min_similarity))
    except ServiceError:
        raise
    except ValueError as exc:
        raise ValidationError(str(exc), detail={"query": q}) from exc
    except Exception as exc:  # pragma: no cover - 兜底为 500 信封
        raise ServiceError(f"search graph render failed: {exc}") from exc

    return success(
        spec,
        "rendered",
        query=q,
        limit=limit,
        pool=pool_size,
        hits=len(hits),
        selected=len(chosen),
    )


@router.post(
    "/large-graph",
    tags=[VIZ_TAG],
    summary="大规模图聚合成社区视图（语义缩放第一层 + 簇索引）",
    response_description="渲染成功，data.spec 为社区视图 VizSpec，data.clusters 为可展开簇",
    description=LARGE_GRAPH_DESC,
    responses={**OK_LARGE_GRAPH},
)
def large_graph_endpoint(
    payload: LargeGraphParams,
    cache: Annotated[LargeGraphCache, Depends(get_large_graph_cache)],
) -> Any:
    """聚合 + 布局 + 簇索引一次返回；展开某个簇由前端调 `/api/viz/render`。

    不做"展开后服务端记住父图"的**会话状态** —— 那需要把 5k 节点挂在某个 session
    上、处理过期与多 worker 一致性。语义缩放真正需要的只是"父图坐标"，已经随
    clusters 返回了，展开请求自带子图节点。

    这里用的是另一种缓存：**同一份输入的重复计算复用**（划分 / 整份结果，见
    `viz.large_graph_cache`）。它不改变"每次请求都自带完整图"的契约，只是让
    "退回社区层"这类必然重复的请求不必重跑 5 次 Louvain。
    """
    try:
        default_title = "大规模图社区视图" if payload.zoom == "community" else "大规模图节点视图"
        spec, clusters = build_large_graph_layers(
            payload.nodes,
            payload.edges,
            max_nodes=payload.max_nodes,
            max_edges=payload.max_edges,
            zoom=payload.zoom,
            resolution=payload.resolution,
            cache=cache,
            title=payload.title or default_title,
            iterations=payload.iterations,
            bundle=payload.bundle,
        )
    except ServiceError:
        raise
    except ValueError as exc:
        raise ValidationError(
            str(exc), detail={"hint": "检查 nodes/edges 的字段与 max_nodes/max_edges 取值范围"}
        ) from exc
    except Exception as exc:  # pragma: no cover - 兜底为 500 信封
        raise ServiceError(f"large graph render failed: {exc}") from exc

    return success(
        {"spec": spec, "clusters": clusters},
        "aggregated",
        n_total=spec.stats.get("n_total"),
        n_shown=spec.stats.get("n_shown"),
        cluster_count=spec.stats.get("cluster_count"),
        expandable=len(clusters),
    )


def _selection_warnings(
    selection: MMRSelection | None, spec: VizSpec, limit: int, min_similarity: float
) -> list[str]:
    """把 MMR 的三种"无声失败"翻译成人话。

    这三种情况的共同点是：**接口看起来一切正常，但 P1.2 并没有发生**。不说明
    就等于让调用方以为自己拿到了"去重后的结果"。
    """
    if selection is None:
        return []
    warnings: list[str] = []
    if not selection.effective:
        if selection.pool_size <= limit:
            warnings.append(
                f"候选池只有 {selection.pool_size} 条，不超过要画的 {limit} 个节点，"
                "MMR 没有可选余地，结果等同按相关性取 top-k。"
            )
        else:
            warnings.append(
                f"MMR 选出的集合与按相关性排序的 top-{limit} 完全相同：池内分数"
                "区分度足够且没有近重复条目，无需去重。"
            )
    elif selection.distinct_scores * 2 < selection.pool_size:
        # 一半以上候选同分：此时 MMR 实际由基因重叠度驱动，而不是分数。
        warnings.append(
            f"{selection.pool_size} 条候选只有 {selection.distinct_scores} 个不同分数"
            "（BM25 把并列文档归一成了同一分），子图选择主要由基因重叠度驱动，"
            "而不是相关性差异。"
        )
    if (
        selection.effective
        and spec.stats.get("edge_count") == 0
        and spec.stats.get("node_count", 0) >= 3
        # ⚠️ 只有连边阈值还在默认档时才归因给 MMR。用户显式把它调到 0.5 时，
        # 边消失的原因是那个阈值本身 —— 把责任推给 MMR 会让人去调
        # redundancy_floor，越调越远。
        and min_similarity <= DEFAULT_MIN_SIMILARITY * 1.25
    ):
        # 实测代价：去重把子集内相似度压到连边阈值以下 → 一屏孤点。
        # 这不是 bug，是「信息多样性 vs 结构可读性」的取舍，必须让调用方知情。
        warnings.append(
            "MMR 已把子集内的基因重叠度压到连边阈值以下，图里没有边。"
            "要看通路间的拓扑关系，请调高 redundancy_floor 或设 mmr=false。"
        )
    return warnings
