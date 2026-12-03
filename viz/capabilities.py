"""viz/capabilities.py — 能力注册表（单一事实来源）+ 多形态投影。

同一个能力定义，投影成四种形态：

====================  ==========================================
投影                  产物
====================  ==========================================
REST / OpenAPI        ``POST /api/viz/render``
OpenAI tools          ``GET /api/skills/openai.json``
MCP tools             同一份 JSON Schema（后续可直接复用）
System Prompt         ``GET /api/skills/prompt.md``
====================  ==========================================

这样新增一个算法只需写一个 ``@capability(...)`` 函数，
REST、LLM 工具、提示词三处**自动同步**，不会各改各的。

边界：本模块只做「能力声明 + 纯函数实现」，**不依赖 FastAPI / ServiceError**。
参数非法一律抛 ``ValueError``，由路由层翻译成 422。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from viz.config import get_config
from viz.heatmap import zscore_rows
from viz.network import LayoutMode, build_network_spec
from viz.spec import ChartType, RenderMode, VizSpec
from viz.volcano import classify, volcano_from_records

__all__ = [
    "CAPABILITIES",
    "Capability",
    "DescribeDatasetParams",
    "RenderChartParams",
    "RenderNetworkParams",
    "SuggestChartParams",
    "capability",
    "describe_dataset",
    "execute_capability",
    "list_charts",
    "render_chart",
    "render_network",
    "suggest_chart",
    "to_openai_tools",
    "to_system_prompt",
]


# ═══════════════════════════════════════════════════════════════════════════
# 1. 参数模型（Pydantic -> JSON Schema，直接喂给大模型）
# ═══════════════════════════════════════════════════════════════════════════
class DescribeDatasetParams(BaseModel):
    """描述数据集：形状、列名、每列统计量。"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "matrix": [[1.0, 2.0], [3.0, 4.0]],
                "columns": ["S1", "S2"],
            }
        },
    )

    matrix: list[list[float | None]] | None = Field(
        default=None,
        description=(
            "二维数值矩阵（行=特征/基因，列=样本）。与 `records` 二选一。"
            "允许 `null` 表示缺失值（表达矩阵的常见情形），该格不计入统计量。"
        ),
        examples=[[[1.0, 2.0], [3.0, 4.0]]],
    )
    columns: list[str] | None = Field(
        default=None,
        description="列名（样本名）。不传时自动生成 `C0..Cn`。",
        examples=[["S1", "S2"]],
    )
    records: list[dict[str, Any]] | None = Field(
        default=None,
        description="记录数组（每行一个对象）。与 `matrix` 二选一。",
        examples=[[{"gene": "TP53", "lfc": 1.2, "padj": 0.01}]],
    )

    @model_validator(mode="after")
    def _require_input(self) -> DescribeDatasetParams:
        if self.matrix is None and self.records is None:
            raise ValueError("matrix 与 records 至少提供一个")
        return self


class SuggestChartParams(BaseModel):
    """按数据特征推荐图型（规则法，给大模型一个确定性的锚点）。"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "n_samples": 24,
                "n_features": 2000,
                "has_fold_change": True,
                "has_pvalue": True,
                "n_groups": 2,
            }
        },
    )

    n_samples: int = Field(default=0, ge=0, description="样本数。", examples=[24])
    n_features: int = Field(default=0, ge=0, description="特征/基因数。", examples=[2000])
    has_fold_change: bool = Field(default=False, description="是否有 log2FC 列。", examples=[True])
    has_pvalue: bool = Field(default=False, description="是否有显著性 p 值列。", examples=[True])
    n_groups: int = Field(default=0, ge=0, description="分组数（0 表示无分组）。", examples=[2])


class RenderChartParams(BaseModel):
    """渲染一张图：图型 + 2D/3D 模式 + 数据 + 编码。"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "chart_type": "volcano",
                "mode": "2d",
                "data": {"log2FoldChange": [2.1, -0.4], "padj": [0.001, 0.4]},
                "encoding": {"padj_cutoff": 0.05, "lfc_cutoff": 1.0},
                "title": "Differential expression",
            }
        },
    )

    chart_type: ChartType = Field(
        description="图表类型，取值见 `GET /api/viz/charts`。",
        examples=["volcano", "embedding"],
    )
    mode: RenderMode = Field(
        default=RenderMode.TWO_D,
        description="渲染维度：`2d` 或 `3d`。不支持 3D 的图型会自动降级并给 warning。",
        examples=["2d", "3d"],
    )
    data: dict[str, Any] = Field(
        description=(
            "渲染数据。volcano 需要 `log2FoldChange` + `padj`（或 `records`）；"
            "heatmap 需要 `matrix`；embedding 需要 `coords`；"
            "network 需要 `nodes`（每项含 id）+ `edges`。"
        ),
        examples=[{"log2FoldChange": [2.1], "padj": [0.001]}],
    )
    encoding: dict[str, Any] = Field(
        default_factory=dict,
        description="可选编码参数：阈值、z-score、坐标轴标签等。",
        examples=[{"padj_cutoff": 0.05, "lfc_cutoff": 1.0}],
    )
    title: str | None = Field(
        default=None,
        description="图表标题。不传时用图型默认标题。",
        examples=["Differential expression"],
    )


class RenderNetworkParams(BaseModel):
    """渲染网络图：节点 + 边，可选坐标种子与布局策略。"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "nodes": [
                    {"id": "10", "label": "ATM", "kind": "gene", "x": 372.0, "y": 707.0},
                    {"id": "9", "label": "TP53", "kind": "gene", "x": 420.0, "y": 640.0},
                ],
                "edges": [{"source": "10", "target": "9", "subtype": "activation"}],
                "layout": "auto",
                "iterations": 60,
            }
        },
    )

    nodes: list[dict[str, Any]] = Field(
        min_length=1,
        description=(
            "节点数组。每项至少含 `id`，可选 `label` / `kind` / `x` / `y`。"
            "同时提供 `x` 与 `y` 时会被当作布局种子。"
        ),
        examples=[[{"id": "10", "label": "ATM", "kind": "gene", "x": 372.0, "y": 707.0}]],
    )
    edges: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "边数组。每项含 `source` / `target`（或 `src_entry` / `dst_entry`），"
            "可选 `relation` / `subtype`。悬空边与自环会被忽略。"
        ),
        examples=[[{"source": "10", "target": "9", "subtype": "activation"}]],
    )
    mode: RenderMode = Field(
        default=RenderMode.TWO_D,
        description="渲染维度。网络图只支持 2D，传 `3d` 会降级并写入 warnings。",
        examples=["2d"],
    )
    layout: LayoutMode = Field(
        default=LayoutMode.AUTO,
        description="布局策略：`auto`（有坐标即用种子）/ `seed`（强制种子）/ `force`（强制力导向）。",
        examples=["auto", "seed", "force"],
    )
    iterations: int = Field(
        default=120,
        ge=10,
        le=500,
        description="力导向/松弛的迭代上限。种子布局下实际迭代数封顶 30。",
        examples=[120],
    )
    label_top_n: int = Field(
        default=25,
        ge=0,
        le=200,
        description="显示文字标签的节点数（按度数取 Top-N，防止标签糊成一片）。",
        examples=[25],
    )
    title: str | None = Field(
        default=None,
        description="图表标题。不传时用 `Pathway network`。",
        examples=["p53 signaling pathway"],
    )


# ═══════════════════════════════════════════════════════════════════════════
# 2. 注册表
# ═══════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Capability:
    """一条能力的完整声明。"""

    name: str
    description: str
    params_model: type[BaseModel]
    handler: Callable[[Any], Any]


#: 能力名 -> 声明。顺序即 OpenAI tools 的输出顺序。
CAPABILITIES: dict[str, Capability] = {}


def capability(
    name: str,
    description: str,
    params_model: type[BaseModel],
) -> Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
    """把一个纯函数注册成能力。"""

    def decorate(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        CAPABILITIES[name] = Capability(name, description, params_model, fn)
        return fn

    return decorate


# ═══════════════════════════════════════════════════════════════════════════
# 3. 能力实现
# ═══════════════════════════════════════════════════════════════════════════
@capability(
    "describe_dataset",
    "描述数据集形状、列名与每列统计量（mean/std/min/max），用于选图前摸底。",
    DescribeDatasetParams,
)
def describe_dataset(params: DescribeDatasetParams) -> dict[str, Any]:
    """返回数据集的形状与列级统计。"""
    if params.matrix is not None:
        return _describe_matrix(params.matrix, params.columns)
    records = params.records or []
    if not records:
        raise ValueError("records 不能为空数组")
    columns = params.columns or sorted({key for row in records for key in row})
    return {
        "kind": "records",
        "n_rows": len(records),
        "n_columns": len(columns),
        "columns": list(columns),
    }


def _describe_matrix(matrix: list[list[float | None]], columns: list[str] | None) -> dict[str, Any]:
    """矩阵的列级统计。

    ⚠️ `null` 必须真的能走进来：声明成 `list[list[float]]` 时 Pydantic 会在入口
    就拒掉 `null`，下面那句 `if row[j] is not None` 就成了永远不执行的死代码 ——
    类型声明和实现对同一件事说了两套话。现在两处一致：缺失值允许，只在统计时
    跳过（列全空时 `n=0`，不伪造 0 均值）。
    """
    if not matrix:
        raise ValueError("matrix 不能为空数组")
    width = len(matrix[0])
    if width == 0:
        raise ValueError("matrix 的每行不能为空")
    if any(len(row) != width for row in matrix):
        raise ValueError("matrix 必须是矩形（每行列数一致）")
    names = columns or [f"C{j}" for j in range(width)]
    if len(names) != width:
        raise ValueError(f"columns 长度 {len(names)} 与矩阵列数 {width} 不一致")

    stats: list[dict[str, Any]] = []
    for j, name in enumerate(names):
        # 海象式只为让 mypy 把 `float | None` 收窄成 `float`：
        # 写成 `[float(row[j]) for row in matrix if row[j] is not None]` 时
        # 类型检查器不会把条件里的收窄传递进表达式。
        values = [float(value) for row in matrix if (value := row[j]) is not None]
        if not values:
            stats.append({"column": name, "n": 0})
            continue
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        stats.append(
            {
                "column": name,
                "n": len(values),
                "mean": round(mean, 6),
                "std": round(math.sqrt(variance), 6),
                "min": min(values),
                "max": max(values),
            }
        )
    return {
        "kind": "matrix",
        "n_rows": len(matrix),
        "n_columns": width,
        "columns": names,
        "column_stats": stats,
    }


@capability(
    "suggest_chart",
    "根据样本数、特征数、是否有 log2FC/p 值、分组数，推荐 Top-3 图型与理由。",
    SuggestChartParams,
)
def suggest_chart(params: SuggestChartParams) -> dict[str, Any]:
    """规则推荐，保证大模型在没有把握时有确定性兜底。"""
    recommendations: list[dict[str, Any]] = []
    if params.has_fold_change and params.has_pvalue:
        recommendations.append(
            {
                "chart_type": "volcano",
                "mode": "2d",
                "reason": "同时具备 log2FC 与 p 值，火山图能直接展示显著性与效应量。",
            }
        )
    if params.n_groups >= 2 and params.n_samples >= 2:
        recommendations.append(
            {
                "chart_type": "embedding",
                "mode": "2d",
                "reason": "有多组样本，PCA/t-SNE/UMAP 可观察组间分离；需要立体感时可切 3D。",
            }
        )
    if 0 < params.n_features <= 200 and 0 < params.n_samples <= 200:
        recommendations.append(
            {
                "chart_type": "heatmap",
                "mode": "2d",
                "reason": "特征与样本规模适中，热图适合展示表达模式与聚类结构。",
            }
        )
    if not recommendations:
        recommendations.append(
            {
                "chart_type": "bar",
                "mode": "2d",
                "reason": "数据特征不足，先用条形图展示 Top 特征，再补充统计量。",
            }
        )
    return {"recommendations": recommendations[:3]}


@capability(
    "render_chart",
    "按图型与 2d/3d 模式渲染，返回与 Plotly 兼容的 VizSpec（traces + 编码 + 统计）。",
    RenderChartParams,
)
def render_chart(params: RenderChartParams) -> VizSpec:
    """把参数分派到具体的图型构造器。"""
    if params.chart_type is ChartType.VOLCANO:
        return _render_volcano(params)
    if params.chart_type is ChartType.HEATMAP:
        return _render_heatmap(params)
    if params.chart_type is ChartType.EMBEDDING:
        return _render_embedding(params)
    if params.chart_type is ChartType.NETWORK:
        return _render_network_from_chart(params)
    raise ValueError(
        f"P0 暂未实现 {params.chart_type.value!r}；"
        "当前支持 volcano / heatmap / embedding / network。"
    )


@capability(
    "render_network",
    "渲染网络图（通路拓扑/关系图）：力导向布局，可用节点 x/y 作布局种子，返回 VizSpec。",
    RenderNetworkParams,
)
def render_network(params: RenderNetworkParams) -> VizSpec:
    """独立的网络图能力：与 `render_chart(chart_type=network)` 共用同一实现。"""
    return build_network_spec(
        params.nodes,
        params.edges,
        mode=params.mode,
        title=params.title,
        layout=params.layout,
        iterations=params.iterations,
        label_top_n=params.label_top_n,
    )


def _render_network_from_chart(params: RenderChartParams) -> VizSpec:
    """`render_chart` 的 network 分支：数据从 `data.nodes` / `data.edges` 取。"""
    data = params.data
    nodes = data.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("network 需要非空的 data.nodes（每项至少含 id）")
    raw_edges = data.get("edges", [])
    if not isinstance(raw_edges, list):
        raise ValueError("data.edges 必须是数组")
    return build_network_spec(
        nodes,
        raw_edges,
        mode=params.mode,
        title=params.title,
        layout=str(params.encoding.get("layout") or LayoutMode.AUTO.value),
        iterations=_int_option(params.encoding, "iterations", 120),
        label_top_n=_int_option(params.encoding, "label_top_n", 25),
    )


def _validate_padj(values: Sequence[float]) -> list[str]:
    """校验 padj 确实是「调整后 p 值」，返回需要随图转达的告警。

    ⚠️ 这里必须**硬失败**，不能沿用 `max(value, 1e-300)` 兜底：负数或 >1 只可能
    是传错列（把 log2FoldChange 或已经 -log10 过的值当 padj）。旧实现会把 -0.1
    夹成 1e-300，于是该点被画在 y=300 的图顶、同时归入 "ns" —— 一个"极显著却
    不显著"的怪点。数据错误被掩盖成图形异常，比直接 422 难查得多。

    padj 恰好为 0（浮点下溢）在真实差异分析结果里确实存在，那种情况保留出图，
    但必须显式告知"这些点被人为抬到了图顶"。
    """
    invalid = [
        index
        for index, value in enumerate(values)
        if not math.isfinite(value) or value < 0.0 or value > 1.0
    ]
    if invalid:
        first = invalid[0]
        raise ValueError(
            f"padj 必须是 (0, 1] 区间内的调整后 p 值：第 {first} 项为 {values[first]!r}"
            f"（共 {len(invalid)} 项越界）。常见成因：把 log2FoldChange 或 "
            "-log10(padj) 当作 padj 传入。"
        )
    zeros = sum(1 for value in values if value == 0.0)
    if zeros:
        return [f"{zeros} 个 padj 为 0（低于浮点下限），已按 1e-300 处理并画在图顶。"]
    return []


def _render_volcano(params: RenderChartParams) -> VizSpec:
    data = params.data
    encoding = params.encoding

    if "records" in data:
        records = data["records"]
        if not isinstance(records, list) or not records:
            raise ValueError("data.records 必须是非空数组")
        lfc, padj, labels = volcano_from_records(
            records,
            lfc_key=str(encoding.get("lfc_key", "log2FoldChange")),
            padj_key=str(encoding.get("padj_key", "padj")),
            label_key=str(encoding.get("label_key", "gene_id")),
        )
    else:
        raw_lfc = data.get("log2FoldChange")
        raw_padj = data.get("padj")
        if not isinstance(raw_lfc, list) or not isinstance(raw_padj, list):
            raise ValueError("volcano 需要 data.log2FoldChange 与 data.padj 两个数组")
        lfc = [float(value) for value in raw_lfc]
        padj = [float(value) for value in raw_padj]
        raw_labels = data.get("labels")
        labels = (
            [str(value) for value in raw_labels]
            if isinstance(raw_labels, list) and len(raw_labels) == len(lfc)
            else [f"G{i}" for i in range(len(lfc))]
        )

    if not lfc:
        raise ValueError("火山图数据为空")
    if len(lfc) != len(padj):
        raise ValueError(f"log2FoldChange 与 padj 长度不一致：{len(lfc)} vs {len(padj)}")
    # NaN/Inf 会让 x 轴出现 `null` 点（jsonable_encoder 会把 nan 转成 null），
    # 图看上去"有数据但落在无处" —— 与其画出不可解释的点，不如让调用方先清洗。
    if any(not math.isfinite(value) for value in lfc):
        raise ValueError("log2FoldChange 含非有限值（NaN / Infinity），请先清洗数据")

    padj_cutoff = _float_option(encoding, "padj_cutoff", 0.05)
    lfc_cutoff = _float_option(encoding, "lfc_cutoff", 1.0)
    if not 0 < padj_cutoff <= 1:
        raise ValueError("padj_cutoff 必须在 (0, 1] 区间")
    if lfc_cutoff <= 0:
        raise ValueError("lfc_cutoff 必须大于 0")

    warnings = _validate_padj(padj)
    ys = [-math.log10(max(value, 1e-300)) for value in padj]
    cats = [
        classify(value, pvalue, padj_cutoff=padj_cutoff, lfc_cutoff=lfc_cutoff)
        for value, pvalue in zip(lfc, padj, strict=True)
    ]

    cfg = get_config()
    colors = {"up": cfg.color_up, "down": cfg.color_down, "ns": cfg.color_ns}
    names = {"up": "Up", "down": "Down", "ns": "Not significant"}
    traces: list[dict[str, Any]] = []
    for category in ("up", "down", "ns"):
        indices = [index for index, cat in enumerate(cats) if cat == category]
        if not indices:
            continue
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": names[category],
                "x": [lfc[index] for index in indices],
                "y": [ys[index] for index in indices],
                "text": [labels[index] for index in indices],
                "marker": {"color": colors[category], "size": 8},
                "hovertemplate": (
                    "%{text}<br>log2FC=%{x:.2f}<br>-log10(padj)=%{y:.2f}<extra></extra>"
                ),
            }
        )

    counts = {category: cats.count(category) for category in ("up", "down", "ns")}
    if params.mode is RenderMode.THREE_D:
        warnings.append("volcano 不支持 3D，已降级为 2D。")
    return VizSpec(
        chart_type=ChartType.VOLCANO,
        mode=RenderMode.TWO_D,
        data={"traces": traces},
        encoding={
            "x": "log2FoldChange",
            "y": "-log10(padj)",
            "title": params.title or "Volcano",
        },
        stats={**counts, "total": len(lfc), "padj_cutoff": padj_cutoff, "lfc_cutoff": lfc_cutoff},
        warnings=warnings,
    )


def _float_option(encoding: Mapping[str, Any], key: str, default: float) -> float:
    """从自由 dict 的 `encoding` 里取数值参数。

    ⚠️ 三个坑一起解决：
    ① 显式 `null` 要视作"未提供"（`float(None)` 抛 TypeError → 500）；
    ② 字符串 `"0.05"` 要能解析（LLM 经常把数字写成字符串）；
    ③ 解析不了必须抛 `ValueError`，这样路由才翻成 422 而不是 500。
    """
    raw = encoding.get(key, default)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"encoding.{key} 必须是数值：{raw!r}") from exc


def _int_option(encoding: Mapping[str, Any], key: str, default: int) -> int:
    """同 :func:`_float_option`，但要求整数（`iterations` / `label_top_n`）。"""
    raw = encoding.get(key, default)
    if raw is None:
        return default
    if isinstance(raw, bool):  # True/False 是 int 的子类，但显然不是"次数"
        raise ValueError(f"encoding.{key} 必须是整数：{raw!r}")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"encoding.{key} 必须是整数：{raw!r}") from exc


def _bool_option(encoding: Mapping[str, Any], key: str, default: bool) -> bool:
    """取布尔开关；显式 `null` 用默认值。

    ⚠️ 不能直接 `bool(...)`：`bool(None) is False`，于是 `zscore: null` 会**静默关掉**
    z-score（图还是能出，只是数值含义变了）。null 的语义是"没提供"，不是"关"。
    """
    raw = encoding.get(key, default)
    return default if raw is None else bool(raw)


def _numeric_matrix(matrix: Sequence[Any], *, name: str) -> list[list[float | None]]:
    """把任意二维数组规整成 ``float | None`` 矩阵（None = 缺失值）。

    ⚠️ 不能直接 `float(cell)`：`data` 是自由 dict，`null` 会以 `None` 到达，
    于是 `float(None)` 抛 **TypeError** —— 而路由只把 `ValueError` 翻成 422，
    TypeError 会一路落到 `except Exception` 变成 **500**（实测 `zscore=false` +
    含 null 的热图就是这个行为）。缺失值本身是合法的（热图应画成空白色块），
    非数值才是入参错误，这里把两者分开。
    """
    rows: list[list[float | None]] = []
    for row_index, row in enumerate(matrix):
        if not isinstance(row, (list, tuple)):
            raise ValueError(f"{name} 第 {row_index} 行不是数组")
        cells: list[float | None] = []
        for col_index, cell in enumerate(row):
            if cell is None:
                cells.append(None)
                continue
            try:
                cells.append(float(cell))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{name} 第 {row_index} 行第 {col_index} 列不是数值：{cell!r}"
                ) from exc
        rows.append(cells)
    return rows


def _render_heatmap(params: RenderChartParams) -> VizSpec:
    data = params.data
    matrix = data.get("matrix")
    if not isinstance(matrix, list) or not matrix:
        raise ValueError("heatmap 需要非空的 data.matrix（二维数组）")
    width = len(matrix[0])
    if width == 0 or any(len(row) != width for row in matrix):
        raise ValueError("data.matrix 必须是矩形（每行列数一致）")

    numeric = _numeric_matrix(matrix, name="data.matrix")
    zscore = _bool_option(params.encoding, "zscore", True)
    if zscore:
        # zscore_rows 里 None 会变成 nan（nanmean/nanstd 自动忽略），
        # 再统一转回 None：Plotly 把 null 渲染成空白格，比补 0 诚实。
        values: list[list[float | None]] = [
            [None if not math.isfinite(value) else float(value) for value in row]
            for row in zscore_rows(numeric).tolist()
        ]
    else:
        values = numeric
    row_labels = data.get("row_labels")
    col_labels = data.get("col_labels")
    if not isinstance(row_labels, list) or len(row_labels) != len(values):
        row_labels = [f"R{index}" for index in range(len(values))]
    if not isinstance(col_labels, list) or len(col_labels) != width:
        col_labels = [f"C{index}" for index in range(width)]

    if params.mode is RenderMode.THREE_D:
        trace: dict[str, Any] = {
            "type": "surface",
            "z": values,
            "x": col_labels,
            "y": row_labels,
            "colorscale": "RdBu",
            "reversescale": True,
        }
    else:
        trace = {
            "type": "heatmap",
            "z": values,
            "x": col_labels,
            "y": row_labels,
            "colorscale": "RdBu",
            "zmid": 0,
        }

    return VizSpec(
        chart_type=ChartType.HEATMAP,
        mode=params.mode,
        data={"traces": [trace]},
        encoding={"x": "samples", "y": "features", "title": params.title or "Heatmap"},
        stats={"n_rows": len(values), "n_columns": width, "zscore": zscore},
    )


def _render_embedding(params: RenderChartParams) -> VizSpec:
    data = params.data
    coords = data.get("coords")
    if not isinstance(coords, list) or not coords:
        raise ValueError("embedding 需要非空的 data.coords（每行一个样本的坐标）")
    if not isinstance(coords[0], (list, tuple)) or not coords[0]:
        raise ValueError("coords 每行必须是非空数组")
    dims = len(coords[0])
    if dims < 2:
        raise ValueError("coords 每行至少需要 2 列")
    if any(not isinstance(point, (list, tuple)) or len(point) != dims for point in coords):
        raise ValueError("coords 每行维数必须一致")
    if params.mode is RenderMode.THREE_D and dims < 3:
        raise ValueError("3D 嵌入需要每行至少 3 列坐标")
    # ⚠️ 必须转成 float：不做这一步时 `coords=[["a","b"]]` 会被原样塞进
    # trace.x/y（实测返回 200，Plotly 画出的是分类轴上的乱点），而不是 422。
    try:
        points = [[float(value) for value in point] for point in coords]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"coords 含非数值项：{exc}") from exc

    groups = data.get("groups")
    labels = data.get("labels")
    if not isinstance(groups, list) or len(groups) != len(coords):
        groups = None
    if not isinstance(labels, list) or len(labels) != len(coords):
        labels = [f"P{index}" for index in range(len(coords))]

    cfg = get_config()
    traces: list[dict[str, Any]] = []
    if groups is None:
        unique_groups: list[str] = []
        palette = [cfg.color_up]
    else:
        unique_groups = list(dict.fromkeys(str(group) for group in groups))
        palette = list(cfg.palette_colors(len(unique_groups)))

    buckets = unique_groups or [""]
    for bucket_index, bucket in enumerate(buckets):
        indices = (
            list(range(len(points)))
            if groups is None
            else [index for index, group in enumerate(groups) if str(group) == bucket]
        )
        if not indices:
            continue
        if params.mode is RenderMode.THREE_D:
            trace: dict[str, Any] = {
                "type": "scatter3d",
                "mode": "markers",
                "name": bucket or "samples",
                "x": [points[index][0] for index in indices],
                "y": [points[index][1] for index in indices],
                "z": [points[index][2] for index in indices],
                "text": [labels[index] for index in indices],
                "marker": {"size": 4, "color": palette[bucket_index]},
            }
        else:
            trace = {
                "type": "scatter",
                "mode": "markers",
                "name": bucket or "samples",
                "x": [points[index][0] for index in indices],
                "y": [points[index][1] for index in indices],
                "text": [labels[index] for index in indices],
                "marker": {"size": 8, "color": palette[bucket_index]},
            }
        traces.append(trace)

    return VizSpec(
        chart_type=ChartType.EMBEDDING,
        mode=params.mode,
        data={"traces": traces},
        encoding={
            "x": "dim1",
            "y": "dim2",
            "z": "dim3" if params.mode is RenderMode.THREE_D else None,
            "title": params.title or "Embedding",
        },
        stats={
            "n_points": len(points),
            "dims": dims,
            "n_groups": len(unique_groups) if unique_groups else 1,
        },
    )


# ═══════════════════════════════════════════════════════════════════════════
# 4. 投影：REST / OpenAI tools / System Prompt
# ═══════════════════════════════════════════════════════════════════════════
_CHART_INFO: dict[ChartType, tuple[list[RenderMode], bool, str]] = {
    ChartType.VOLCANO: (
        [RenderMode.TWO_D],
        True,
        "火山图：log2FC 对 -log10(padj)，按显著性着色。",
    ),
    ChartType.MA: ([RenderMode.TWO_D], False, "MA 图（P0 未接入）。"),
    ChartType.HEATMAP: (
        [RenderMode.TWO_D, RenderMode.THREE_D],
        True,
        "表达矩阵热图；3D 模式为曲面。",
    ),
    ChartType.EMBEDDING: (
        [RenderMode.TWO_D, RenderMode.THREE_D],
        True,
        "PCA/t-SNE/UMAP 散点；3D 可旋转观察。",
    ),
    ChartType.BOX: ([RenderMode.TWO_D], False, "分组表达箱线图（P0 未接入）。"),
    ChartType.BAR: ([RenderMode.TWO_D], False, "Top 基因条形图（P0 未接入）。"),
    ChartType.VENN: ([RenderMode.TWO_D], False, "集合重叠 Venn 图（P0 未接入）。"),
    ChartType.CORRELATION: ([RenderMode.TWO_D], False, "样本相关性热图（P0 未接入）。"),
    ChartType.NETWORK: (
        [RenderMode.TWO_D],
        True,
        "通路拓扑网络图：力导向布局，可选用 KGML 原生坐标作种子。",
    ),
}


def list_charts() -> list[dict[str, Any]]:
    """列出全部图型、可用模式与是否已实现。"""
    return [
        {
            "chart_type": chart_type.value,
            "modes": [mode.value for mode in modes],
            "implemented": implemented,
            "description": description,
        }
        for chart_type, (modes, implemented, description) in _CHART_INFO.items()
    ]


def to_openai_tools() -> list[dict[str, Any]]:
    """投影成 OpenAI function-calling 的 ``tools`` 数组。"""
    return [
        {
            "type": "function",
            "function": {
                "name": cap.name,
                "description": cap.description,
                "parameters": cap.params_model.model_json_schema(),
            },
        }
        for cap in CAPABILITIES.values()
    ]


def to_system_prompt() -> str:
    """投影成系统提示词（角色 + 工具清单 + 规则 + few-shot）。"""
    tool_lines = "\n".join(f"- `{cap.name}`：{cap.description}" for cap in CAPABILITIES.values())
    return (
        "你是 PathwayPilot 的可视化助手，负责把组学数据变成可解释的图表。\n\n"
        "## 可用工具\n"
        f"{tool_lines}\n\n"
        "## 规则\n"
        "1. 先调用 `describe_dataset` 了解数据形状，再决定图型。\n"
        "2. 默认 2D；仅 `embedding`（PCA/t-SNE/UMAP）使用 3D。\n"
        "3. 通路拓扑用 `render_network`（或 `render_chart(chart_type=network)`）；"
        "能拿到节点 x/y 时保留它们作布局种子，不要丢弃。\n"
        "4. 只通过工具获取结果，不要编造数值；工具报错时按 `detail` 修正参数后重试一次。\n"
        "5. 最终回答包含：图表类型、关键统计、1–3 条生物学解读；"
        "若 `warnings` 非空，必须在回答里转述。\n\n"
        "## 示例\n"
        "用户：帮我看看这批差异基因。\n"
        "助手：先调用 `describe_dataset`，再用 `render_chart` 传入 "
        '`{"chart_type":"volcano","mode":"2d","data":{"log2FoldChange":[...],"padj":[...]}}`。\n'
    )


# ═══════════════════════════════════════════════════════════════════════════
# 5. 执行入口（供路由层复用）
# ═══════════════════════════════════════════════════════════════════════════
def execute_capability(name: str, arguments: Mapping[str, Any] | BaseModel) -> Any:
    """按能力名执行一次调用。

    * 未知能力：抛 ``KeyError``（路由层映射为 422）。
    * 参数非法：Pydantic 的 ``ValidationError`` 或处理器抛 ``ValueError``。
    """
    cap = CAPABILITIES.get(name)
    if cap is None:
        raise KeyError(name)
    params = (
        arguments
        if isinstance(arguments, BaseModel)
        else cap.params_model.model_validate(dict(arguments))
    )
    return cap.handler(params)
