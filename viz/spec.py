"""viz/spec.py — 2D/3D 可视化的统一规格层（VizSpec）。

设计要点：**算法只产出「数据 + 编码」，不关心渲染库**。

    viz/*.py（算法）──▶ VizSpec ──▶ 前端 Plotly.js（2D）/ WebGL（3D）

`mode` 是 2D/3D 的唯一开关：

* ``2d``：scatter / heatmap / bar / box …
* ``3d``：scatter3d / surface（仅对确实有 3D 信息增量的图开放）

把「图怎么画」收敛成一个 Pydantic 模型，带来三个好处：

1. 原生模式与 LLM 模式返回**同一种结构**，前端只需一套渲染器；
2. 大模型工具调用的返回值可直接校验（避免自由文本/代码注入）；
3. 后续换 ECharts / deck.gl 时，只改渲染器，算法零改动。
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["ChartType", "RenderMode", "VizSpec"]


class RenderMode(str, Enum):
    """渲染维度。"""

    TWO_D = "2d"
    THREE_D = "3d"


class ChartType(str, Enum):
    """支持的图表类型，与 ``viz/`` 的绘图模块一一对应。"""

    VOLCANO = "volcano"
    MA = "ma"
    HEATMAP = "heatmap"
    EMBEDDING = "embedding"
    BOX = "box"
    BAR = "bar"
    VENN = "venn"
    CORRELATION = "correlation"
    NETWORK = "network"


class VizSpec(BaseModel):
    """一次可视化的完整规格（与具体渲染库解耦）。"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "chart_type": "volcano",
                "mode": "2d",
                "data": {
                    "traces": [
                        {
                            "type": "scatter",
                            "mode": "markers",
                            "name": "Up",
                            "x": [2.1],
                            "y": [3.4],
                            "text": ["TP53"],
                        }
                    ]
                },
                "encoding": {"x": "log2FoldChange", "y": "-log10(padj)"},
                "stats": {"up": 1, "down": 0, "ns": 0, "total": 1},
                "warnings": [],
            }
        },
    )

    chart_type: ChartType = Field(
        description="图表类型。前端据此选择 trace 构造器。",
        examples=["volcano", "embedding"],
    )
    mode: RenderMode = Field(
        default=RenderMode.TWO_D,
        description="渲染维度：`2d` 用 scatter/heatmap，`3d` 用 scatter3d/surface。",
        examples=["2d", "3d"],
    )
    data: dict[str, Any] = Field(
        description="渲染数据。`traces` 为与 Plotly 兼容的 trace 列表。",
        examples=[{"traces": [{"type": "scatter", "mode": "markers", "x": [1.0], "y": [2.0]}]}],
    )
    encoding: dict[str, Any] = Field(
        default_factory=dict,
        description="数据到视觉通道的映射（x/y/z/color/size/label）及标题等元信息。",
        examples=[{"x": "log2FoldChange", "y": "-log10(padj)", "title": "Volcano"}],
    )
    stats: dict[str, Any] = Field(
        default_factory=dict,
        description="统计摘要（计数、阈值、provenance），供前端展示与大模型解读。",
        examples=[{"up": 1, "down": 0, "ns": 1, "total": 2}],
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="降级/截断等提示；为空表示无异常。",
        examples=[[]],
    )
