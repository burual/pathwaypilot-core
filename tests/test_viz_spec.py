"""tests/test_viz_spec.py — VizSpec 规格层与能力注册表的单元测试。

不依赖 HTTP、不依赖数据库：只验证「规格是否稳定、能力是否按约定产出」。
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from viz.capabilities import (
    CAPABILITIES,
    DescribeDatasetParams,
    describe_dataset,
    execute_capability,
    list_charts,
    suggest_chart,
    to_openai_tools,
    to_system_prompt,
)
from viz.spec import ChartType, RenderMode, VizSpec


# --------------------------------------------------------------------------- #
# VizSpec
# --------------------------------------------------------------------------- #
def test_viz_spec_defaults_to_2d() -> None:
    # Arrange / Act
    spec = VizSpec(chart_type="volcano", data={"traces": []})

    # Assert
    assert spec.mode is RenderMode.TWO_D
    assert spec.chart_type is ChartType.VOLCANO


def test_viz_spec_rejects_unknown_mode() -> None:
    # Act / Assert
    with pytest.raises(ValidationError):
        VizSpec(chart_type="volcano", mode="4d", data={"traces": []})


# --------------------------------------------------------------------------- #
# describe_dataset
# --------------------------------------------------------------------------- #
def test_describe_dataset_matrix_returns_shape_and_stats() -> None:
    # Arrange
    params = DescribeDatasetParams(matrix=[[1.0, 2.0], [3.0, 4.0]], columns=["S1", "S2"])

    # Act
    result = describe_dataset(params)

    # Assert
    assert result["kind"] == "matrix"
    assert result["n_rows"] == 2
    assert result["n_columns"] == 2
    assert [item["column"] for item in result["column_stats"]] == ["S1", "S2"]
    assert result["column_stats"][0]["mean"] == pytest.approx(2.0)


def test_describe_dataset_requires_matrix_or_records() -> None:
    # Act / Assert
    with pytest.raises(ValidationError):
        DescribeDatasetParams()


# --------------------------------------------------------------------------- #
# suggest_chart
# --------------------------------------------------------------------------- #
def test_suggest_chart_prefers_volcano_when_de_columns_present() -> None:
    # Arrange
    from viz.capabilities import SuggestChartParams

    params = SuggestChartParams(
        n_samples=24,
        n_features=2000,
        has_fold_change=True,
        has_pvalue=True,
        n_groups=2,
    )

    # Act
    result = suggest_chart(params)

    # Assert
    assert result["recommendations"][0]["chart_type"] == "volcano"


def test_suggest_chart_falls_back_to_bar() -> None:
    # Arrange
    from viz.capabilities import SuggestChartParams

    # Act
    result = suggest_chart(SuggestChartParams())

    # Assert
    assert result["recommendations"][0]["chart_type"] == "bar"


# --------------------------------------------------------------------------- #
# 投影
# --------------------------------------------------------------------------- #
def test_to_openai_tools_contains_all_capabilities() -> None:
    # Act
    tools = to_openai_tools()

    # Assert
    names = {tool["function"]["name"] for tool in tools}
    assert names == set(CAPABILITIES)
    assert {"render_chart", "describe_dataset", "suggest_chart"} <= names
    assert all(tool["function"]["parameters"]["type"] == "object" for tool in tools)


def test_to_system_prompt_mentions_core_tools() -> None:
    # Act
    prompt = to_system_prompt()

    # Assert
    assert "render_chart" in prompt
    assert "describe_dataset" in prompt
    assert "2D" in prompt


def test_list_charts_marks_implemented_flags() -> None:
    # Act
    charts = {item["chart_type"]: item for item in list_charts()}

    # Assert
    assert charts["volcano"]["implemented"] is True
    assert charts["embedding"]["modes"] == ["2d", "3d"]
    assert charts["ma"]["implemented"] is False


# --------------------------------------------------------------------------- #
# render_chart（经 execute_capability 走统一入口）
# --------------------------------------------------------------------------- #
def test_render_volcano_builds_three_category_traces() -> None:
    # Act
    spec = execute_capability(
        "render_chart",
        {
            "chart_type": "volcano",
            "mode": "2d",
            "data": {
                "log2FoldChange": [2.5, -2.0, 0.1],
                "padj": [0.001, 0.01, 0.5],
            },
        },
    )

    # Assert
    assert isinstance(spec, VizSpec)
    assert spec.mode is RenderMode.TWO_D
    assert spec.stats["up"] == 1
    assert spec.stats["down"] == 1
    assert spec.stats["ns"] == 1
    assert spec.stats["total"] == 3


def test_render_embedding_3d_uses_scatter3d() -> None:
    # Act
    spec = execute_capability(
        "render_chart",
        {
            "chart_type": "embedding",
            "mode": "3d",
            "data": {"coords": [[1, 2, 3], [4, 5, 6]], "groups": ["A", "B"]},
        },
    )

    # Assert
    assert spec.mode is RenderMode.THREE_D
    assert spec.data["traces"][0]["type"] == "scatter3d"
    assert spec.stats["dims"] == 3


def test_render_heatmap_3d_uses_surface() -> None:
    # Act
    spec = execute_capability(
        "render_chart",
        {
            "chart_type": "heatmap",
            "mode": "3d",
            "data": {"matrix": [[1, 2], [3, 4]]},
        },
    )

    # Assert
    assert spec.mode is RenderMode.THREE_D
    assert spec.data["traces"][0]["type"] == "surface"


def test_render_volcano_downgrades_3d_with_warning() -> None:
    # Act
    spec = execute_capability(
        "render_chart",
        {
            "chart_type": "volcano",
            "mode": "3d",
            "data": {"log2FoldChange": [2.5], "padj": [0.001]},
        },
    )

    # Assert
    assert spec.mode is RenderMode.TWO_D
    assert spec.warnings


def test_render_unimplemented_chart_raises() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="暂未实现"):
        execute_capability(
            "render_chart",
            {"chart_type": "ma", "data": {"matrix": [[1, 2]]}},
        )


def test_execute_unknown_capability_raises_key_error() -> None:
    # Act / Assert
    with pytest.raises(KeyError):
        execute_capability("does_not_exist", {})


# --------------------------------------------------------------------------- #
# render_chart(volcano)：padj 合法性（回归）
# --------------------------------------------------------------------------- #
def _volcano(padj: list[float], lfc: list[float] | None = None):
    from viz.capabilities import RenderChartParams, render_chart

    return render_chart(
        RenderChartParams(
            chart_type="volcano",
            data={
                "log2FoldChange": lfc if lfc is not None else [2.0] * len(padj),
                "padj": padj,
            },
        )
    )


@pytest.mark.parametrize("bad_padj", [-0.1, -1e-9, 1.5, 2.0])
def test_volcano_rejects_impossible_padj(bad_padj: float) -> None:
    """回归：padj 越界时旧实现被 `max(v, 1e-300)` 夹住，静默画到 y=300 并归入 ns。

    -0.1 这种值只可能是「传错列」（把 log2FC 或 -log10(padj) 当 padj），
    画成图顶的灰点会把数据错误伪装成"极显著但不显著"的怪点。
    """
    with pytest.raises(ValueError, match="padj"):
        _volcano([bad_padj])


def test_volcano_keeps_zero_padj_but_reports_it_in_warnings() -> None:
    """padj 下溢为 0 是真实存在的：保留出图，但必须显式告知被抬到图顶。"""
    # Act
    spec = _volcano([0.0, 0.01])

    # Assert
    assert spec.data["traces"][0]["y"][0] == 300.0
    assert any("padj 为 0" in warning for warning in spec.warnings)


def test_volcano_with_valid_padj_produces_no_padj_warning() -> None:
    spec = _volcano([0.001])
    assert not any("padj" in warning for warning in spec.warnings)


# --------------------------------------------------------------------------- #
# describe_dataset：矩阵缺失值（回归）
# --------------------------------------------------------------------------- #
def test_describe_dataset_accepts_missing_values_in_matrix() -> None:
    """回归：声明 `list[list[float]]` 时 Pydantic 在入口就拒掉 null，
    而 `_describe_matrix` 里专门写了 `if row[j] is not None` —— 类型与实现
    对同一件事说了两套话，那句分支永远是死代码。表达矩阵的空值是常态。
    """
    # Act
    result = describe_dataset(
        DescribeDatasetParams(matrix=[[1.0, None], [3.0, 4.0]], columns=["S1", "S2"])
    )

    # Assert：S2 只统计到 1 个非空值，且不把 null 当 0
    stats = {row["column"]: row for row in result["column_stats"]}
    assert stats["S1"]["n"] == 2
    assert stats["S1"]["mean"] == 2.0
    assert stats["S2"]["n"] == 1
    assert stats["S2"]["mean"] == 4.0


def test_describe_dataset_reports_all_missing_column_without_fake_stats() -> None:
    result = describe_dataset(DescribeDatasetParams(matrix=[[None], [None]]))

    stats = result["column_stats"][0]
    assert stats["n"] == 0
    assert "mean" not in stats


# --------------------------------------------------------------------------- #
# render_chart(heatmap / embedding)：自由 dict 的入参必须落到 422 而不是 500
# --------------------------------------------------------------------------- #
def _render(**kwargs):
    from viz.capabilities import RenderChartParams, render_chart

    return render_chart(RenderChartParams(**kwargs))


def test_heatmap_keeps_missing_cells_as_null_without_zscore() -> None:
    """回归：`zscore=false` 分支直接 `float(cell)`，null 会抛 TypeError。

    TypeError 不是 ValueError，路由把它归到 `except Exception` → **500**。
    输入错误被打成服务端故障，前端只能显示"服务器开小差了"。修复后缺失值
    原样以 null 交给 Plotly（渲染成空白格）。
    """
    spec = _render(
        chart_type="heatmap",
        data={"matrix": [[1.0, None]]},
        encoding={"zscore": False},
    )

    assert spec.data["traces"][0]["z"] == [[1.0, None]]


def test_heatmap_keeps_missing_cells_as_null_when_zscored() -> None:
    spec = _render(chart_type="heatmap", data={"matrix": [[1.0, None, 3.0]]})

    z = spec.data["traces"][0]["z"][0]
    assert z[0] == -1.0
    assert z[1] is None  # 缺失值不补 0，也不留 nan
    assert z[2] == 1.0


def test_heatmap_rejects_non_numeric_cell() -> None:
    with pytest.raises(ValueError, match="不是数值"):
        _render(chart_type="heatmap", data={"matrix": [["x", 1.0]]})


def test_embedding_rejects_non_numeric_coordinates() -> None:
    """回归：`coords=[["a","b"]]` 曾原样进 trace.x/y，返回 200 画出分类轴乱点。"""
    with pytest.raises(ValueError, match="coords 含非数值项"):
        _render(chart_type="embedding", data={"coords": [["a", "b"]]})


def test_embedding_rejects_non_array_point() -> None:
    with pytest.raises(ValueError, match="coords"):
        _render(chart_type="embedding", data={"coords": ["ab"]})


def test_volcano_rejects_non_finite_log2_fold_change() -> None:
    with pytest.raises(ValueError, match="非有限值"):
        _render(chart_type="volcano", data={"log2FoldChange": [float("inf")], "padj": [0.01]})
