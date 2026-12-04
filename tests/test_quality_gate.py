"""tests/test_quality_gate.py — P1.3 多指标质量门与诚实降级。

分两层：

* **判定层**（`viz.quality.assess`）：纯函数，断言"哪个指标越界该产出哪条
  issue"、"哪些问题能靠重排修"；
* **渲染层**（`build_network_spec`）：断言降级确实发生、降级产物是合法的
  `VizSpec`、字段集与网络图一致、`on_bad_layout=report` 能保住原图型。

这一层测试的价值不在覆盖率，而在钉住几条**一改就出事**的约定：
覆盖率不足不算"布局问题"、有边的图永不降级、`lambda` 式缺字段引起的 KeyError。
"""

from __future__ import annotations

import math

import pytest

from viz.network import (
    ChartType,
    NetworkEdge,
    NetworkNode,
    build_network_spec,
)
from viz.quality import (
    DEFAULT_THRESHOLDS,
    GateStatus,
    QualityThresholds,
    assess,
    can_rank,
    plan_degradation,
)

# --------------------------------------------------------------------------- #
# 判定层
# --------------------------------------------------------------------------- #
_HEALTHY = {
    "stress": 0.10,
    "stress_coverage": 1.0,
    "neighborhood_preservation": 0.92,
    "crossings_per_1k_pairs": 12.0,
}


def test_healthy_layout_passes_without_issues() -> None:
    report = assess(_HEALTHY, node_count=20, edge_count=30)

    assert report.status is GateStatus.OK
    assert report.ok is True
    assert report.issues == ()
    assert report.severity == 0.0


def test_zero_edges_is_a_structure_problem_not_a_layout_problem() -> None:
    """0 边：重排修不了（没边就是没边），也不该被当成布局失败。"""
    report = assess(
        {"stress": 0.0, "stress_coverage": 0.0, "crossings_per_1k_pairs": 0.0},
        node_count=12,
        edge_count=0,
    )

    assert report.ok is False
    assert [issue.code for issue in report.issues] == ["no_edges"]
    assert report.structural_only is True
    assert report.needs_repair is False


def test_underpowered_stress_does_not_trigger_a_layout_rerun() -> None:
    """覆盖率不足归 structure 层。

    ⚠️ 这是本模块最容易写错的一条：覆盖率由**图的连通结构**决定（一堆两节点小
    分量），换布局不会改变分量划分。若把它判成 layout 问题，每个请求都会白跑
    两遍力导向，而且永远"修不好"。
    """
    report = assess(
        {
            "stress": 0.0,
            "stress_coverage": 0.25,
            "neighborhood_preservation": 0.9,
            "crossings_per_1k_pairs": 0.0,
        },
        node_count=12,
        edge_count=4,
    )

    assert [issue.code for issue in report.issues] == ["stress_underpowered"]
    assert report.needs_repair is False


def test_tiny_graphs_are_not_warned_about_stress_coverage() -> None:
    """4 个节点图没人会去读 stress，报覆盖率只是噪音。"""
    report = assess(
        {"stress": 0.0, "stress_coverage": 0.0, "crossings_per_1k_pairs": 0.0},
        node_count=4,
        edge_count=2,
    )

    assert report.issues == ()


def test_high_stress_is_reported_and_repairable() -> None:
    report = assess(
        {**_HEALTHY, "stress": 0.72},
        node_count=20,
        edge_count=30,
    )

    assert [issue.code for issue in report.issues] == ["stress_high"]
    assert report.needs_repair is True
    assert report.severity == pytest.approx(0.72 / 0.45 - 1.0, abs=1e-6)


def test_dense_crossings_alone_are_enough_to_fail() -> None:
    """交叉数不能被"低应力"补偿 —— 节点挤成一团时应力可以很低，边却糊成一片。"""
    report = assess(
        {**_HEALTHY, "crossings_per_1k_pairs": 480.0},
        node_count=20,
        edge_count=30,
    )

    assert [issue.code for issue in report.issues] == ["crossings_high"]
    assert report.status is GateStatus.UNRESOLVED


def test_low_neighborhood_preservation_is_a_dimension_the_old_score_ignored() -> None:
    """回归：旧 `_quality_score` 只看 stress + crossings，邻域被破坏也照样"达标"。

    邻域保持率低意味着"画面上挨着的节点在图里不相连"——这是误导，不是美观问题。
    """
    report = assess(
        {**_HEALTHY, "neighborhood_preservation": 0.05},
        node_count=20,
        edge_count=30,
    )

    assert [issue.code for issue in report.issues] == ["neighborhood_low"]


def test_crossing_density_is_skipped_on_small_graphs() -> None:
    """回归：4 节点完全图（K4）的交叉密度必然顶到几百/千对。

    分母是 C(E,2)，6 条边只有 3 对可比，2 个交叉就是 667/千对。而用户一眼就能
    读完 6 条边，不存在"追线"负担。实测 `dna repair`（4 节点 K4）被这条误判过。
    """
    report = assess(
        {**_HEALTHY, "crossings_per_1k_pairs": 667.0},
        node_count=4,
        edge_count=6,
    )

    assert [issue.code for issue in report.issues] == []


def test_neighborhood_is_skipped_on_tiny_graphs() -> None:
    """3 个节点的图，布局近邻与图近邻必然高度重合，这个数字没有区分力。"""
    report = assess(
        {
            "stress": 0.1,
            "stress_coverage": 1.0,
            "neighborhood_preservation": 0.0,
            "crossings_per_1k_pairs": 0.0,
        },
        node_count=3,
        edge_count=2,
    )

    assert [issue.code for issue in report.issues] == []


def test_severity_accumulates_per_metric_instead_of_cancelling() -> None:
    """多指标各自计分：一个维度严重超标不能被另一个维度"抵掉"。

    用同一组数值分别把两项拉到阈值外，severity 必须**相加**而不是取最大。
    """
    report = assess(
        {
            "stress": 0.90,  # 超 1.0
            "stress_coverage": 1.0,
            "neighborhood_preservation": 0.92,
            "crossings_per_1k_pairs": 300.0,  # 超 1.0
        },
        node_count=20,
        edge_count=30,
    )

    codes = {issue.code for issue in report.issues}
    assert codes == {"stress_high", "crossings_high"}
    assert report.severity == pytest.approx(2.0, abs=0.01)


def test_issues_expose_machine_readable_numbers() -> None:
    report = assess({**_HEALTHY, "stress": 0.9}, node_count=20, edge_count=30)

    payload = report.issues[0].as_dict()
    assert payload["code"] == "stress_high"
    assert payload["metric"] == "stress"
    assert payload["layer"] == "layout"
    assert payload["value"] == pytest.approx(0.9)
    assert payload["threshold"] == 0.45


def test_summary_field_set_is_constant_across_outcomes() -> None:
    """`stats.quality_*` 在达标与不达标时必须同构，否则调用方要写两套分支。"""
    ok = assess(_HEALTHY, node_count=20, edge_count=30).summary()
    bad = assess({**_HEALTHY, "stress": 0.9}, node_count=20, edge_count=30).summary()

    assert set(ok) == set(bad)
    assert ok["quality_issues"] == []
    bad_issues = bad["quality_issues"]
    assert isinstance(bad_issues, list) and len(bad_issues) == 1


# --------------------------------------------------------------------------- #
# 阈值参数校验
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("field", ["max_stress", "max_crossings", "min_neighborhood"])
def test_thresholds_reject_negative_values(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        QualityThresholds(**{field: -0.1})


def test_thresholds_reject_nan() -> None:
    with pytest.raises(ValueError, match="max_stress"):
        QualityThresholds(max_stress=float("nan"))


def test_zero_stress_threshold_is_rejected() -> None:
    """阈值 0 会让任何不完美的布局都失败 —— 那不是门，是拒绝服务。"""
    with pytest.raises(ValueError, match="max_stress"):
        QualityThresholds(max_stress=0.0)


# --------------------------------------------------------------------------- #
# 降级决策
# --------------------------------------------------------------------------- #
_SCORES = {"a": 1.0, "b": 0.6, "c": 0.2}
_DEGREES = {"a": 0, "b": 0, "c": 0}


def _zero_edge_report(node_count: int = 3, edge_count: int = 0):
    return assess(
        {"stress": 0.0, "stress_coverage": 0.0, "crossings_per_1k_pairs": 0.0},
        node_count=node_count,
        edge_count=edge_count,
    )


def test_can_rank_requires_distinguishable_values() -> None:
    assert can_rank(_SCORES, _DEGREES) is True
    assert can_rank({"a": 1.0, "b": 1.0, "c": 1.0}, _DEGREES) is False
    assert can_rank({"a": 0.0, "b": 0.0}, _DEGREES) is False


def test_can_rank_is_false_when_every_degree_is_zero_and_no_scores_exist() -> None:
    """无分数 + 无边：条形图会是一排等长条，比孤点图更有欺骗性。"""
    assert can_rank({}, {"a": 0, "b": 0, "c": 0}) is False


def test_degradation_requires_zero_edges() -> None:
    """有边就不降级 —— 条形图会丢掉拓扑。"""
    report = assess({**_HEALTHY, "stress": 0.9}, node_count=20, edge_count=30)

    plan = plan_degradation(report, scores=_SCORES, degrees=_DEGREES)

    assert plan.eligible is False
    assert "拓扑" in plan.reason


def test_degradation_is_blocked_when_nothing_can_be_ranked() -> None:
    plan = plan_degradation(_zero_edge_report(), scores={}, degrees={"a": 0, "b": 0, "c": 0})

    assert plan.eligible is False
    assert "等长条" in plan.reason


def test_degradation_happens_for_zero_edge_rankable_graphs() -> None:
    plan = plan_degradation(_zero_edge_report(), scores=_SCORES, degrees=_DEGREES)

    assert plan.eligible is True
    assert plan.sort_key == "score"


def test_degradation_falls_back_to_degree_when_no_scores() -> None:
    plan = plan_degradation(_zero_edge_report(), scores={}, degrees={"a": 0, "b": 3, "c": 1})

    assert plan.eligible is True
    assert plan.sort_key == "degree"


def test_disabled_gate_never_degrades() -> None:
    plan = plan_degradation(_zero_edge_report(), scores=_SCORES, degrees=_DEGREES, enabled=False)

    assert plan.eligible is False


# --------------------------------------------------------------------------- #
# 渲染层：降级产物
# --------------------------------------------------------------------------- #
def _isolated_scored(count: int = 5):
    return [
        NetworkNode(
            id=f"hsa{index}", label=f"Pathway {index}", kind="pathway", score=1.0 - index * 0.15
        )
        for index in range(count)
    ]


def test_zero_edge_retrieval_graph_degrades_to_a_valid_bar_spec() -> None:
    spec = build_network_spec(
        _isolated_scored(), [], layout="force", iterations=20, source="retrieval"
    )

    assert spec.chart_type is ChartType.BAR
    assert spec.stats["degraded_from"] == "network"
    assert spec.stats["quality_status"] == "degraded"
    assert spec.stats["edge_count"] == 0
    assert len(spec.data["traces"]) == 1
    assert spec.data["traces"][0]["type"] == "bar"
    assert spec.data["traces"][0]["orientation"] == "h"


def test_degraded_spec_keeps_the_stats_contract_of_a_network_spec() -> None:
    """回归：降级图必须补齐网络图的全部诊断字段。

    P1.2 踩过一次同类坑（`mmr=false` 时 stats 少字段，调用方读一次就 KeyError）。
    调用方不该为了读一个诊断值先判断图表类型。
    """
    network = build_network_spec(
        [NetworkNode(id="a", label="A", score=1.0), NetworkNode(id="b", label="B", score=0.5)],
        [NetworkEdge("a", "b")],
        layout="force",
        iterations=20,
        source="retrieval",
    )
    degraded = build_network_spec(
        _isolated_scored(), [], layout="force", iterations=20, source="retrieval"
    )

    # 网络图独有的节点级字段不在降级图里，其余诊断字段必须齐全。
    expected = {
        "node_count",
        "edge_count",
        "labelled",
        "layout",
        "layout_used",
        "seeded",
        "iterations",
        "dropped_edges",
        "stress",
        "stress_coverage",
        "crossings_per_1k_pairs",
        "neighborhood_preservation",
        "salience_method",
        "salience_status",
        "salience_spearman",
        "nodes_without_score",
        "quality_status",
        "quality_severity",
        "quality_issues",
    }
    assert expected <= set(network.stats)
    assert expected <= set(degraded.stats)


def test_ranking_places_the_most_relevant_item_at_the_top() -> None:
    """Plotly 横向条形图的类目自下而上，所以数组要**升序**放，最高分才在顶部。"""
    spec = build_network_spec(
        _isolated_scored(4), [], layout="force", iterations=20, source="retrieval"
    )

    values = spec.data["traces"][0]["x"]
    labels = spec.data["traces"][0]["y"]

    assert values == sorted(values), "数组必须升序，否则最高分会被画在底部"
    assert values[-1] == max(values)
    # items 是给人/LLM 读的，按相关性降序
    assert spec.data["items"][0]["score"] >= spec.data["items"][-1]["score"]
    assert labels[-1] == "Pathway 0"


def test_degraded_spec_carries_the_zero_edge_explanation() -> None:
    """降级不能把"为什么没有边"吞掉 —— 那正是用户最需要知道的一件事。"""
    spec = build_network_spec(
        _isolated_scored(), [], layout="force", iterations=20, source="retrieval"
    )

    assert any("共享基因" in warning for warning in spec.warnings)
    assert spec.stats["degrade_reason"]


def test_report_mode_keeps_the_network_and_explains() -> None:
    spec = build_network_spec(
        _isolated_scored(),
        [],
        layout="force",
        iterations=20,
        source="retrieval",
        on_bad_layout="report",
    )

    assert spec.chart_type is ChartType.NETWORK
    assert spec.stats["quality_status"] == "unresolved"
    assert spec.stats["quality_issues"][0]["code"] == "no_edges"
    assert any("共享基因" in warning for warning in spec.warnings)


def test_edges_prevent_degradation_even_when_layout_is_poor() -> None:
    """有边的图哪怕画得差也不换图型：拓扑信息比排布美观更值钱。"""
    nodes = [NetworkNode(id=f"n{index}", label=f"N{index}") for index in range(8)]
    edges = [NetworkEdge("n0", f"n{index}") for index in range(1, 8)]

    spec = build_network_spec(nodes, edges, layout="force", iterations=10)

    assert spec.chart_type is ChartType.NETWORK


def test_invalid_on_bad_layout_is_rejected() -> None:
    with pytest.raises(ValueError, match="on_bad_layout"):
        build_network_spec(_isolated_scored(), [], on_bad_layout="ignore")


# --------------------------------------------------------------------------- #
# 重排
# --------------------------------------------------------------------------- #
def _crossing_bowtie() -> tuple[list[NetworkNode], list[NetworkEdge]]:
    """种子坐标恰好让两条边交叉（蝴蝶结）。

    ⚠️ 只用于「显式 seed 不被覆盖」这类与交叉密度无关的用例。质量门对边数 < 8
    的图不判交叉，所以它**不会**触发重排 —— 想测重排请用 :func:`_crossing_ladder`。
    """
    nodes = [
        NetworkNode(id="a", label="a", x=0.0, y=0.0),
        NetworkNode(id="b", label="b", x=100.0, y=100.0),
        NetworkNode(id="c", label="c", x=0.0, y=100.0),
        NetworkNode(id="d", label="d", x=100.0, y=0.0),
    ]
    edges = [NetworkEdge("a", "b"), NetworkEdge("c", "d")]
    return nodes, edges


def _crossing_ladder() -> tuple[list[NetworkNode], list[NetworkEdge]]:
    """8 节点 / 8 边，种子坐标下 4 条对角边两两相交（实测 500 交叉 / 千对）。"""
    nodes: list[NetworkNode] = []
    for index in range(4):
        nodes.append(NetworkNode(id=f"p{index}", label=f"P{index}", x=100.0 * index, y=100.0))
        nodes.append(NetworkNode(id=f"q{index}", label=f"Q{index}", x=100.0 * index, y=0.0))
    edges = [NetworkEdge(f"p{index}", f"q{3 - index}") for index in range(4)]
    edges += [NetworkEdge(f"p{index}", f"q{index}") for index in range(4)]
    return nodes, edges


def test_auto_repairs_a_crossing_seed_layout() -> None:
    nodes, edges = _crossing_ladder()

    spec = build_network_spec(nodes, edges, layout="auto")

    assert spec.stats["layout_used"] == "force"
    assert spec.stats["quality_status"] in {"repaired", "unresolved"}
    assert any("质量门" in warning for warning in spec.warnings)
    # 修复说明必须带前后数字，否则用户无法复核
    assert any("应力" in warning and "交叉" in warning for warning in spec.warnings)


def test_explicit_seed_layout_is_never_overridden() -> None:
    """用户明确要官方坐标时，质量门只能报告，不能偷偷换掉布局。"""
    nodes, edges = _crossing_bowtie()

    spec = build_network_spec(nodes, edges, layout="seed")

    assert spec.stats["layout_used"] == "seed"
    assert spec.stats["seeded"] is True


def test_stress_coverage_is_reported_for_every_network_spec() -> None:
    """覆盖率是判断 stress 是否可信的前提，必须始终在 stats 里。"""
    nodes, edges = _crossing_bowtie()

    spec = build_network_spec(nodes, edges, layout="force", iterations=10)

    assert "stress_coverage" in spec.stats
    assert 0.0 <= spec.stats["stress_coverage"] <= 1.0
    # 4 个节点、两个二节点分量 -> 没有分量够得上 len >= 3，覆盖率必须是 0
    assert spec.stats["stress_coverage"] == 0.0


def test_all_isolated_graph_reports_zero_coverage_instead_of_perfect_stress() -> None:
    """回归：12 个孤点的 stress 是 0.0，不能被读成"布局完美"。"""
    nodes = [NetworkNode(id=str(index), label=f"N{index}") for index in range(12)]

    spec = build_network_spec(nodes, [], layout="force", iterations=10)

    assert spec.stats["stress"] == 0.0
    assert spec.stats["stress_coverage"] == 0.0


def test_thresholds_are_exposed_for_auditing() -> None:
    """阈值必须随图回传：用户看到"不达标"时要能查到判据，而不是猜。"""
    spec = build_network_spec(_isolated_scored(), [], layout="force", iterations=10)

    assert spec.stats["quality_thresholds"]["max_stress"] == DEFAULT_THRESHOLDS.max_stress
    assert spec.stats["quality_thresholds"]["max_crossings"] == DEFAULT_THRESHOLDS.max_crossings


def test_no_degradation_for_source_bipartite_without_scores() -> None:
    """二部图兜底没有分数、度数为 1 —— 降级成条形图毫无信息量，必须保留网络图。"""
    nodes = [NetworkNode(id=f"n{index}", label=f"G{index}") for index in range(4)]
    nodes.append(NetworkNode(id="hub", label="PATHWAY", kind="pathway"))
    edges = [NetworkEdge("hub", f"n{index}") for index in range(4)]

    spec = build_network_spec(nodes, edges, layout="force", iterations=20, source="bipartite")

    assert spec.chart_type is ChartType.NETWORK


def test_severity_is_monotone_in_the_failing_metric() -> None:
    """同一指标越糟，severity 必须越大 —— 否则重排无法比较两个候选。"""
    values = [
        assess({**_HEALTHY, "stress": stress}, node_count=20, edge_count=30).severity
        for stress in (0.46, 0.6, 0.9)
    ]

    assert values[0] < values[1] < values[2]


def test_non_finite_metrics_are_reported_instead_of_passing_silently() -> None:
    """NaN 参与比较恒为 False —— 不显式处理，坏指标会被读成"达标"。"""
    report = assess({**_HEALTHY, "stress": math.nan}, node_count=20, edge_count=30)

    assert [issue.code for issue in report.issues] == ["metric_invalid"]
    assert report.ok is False


def test_none_metric_falls_back_to_the_default() -> None:
    """`None` 是"没提供"，与 NaN 不同：用默认值，不报问题。"""
    report = assess({**_HEALTHY, "stress": None}, node_count=20, edge_count=30)

    assert report.ok is True
