"""viz/quality.py — 布局质量门：多指标联合判定 + 择优重排 + 诚实降级。

## 为什么需要"门"，而不是多写几条 warning

`viz/network.py` 早就会算 ``stress`` / ``crossings_per_1k_pairs`` /
``neighborhood_preservation``，但那些数字此前只有两个用途：拼进 ``stats``，
以及在阈值越界时追加一句中文提示。**图画得再糟也照样返回**。于是"质量度量"
退化成了注释 —— 用户看到一屏糊成一团的点，`warnings` 里躺着一条"应力偏高"，
没有下一步。

本模块把散落的阈值收成**一处**，并明确区分两种失败：

* **可重排修的**（layout 层）：应力高、交叉密、邻域被破坏。力导向没收敛、
  种子坐标与提取出的关系图不匹配 —— 换个布局或加迭代就能改善。
* **重排修不了的**（structure 层）：一条边都没有。这不是布局算错，是数据里
  本来就没有关系可画。

混为一谈的代价是双向的：把结构问题当布局问题，会白跑几次布局还画出一张散点图；
把布局问题当结构问题，会过早放弃一张本来能救的图。

## 三个"指标在撒谎"的坑

**1. 全孤立图的 ``stress`` 恒为 0。** Kruskal 应力只在连通分量内部有定义，
``viz.network._layout_metrics`` 对 ``len(component) < 3`` 的分量直接跳过。
于是 12 个孤点的 ``stress = 0.0``，看起来"完美"，实际一个距离对都没算。
修法是同时报告 ``stress_coverage``（参与计算的节点占比），并把覆盖率不足本身
当作一条 issue —— **分数低不等于达标，可能只是没测量**。

**2. 交叉密度可以被"优化"到 0。** 把所有节点塞进一个极小的范围，边就都不相交了。
所以交叉数必须与应力、邻域保持**联合**判定，任何单项都能被作弊。

**3. ``neighborhood_preservation`` 对孤立点缺省跳过。** 它不惩罚孤立点（孤立点
没有图近邻可比），所以稀疏图的邻域保持率反而漂亮。这也是"联合判定"的理由：
孤立率单独看。

## 降级为什么要条件

降级是"换成按相关性排序的横向条形图"。它只在**降级后信息量更大**时才成立：

* 图本来要表达关系，但一条边都没有（关系层信息为 0）；
* 而且存在可排序的量（相关性分数，或非零度数）—— 否则条形图是一排等长条，
  比孤点图更糟。

两条不满足就不降级：保留网络图 + 强警告。宁可在原图型上诚实地说"这图不好"，
也不要换一张同样没内容、却让用户以为"已经处理过了"的图。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

__all__ = [
    "DEFAULT_THRESHOLDS",
    "DegradePlan",
    "GateStatus",
    "Issue",
    "QualityReport",
    "QualityThresholds",
    "assess",
    "can_rank",
    "plan_degradation",
]


class GateStatus(str, Enum):
    """质量门结论。

    这里的取值是**互斥的最终状态**，不是"不达标 + 已处理"的叠加 ——
    调用方读一个字段就能知道该按什么渲染。
    """

    OK = "ok"
    """全部指标达标。"""
    REPAIRED = "repaired"
    """初始布局不达标，重排后达标（`stats.layout_used` 会指向最终用的布局）。"""
    DEGRADED = "degraded"
    """不达标且重排无效，已降级为排序条形图（`chart_type` 变成 `bar`）。"""
    UNRESOLVED = "unresolved"
    """不达标、未降级（不可排序或门被设为只报告）。原图型保留 + 强警告。"""


@dataclass(frozen=True, slots=True)
class QualityThresholds:
    """质量门阈值。

    ``max_stress`` 沿用 ``viz.network._AUTO_GATE_SCORE`` 拆出来的 0.45：这是
    "结构在平面上被压缩到看不清"的经验线；``max_crossings`` 取 150 —— 每千对
    边 150 个交叉意味着平均每 7 对边就有一对交叉，已经很难顺着边读。
    """

    max_stress: float = 0.45
    max_crossings: float = 150.0
    min_neighborhood: float = 0.30
    #: 参与应力计算的节点占比下限。低于它时 stress 不可信（见模块文档第 1 条坑）。
    min_stress_coverage: float = 0.50

    def __post_init__(self) -> None:
        for name in ("max_stress", "max_crossings", "min_neighborhood", "min_stress_coverage"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or math.isnan(value):
                raise ValueError(f"{name} 必须是有限数值，当前为 {value!r}")
            if value < 0:
                raise ValueError(f"{name} 不能为负，当前为 {value}")
        if self.max_stress <= 0:
            raise ValueError("max_stress 必须为正 —— 应力越低越好，阈值 0 会让任何非完美布局都失败")


DEFAULT_THRESHOLDS = QualityThresholds()


@dataclass(frozen=True, slots=True)
class Issue:
    """一条不达标的判定。

    ``excess`` 是**超出阈值的相对幅度**（0 = 刚好卡线，1 = 差一倍）。用它而不是
    原始数值来比较不同指标，是因为应力（0–1）与交叉数（0–数百）不同量纲，
    直接相加会让交叉数主导决策。

    ``layer`` 只有两个取值，含义是**重排能不能修**：

    * ``structure``：修不了。0 边、以及"应力测不出来"这类由图结构决定的问题 ——
      再怎么换布局，三个节点的分量还是三个节点，覆盖率和边数都不会变；
    * ``layout``：可能修。应力高、交叉密、邻域被破坏。
    """

    code: str
    layer: str
    metric: str
    value: float
    threshold: float
    excess: float
    message: str

    def as_dict(self) -> dict[str, str | float]:
        return {
            "code": self.code,
            "layer": self.layer,
            "metric": self.metric,
            "value": round(self.value, 4),
            "threshold": self.threshold,
            "excess": round(self.excess, 4),
        }


@dataclass(frozen=True, slots=True)
class QualityReport:
    """一次质量判定的完整结论。"""

    status: GateStatus
    issues: tuple[Issue, ...] = ()
    #: 总劣化度 = 各 issue 的 excess 之和。0 表示达标。用于在多个候选布局间排序。
    severity: float = 0.0
    node_count: int = 0
    edge_count: int = 0

    @property
    def ok(self) -> bool:
        """是否还有问题。

        ⚠️ 判据是 ``issues`` 为空，不是 ``status is OK``：重排修好后状态是
        ``REPAIRED``，但它确实已经达标了。用状态去判会让"修好了"被当成"没修好"。
        """
        return not self.issues

    @property
    def has_structure_issue(self) -> bool:
        """存在重排修不了的问题（0 边）。"""
        return any(issue.layer == "structure" for issue in self.issues)

    @property
    def needs_repair(self) -> bool:
        """存在**可能**靠重排修好的问题。

        只报 layout 层：结构问题重排一百次也是一张散点图，不该浪费那几次布局。
        """
        return any(issue.layer == "layout" for issue in self.issues)

    @property
    def structural_only(self) -> bool:
        """全部问题都在结构层 —— 重排无意义。"""
        return bool(self.issues) and not self.needs_repair

    def messages(self) -> list[str]:
        return [issue.message for issue in self.issues]

    def summary(self) -> dict[str, object]:
        """给 ``VizSpec.stats`` 用的扁平字典（字段集恒定，便于调用方读取）。"""
        return {
            "quality_status": self.status.value,
            "quality_severity": round(self.severity, 4),
            "quality_issues": [issue.as_dict() for issue in self.issues],
        }


def _number(metrics: Mapping[str, float | int | None], key: str, default: float) -> float:
    """从指标字典里取一个数。

    ``None`` 视为"没提供"用默认值；提供了但不是数（字符串、NaN、inf）返回 NaN，
    交给调用方判为无效 —— **不能**静默换成默认值，那等于把坏指标洗成达标。
    """
    raw = metrics.get(key, default)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return math.nan


def _excess_max(value: float, threshold: float) -> float:
    """超上限的相对幅度：``value/threshold - 1``，钳在 0。"""
    if threshold <= 0:
        return 0.0
    return max(0.0, value / threshold - 1.0)


def _excess_min(value: float, threshold: float) -> float:
    """低于下限的相对幅度：``threshold/value - 1``。

    ``value == 0`` 时不能用除法（会得到 inf，任何两个候选都无法比较），
    按"差整整一个阈值"记作 1.0 —— 它已经是最差档，再大的数字没有决策意义。
    """
    if threshold <= 0:
        return 0.0
    if value <= 0:
        return 1.0
    return max(0.0, threshold / value - 1.0)


def assess(
    metrics: Mapping[str, float | int | None],
    *,
    node_count: int,
    edge_count: int,
    thresholds: QualityThresholds = DEFAULT_THRESHOLDS,
) -> QualityReport:
    """对一次布局结果做多指标联合判定。

    ``metrics`` 直接吃 ``LayoutResult.metrics``（stress / neighborhood_preservation /
    crossings_per_1k_pairs / components / stress_coverage）。
    """
    issues: list[Issue] = []

    # ---- structure 层：重排修不了 ---------------------------------------- #
    if node_count > 1 and edge_count == 0:
        # 0 边不是布局失败，是数据里没有关系。单独成层，语义上就不该进重排队列。
        # 它的解释文本由调用方给（KGML 缺 `<reaction>` 与"通路间无共享基因"是
        # 两件不同的事），这里只给判定，不给话术。
        issues.append(
            Issue(
                code="no_edges",
                layer="structure",
                metric="edge_count",
                value=0.0,
                threshold=1.0,
                excess=1.0,
                message="没有任何关系边，图里只有孤立节点。",
            )
        )

    # ---- layout 层：重排可能修好 ------------------------------------------ #
    stress = _number(metrics, "stress", 0.0)
    coverage = _number(metrics, "stress_coverage", 1.0)
    crossings = _number(metrics, "crossings_per_1k_pairs", 0.0)
    neighborhood = _number(metrics, "neighborhood_preservation", 1.0)

    # NaN 参与任何比较都恒为 False —— 若不管它，"指标坏了"会被读成"指标正常"。
    # 这类值只可能来自退化输入（坐标全 NaN、空图），所以单独报一条，不假装
    # 它是"应力 0"。
    invalid = [
        name
        for name, value in (
            ("stress", stress),
            ("stress_coverage", coverage),
            ("crossings_per_1k_pairs", crossings),
            ("neighborhood_preservation", neighborhood),
        )
        if not math.isfinite(value)
    ]
    if invalid and edge_count > 0:
        issues.append(
            Issue(
                code="metric_invalid",
                layer="layout",
                metric=invalid[0],
                value=0.0,
                threshold=0.0,
                excess=1.0,
                message=(
                    f"布局指标 {', '.join(invalid)} 不是有限数值（NaN/inf），"
                    "无法判定质量；通常意味着输入坐标退化了。"
                ),
            )
        )

    # ⚠️ 覆盖率必须先判：stress=0 有两种含义 —— "布局完美"和"一个距离对都没算"。
    # 0 边场景已由上面接管，这里只管"有边但大部分节点没进入计算"（例如一堆
    # 两节点小分量：每对都只有 1 条边，够不上 len(component) >= 3 的门槛）。
    #
    # 归到 structure 层：覆盖率由图结构决定，重排一百次还是同样的分量划分。
    # 节点少于 6 个时不报 —— 小图没人会去读 stress，报出来只是噪音。
    if edge_count > 0 and node_count >= 6 and coverage < thresholds.min_stress_coverage:
        issues.append(
            Issue(
                code="stress_underpowered",
                layer="structure",
                metric="stress_coverage",
                value=coverage,
                threshold=thresholds.min_stress_coverage,
                excess=_excess_min(coverage, thresholds.min_stress_coverage),
                message=(
                    f"只有 {coverage:.0%} 的节点参与了应力计算（其余落在不足 3 个节点的"
                    "小分量里），stress 数值参考价值有限，不代表布局准确。"
                ),
            )
        )

    if edge_count > 0 and stress > thresholds.max_stress:
        issues.append(
            Issue(
                code="stress_high",
                layer="layout",
                metric="stress",
                value=stress,
                threshold=thresholds.max_stress,
                excess=_excess_max(stress, thresholds.max_stress),
                message=(
                    f"布局应力偏高（stress={stress:.2f}），图结构在平面上被压缩较多；"
                    "建议减少节点数或改用分层视图。"
                ),
            )
        )

    # ⚠️ 边数少于 8 时不判交叉密度。这个指标是"每千**对**边"的比值，分母是
    # C(E,2)：4 个节点的完全图只有 15 对边、其中 3 对可比，任何 2 个交叉都会
    # 顶到 667/千对 —— 而用户一眼就能看完 6 条边，根本不存在"顺着线追踪"的负担。
    # 实测 `dna repair`（4 节点 K4）就是被这条误判的。
    if edge_count >= 8 and crossings > thresholds.max_crossings:
        issues.append(
            Issue(
                code="crossings_high",
                layer="layout",
                metric="crossings_per_1k_pairs",
                value=crossings,
                threshold=thresholds.max_crossings,
                excess=_excess_max(crossings, thresholds.max_crossings),
                message=(
                    f"边交叉密集（{crossings:.0f} / 千对），连线互相遮挡难以追踪；"
                    "建议先按语义过滤边或启用边捆绑。"
                ),
            )
        )

    # 邻域保持只在"够得着"时才判：节点少于 3 个时布局近邻与图近邻几乎重合，
    # 数字没有区分力（也是 salience 那边 degenerate 的同一种谨慎）。
    if edge_count > 0 and node_count >= 4 and neighborhood < thresholds.min_neighborhood:
        issues.append(
            Issue(
                code="neighborhood_low",
                layer="layout",
                metric="neighborhood_preservation",
                value=neighborhood,
                threshold=thresholds.min_neighborhood,
                excess=_excess_min(neighborhood, thresholds.min_neighborhood),
                message=(
                    f"布局近邻与图上近邻的重合率偏低（{neighborhood:.0%}），"
                    "画面上挨着的节点在图里未必相连。"
                ),
            )
        )

    severity = sum(issue.excess for issue in issues)
    return QualityReport(
        status=GateStatus.OK if not issues else GateStatus.UNRESOLVED,
        issues=tuple(issues),
        severity=severity,
        node_count=node_count,
        edge_count=edge_count,
    )


def can_rank(
    scores: Mapping[str, float],
    degrees: Mapping[str, int],
    *,
    min_distinct: int = 2,
) -> bool:
    """降级成条形图之后是否有信息量。

    两个条件都要满足：至少有两个**可区分**的值，且不全是 0。全部等值时条形图
    是一排等长条 —— 比孤点图更糟，因为它看起来像"有结论"。
    """
    values = [value for value in scores.values()] or [float(value) for value in degrees.values()]
    distinct = {round(value, 9) for value in values}
    if len(distinct) < min_distinct:
        return False
    return any(value != 0 for value in values)


@dataclass(frozen=True, slots=True)
class DegradePlan:
    """降级决策（只描述"要不要降"，不产 spec —— 产图留在 viz.network）。

    把决策与产图分开的理由：``viz/quality.py`` 不 import ``viz.spec``，
    因此可以被 network 与将来的其它图型共用一个判定逻辑，也不会引入循环依赖。
    """

    eligible: bool
    reason: str = ""
    sort_key: str = "score"


def plan_degradation(
    report: QualityReport,
    *,
    scores: Mapping[str, float],
    degrees: Mapping[str, int],
    enabled: bool = True,
) -> DegradePlan:
    """判断是否该降级，以及按什么排序。"""
    if not enabled:
        return DegradePlan(eligible=False, reason="质量门被设为只报告（on_bad_layout=report）")
    if report.ok:
        return DegradePlan(eligible=False, reason="指标达标，无需降级")
    if report.edge_count > 0:
        # 有边、只是画得不好 —— 换条形图会丢掉拓扑信息，得不偿失。
        # ⚠️ 判据是"有没有边"，不是 `has_structure_issue`：覆盖率不足同样归在
        # structure 层（重排修不了），但那种图**是有边的**，不该降级。
        return DegradePlan(
            eligible=False,
            reason="布局质量不足但图仍有拓扑信息，降级会丢失连接关系",
        )
    if not can_rank(scores, degrees):
        return DegradePlan(
            eligible=False,
            reason="没有可排序的量（既无相关性分数也无非零度数），条形图会是一排等长条",
        )
    return DegradePlan(
        eligible=True,
        reason="没有任何关系边，按相关性排序能传达更多信息",
        sort_key="score" if any(value != 0 for value in scores.values()) else "degree",
    )
