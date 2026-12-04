"""viz/network.py — 通路拓扑网络图与力导向布局（P0-c）。

## 这个模块解决什么

`viz/` 其余模块都是"统计图"（火山/热图/降维…），输入是表格。网络图的输入是
**图**（节点 + 边），需要先算布局。本模块做两件事：

1. **布局**：`layout_network()` —— ForceAtlas2 风格力导向，支持用 KGML 原生坐标
   作初始种子；
2. **成图**：`build_network_spec()` —— 把布局结果转成与 Plotly 兼容的
   :class:`viz.spec.VizSpec`（traces + encoding + stats + warnings）。

## 为什么优先用 KEGG 坐标当种子

KGML 的 ``graphics/@x`` / ``@y`` 就是官方通路图上方框的位置，本身已经是一张
"人画过的、可读的"布局。从它出发做少量松弛，比从随机初始化的力导向结果更稳、
更快，也更容易让熟悉 KEGG 的用户产生方位感。只有在**没有坐标**或显式要求
``layout="force"`` 时才从头跑力导向。

## 为什么网络图不开 3D

三维图里"看起来近"不等于"图上近"（透视投影会压缩远处），而通路网络的核心
读法是"谁和谁相连"。因此 ``mode="3d"`` 会**降级为 2D** 并写一条 warning ——
这与 ``docs/RETRIEVAL_VIZ_JOINT_OPTIMIZATION.md`` 的结论一致。

## 质量度量（不是"画出来就算完"）

布局好坏必须可测，否则"优化布局"只是换一种丑法。这里回传三个指标：

* ``stress``：Kruskal 应力，图距离与屏幕距离的失配程度，越低越好；
* ``neighborhood_preservation``：布局近邻与图上近邻的重合率，越高越好；
* ``crossings_per_1k_pairs``：每千对边的交叉数（抽样估计），越低越清晰。

⚠️ 单看交叉数会被"优化"而非"改善"（把节点挤到角落也能减少交叉），
所以必须同时看 stress / 邻域保持这类**忠实度**指标。

## 稳定性（P1.4）

同一张图重复渲染必须长得一样，否则用户会以为数据变了。这里有两条独立措施：

1. **顺序无关**：布局前把节点按 id 规范化排序（:func:`_canonical_order`）。
   力导向对初始条件敏感，而节点数组顺序会随上游变化（BM25 并列、SQLite 执行
   计划、MMR 的 tie-break）。实测把 12 个节点**倒序**再画，位移中位数 0.32–0.46
   （画布对角线归一）—— 只排序就能把它压到 0；
2. **增量布局**：接受上一次的 :class:`viz.stability.LayoutSnapshot` 当种子
   （``layout="incremental"``），只做少量低温柔化，新增节点落在邻居质心。
   ``limit`` 从 12 改到 13 的漂移从 0.32 降到 < 0.05。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from viz.bundling import DEFAULT_BUNDLE_SEGMENTS, BundledEdges, bundle_edges
from viz.config import get_config
from viz.quality import (
    DEFAULT_THRESHOLDS,
    GateStatus,
    QualityReport,
    QualityThresholds,
    assess,
    plan_degradation,
)
from viz.salience import assign_salience, conservation
from viz.spec import ChartType, RenderMode, VizSpec
from viz.stability import (
    DEFAULT_CANVAS,
    DEFAULT_DRIFT_BUDGET,
    DriftReport,
    LayoutSnapshot,
    drift_stats,
    measure_drift,
)

__all__ = [
    "LayoutMode",
    "LayoutResult",
    "LayoutTrace",
    "NetworkEdge",
    "NetworkNode",
    "build_network_spec",
    "coerce_edges",
    "coerce_nodes",
    "layout_network",
]

#: 初始温度（单位坐标系，节点大致落在 [-1, 1]）：单步最大位移。
_INITIAL_TEMPERATURE = 0.2
#: 增量布局的温度。约等于"像素级微调"：种子已经收敛，只需要消化新增节点的扰动。
#: 取 0.03 而不是 0.2（全新布局的量级），否则一次增量就等于重排。
_INCREMENTAL_TEMPERATURE = 0.03
#: 增量布局的迭代上限。48 轮是扫出来的折中点（24/48/80/120 × 温度两档，见文档
#: §7.8）：24 轮时 pathway 的 stress 0.36 明显高于全新布局的 0.25（老位置没来得及
#: 消化新节点带来的图距离变化）；48 轮压到 0.22，而漂移仍有 0.02 的富余。
_INCREMENTAL_MAX_ITERATIONS = 48
#: 上一次布局覆盖不到这个比例的节点时，老老实实重建 —— 一半新一半旧的种子
#: 既不稳也不准，见 `LayoutSnapshot.coverage`。
_INCREMENTAL_MIN_COVERAGE = 0.5
#: 增量种子里"新节点不许贴着老节点"的最小间距（单位坐标）。0.12 对应画布上
#: 约 52px，与成图后的防重叠阈值同量级；定得太小会被防重叠推开，太大则新节点
#: 的边被拉长、应力反而上升。
_MIN_SEED_SEPARATION = 0.12
#: 节点数超过该值时，斥力改为"对固定抽样集求和"的近似（O(n·s) 而不是 O(n²)）。
_REPULSION_EXACT_LIMIT = 700
_REPULSION_SAMPLE = 256
#: auto 模式下是否再算一次力导向做对比（超过该节点数则只算一次，控制延迟）。
_AUTO_GATE_LIMIT = 200
#: 重排候选的迭代倍率：力导向"没收敛"是最常见的应力来源，加迭代是最便宜的一试。
_REPAIR_ITERATION_FACTOR = 1.6
#: 重排择优的最小改善幅度。低于它就不换 —— 换一次布局要重算几百轮，
#: 而 severity 差 0.01 在画面上根本看不出来，还会让同一请求的结果不稳定。
_REPAIR_MARGIN = 0.05
#: 迭代数的合法区间（与 `RenderNetworkParams` / network 路由的 10–500 保持一致）。
_MIN_ITERATIONS = 10
_MAX_ITERATIONS = 500


class LayoutMode(str, Enum):
    """布局策略。

    * ``auto``：有上一次布局就用增量，否则有坐标用种子、没坐标跑力导向；
    * ``seed``：强制用坐标种子（缺坐标时回退力导向）；
    * ``force``：忽略坐标，从头跑力导向；
    * ``incremental``：用上一次布局当种子做少量低温迭代（需要 ``prior``）。
    """

    AUTO = "auto"
    SEED = "seed"
    FORCE = "force"
    INCREMENTAL = "incremental"


@dataclass(frozen=True, slots=True)
class NetworkNode:
    """布局用的最小节点。

    ``score`` 是**相关性**（检索分数 / BM25 / 任意可比的显著度），不是布局参数：
    它只影响视觉编码（尺寸/透明度/层序/标签名额），不影响位置。没有分数时图
    完全按旧行为（度数）绘制，见 :func:`viz.salience.assign_salience` 的说明。
    """

    id: str
    label: str
    kind: str = "gene"
    x: float | None = None
    y: float | None = None
    score: float | None = None


@dataclass(frozen=True, slots=True)
class NetworkEdge:
    """布局用的最小边。``source`` / ``target`` 必须是节点 ``id``。

    ``weight`` 是**聚合视图**的原始边数（社区超边），普通边为 ``None``。
    它只进 ``data["edges"]`` 供前端做线宽分档，不参与布局 —— 布局只看拓扑，
    "这条线代表 12 条还是 1 条原始边"不影响节点该摆在哪。
    """

    source: str
    target: str
    relation: str | None = None
    subtype: str | None = None
    weight: float | None = None


@dataclass(frozen=True, slots=True)
class LayoutResult:
    """布局结果：像素坐标 + 质量指标 + 实际用了多少轮迭代。

    ``unit_positions`` 是 ``_fit_canvas`` **之前**的归一化坐标。它单独存一份，是因为
    像素坐标的缩放系数依赖本次节点集的包围盒：拿像素坐标当下一次的种子，画布或
    节点集一变就整体错位（P1.4 踩过的坑）。
    """

    positions: dict[str, tuple[float, float]]
    metrics: dict[str, float | int]
    seeded: bool
    iterations: int
    warnings: tuple[str, ...] = ()
    unit_positions: dict[str, tuple[float, float]] = field(default_factory=dict)
    #: 是否走了增量布局（用上一次布局当种子）。
    incremental: bool = False
    #: 上一次布局里能对上的节点数（0 表示全新布局）。
    prior_matched: int = 0
    #: 与上一次布局的漂移；全新布局时为 ``None``（"没有可比对象"≠"没动"）。
    drift: DriftReport | None = None


@dataclass(slots=True)
class LayoutTrace:
    """出参：把最终布局（含归一化坐标）交回调用方，供下一次做增量种子。

    ``build_network_spec`` 是纯函数式的（输入 → VizSpec），但稳定性需要"记住上一次"，
    这属于调用方的状态。与其把 12 个坐标塞进 ``stats`` 污染 API，不如让调用方传一个
    对象进来接——职责清楚，也不会让不需要增量的调用方多出参数。
    """

    #: 最终布局；被降级为条形图时为 ``None``（条形图没有"位置"可复用）。
    snapshot: LayoutSnapshot | None = None
    #: 最终用的布局模式，便于调用方观测"质量门是否把我换回了重建"。
    used: LayoutMode | None = None


# --------------------------------------------------------------------------- #
# 输入归一化：同时接受 dict（LLM / 前端）与 Pydantic 模型（PathwayNodeSchema）
# --------------------------------------------------------------------------- #
def _field(raw: Any, name: str) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(name)
    return getattr(raw, name, None)


def coerce_nodes(raw_nodes: Sequence[Any]) -> list[NetworkNode]:
    """把 dict / ORM-Schema 归一成 :class:`NetworkNode`。"""
    nodes: list[NetworkNode] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_nodes):
        # ⚠️ 必须优先取 `entry_id`：`PathwayNodeSchema.id` 是**数据库主键**，
        # 而边的 `src_entry`/`dst_entry` 引用的是 `entry_id`。若先取 `id`，
        # 节点 key 与边引用不同域，所有边都会被当成悬空边丢掉（实测踩过）。
        raw_id = _field(raw, "entry_id")
        if raw_id is None:
            raw_id = _field(raw, "id")
        if raw_id is None or not str(raw_id).strip():
            raise ValueError(f"第 {index} 个节点缺少 id（或 entry_id）")
        node_id = str(raw_id)

        label = _field(raw, "label")
        if label is None:
            label = _field(raw, "name")
        if label is None or not str(label).strip():
            label = node_id

        kind = _field(raw, "kind")
        if kind is None:
            kind = _field(raw, "node_type")
        kind = str(kind or "gene").lower()

        x = _field(raw, "x")
        y = _field(raw, "y")
        # 坐标必须成对出现；只有一半时按"没有坐标"处理，避免半张图被拉歪。
        if x is None or y is None:
            x_value: float | None = None
            y_value: float | None = None
        else:
            x_value = float(x)
            y_value = float(y)

        # 相关性必须是有限实数。`float("nan")` 会一路传进尺寸/透明度，
        # 而 NaN 参与比较恒为 False —— 排序不报错、图却静默错位，这类问题
        # 比崩溃难查得多，所以在入口就拒掉。
        raw_score = _field(raw, "score")
        if raw_score is None:
            score_value: float | None = None
        else:
            try:
                score_value = float(raw_score)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"第 {index} 个节点的 score 不是数值：{raw_score!r}") from exc
            if not math.isfinite(score_value):
                raise ValueError(f"第 {index} 个节点的 score 不是有限值：{raw_score!r}")

        if node_id in seen:
            raise ValueError(f"节点 id 重复：{node_id!r}")
        seen.add(node_id)
        nodes.append(
            NetworkNode(
                id=node_id,
                label=str(label),
                kind=kind,
                x=x_value,
                y=y_value,
                score=score_value,
            )
        )
    return nodes


def coerce_edges(raw_edges: Sequence[Any]) -> list[NetworkEdge]:
    """把 dict / ORM-Schema 归一成 :class:`NetworkEdge`。

    兼容两套字段名：``source``/``target``（前端与 LLM）与
    ``src_entry``/``dst_entry``（``PathwayEdgeSchema``）。
    """
    edges: list[NetworkEdge] = []
    for index, raw in enumerate(raw_edges):
        source = _field(raw, "source")
        if source is None:
            source = _field(raw, "src_entry")
        target = _field(raw, "target")
        if target is None:
            target = _field(raw, "dst_entry")
        if source is None or target is None:
            raise ValueError(f"第 {index} 条边缺少 source/target（或 src_entry/dst_entry）")

        relation = _field(raw, "relation")
        if relation is None:
            relation = _field(raw, "rel_type")
        subtype = _field(raw, "subtype")
        raw_weight = _field(raw, "weight")
        weight: float | None = None
        if raw_weight is not None:
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"第 {index} 条边的 weight 不是数字：{raw_weight!r}") from exc

        edges.append(
            NetworkEdge(
                source=str(source),
                target=str(target),
                relation=str(relation) if relation is not None else None,
                subtype=str(subtype) if subtype is not None else None,
                weight=weight,
            )
        )
    return edges


# --------------------------------------------------------------------------- #
# 布局
# --------------------------------------------------------------------------- #
def layout_network(
    nodes: Sequence[NetworkNode],
    edges: Sequence[NetworkEdge],
    *,
    layout: LayoutMode | str = LayoutMode.AUTO,
    iterations: int = 120,
    width: float = DEFAULT_CANVAS[0],
    height: float = DEFAULT_CANVAS[1],
    padding: float = 44.0,
    zero_edge_hint: str | None = None,
    prior: LayoutSnapshot | None = None,
) -> LayoutResult:
    """计算网络布局，返回像素坐标与质量指标。

    ``layout`` 四种取值：

    * ``auto``（默认）：有 ``prior`` 走增量；否则有足够坐标就用种子 + 少量重叠
      松弛，没坐标跑力导向；
    * ``seed``：强制使用坐标种子（缺坐标时回退力导向）；
    * ``force``：忽略坐标，从头跑力导向；
    * ``incremental``：用 ``prior`` 当种子做低温微调（没有 ``prior`` 时回退力导向）。

    ``zero_edge_hint``：0 条边时给用户的解释。默认值是"KGML 只解析了
    ``<relation>``"，但同一套布局也服务于**通路相似度图**（0 边意味着没有共享
    基因）。解释错的原因比不解释更糟，所以由调用方传入。
    """
    try:
        mode = LayoutMode(layout)
    except ValueError as exc:
        raise ValueError(
            f"未知布局模式 {layout!r}，可选 auto / seed / force / incremental"
        ) from exc
    if not nodes:
        raise ValueError("网络图至少需要 1 个节点")
    if iterations < 0:
        raise ValueError("iterations 不能为负")

    warnings: list[str] = []
    # 顺序规范化必须放在最前面：下面每一步（螺旋初始化、斥力求和、抽样度量）
    # 都以数组下标为索引，输入顺序一变，结果就变。见 `_canonical_order`。
    ordered = _canonical_order(nodes)
    index = {node.id: position for position, node in enumerate(ordered)}
    links = _valid_links(edges, index)

    if mode is LayoutMode.AUTO and prior is not None:
        mode = LayoutMode.INCREMENTAL
    incremental = mode is LayoutMode.INCREMENTAL
    matched = sum(1 for node in ordered if node.id in prior.unit) if prior is not None else 0
    if incremental and prior is None:
        warnings.append("请求了增量布局但没有上一次布局可用，已回退为力导向。")
        mode = LayoutMode.FORCE
        incremental = False
    if incremental and prior is not None:
        coverage = prior.coverage([node.id for node in ordered])
        if coverage < _INCREMENTAL_MIN_COVERAGE:
            warnings.append(
                f"上一次布局只覆盖 {coverage:.0%} 的节点（低于 "
                f"{_INCREMENTAL_MIN_COVERAGE:.0%}），增量失去意义，已重新布局。"
            )
            mode = LayoutMode.FORCE
            incremental = False

    pos, seeded = _initial_positions(ordered, mode, prior=prior)
    if mode is LayoutMode.SEED and not seeded:
        warnings.append("请求了 seed 布局，但节点缺少完整坐标，已回退为力导向布局。")

    effective = 0
    #: 归位到主图旁的碎片分量数。种子布局（官方坐标）不归位，保持 0。
    packed_satellites = 0
    if mode is LayoutMode.INCREMENTAL:
        # 低温 + 少迭代：种子已经收敛，只需要消化"新增/消失节点"的扰动。
        effective = min(iterations, _INCREMENTAL_MAX_ITERATIONS)
        pos = _run_force(
            pos,
            links,
            effective,
            temperature=_INCREMENTAL_TEMPERATURE,
            # 增量布局**不做结尾归一化**：那会按新的极值重新缩放，把"加了一个
            # 偏外节点"放大成整体缩放漂移，正好抵消增量的意义。
            normalize_at_end=False,
        )
    elif mode is LayoutMode.FORCE or not seeded:
        effective = max(iterations, 20)
        pos = _run_force(pos, links, effective)
    else:
        # 种子布局只做"防重叠"，不动拓扑结构；auto 下迭代数封顶 30。
        effective = min(iterations, 30)
        pos = _relieve_overlaps(pos, min_distance=0.11, iterations=effective)

    unit_positions = {
        ordered[i].id: (float(pos[i, 0]), float(pos[i, 1])) for i in range(len(ordered))
    }
    pos = _fit_canvas(pos, width=width, height=height, padding=padding)
    # 碎片归位放在 fit **之后**，并且所有「非官方坐标」的布局都要执行 ——
    # 包括增量。原因：归位后的位置不是力平衡态，如果只在首次力导向后归位，
    # 下一次增量迭代的斥力会立刻把碎片推回去，用户看到的是「刷新一下图就跳」
    # （实测检索图 3 节点场景 drift 0.2096，超出 0.15 预算）。
    # 两次都按同一规则归位，位置才稳定。种子布局（KGML 官方坐标）必须保真，跳过。
    if not seeded:
        pos, packed_satellites = _pack_satellites(pos, links, len(ordered))
    # ⚠️ 这次"防重叠"必须带画布边界：`_fit_canvas` 只保证**缩放后**落在内框里，
    # 之后再按 52px 推开过近的节点，没有任何机制阻止它们被推出画布。实测 400 节点
    # 随机图有 24 个节点落到 y ∈ [-62, 698]（画布 640），前端表现为节点被裁掉。
    pos = _relieve_overlaps(
        pos,
        min_distance=min(52.0, padding * 1.2),
        iterations=12,
        bounds=(padding, padding, width - padding, height - padding),
    )

    metrics = _layout_metrics(pos, links, len(ordered))
    warnings.extend(
        _quality_warnings(
            metrics,
            len(ordered),
            len(links),
            zero_edge_hint,
            packed_satellites=packed_satellites,
        )
    )

    positions = {ordered[i].id: (float(pos[i, 0]), float(pos[i, 1])) for i in range(len(ordered))}
    drift = None
    if incremental and prior is not None:
        drift = measure_drift(prior.pixels, positions, width=width, height=height)
        if drift is not None and not drift.within_budget:
            warnings.append(
                f"增量布局的位移仍达 {drift.cost:.2f}（预算 {DEFAULT_DRIFT_BUDGET:.2f}，"
                f"p90 {drift.worst:.2f}）；节点集变化较大时会这样，不是故障。"
            )
    return LayoutResult(
        positions=positions,
        metrics=metrics,
        seeded=seeded,
        iterations=effective,
        warnings=tuple(warnings),
        unit_positions=unit_positions,
        incremental=incremental,
        prior_matched=matched if incremental else 0,
        drift=drift,
    )


def _canonical_order(nodes: Sequence[NetworkNode]) -> list[NetworkNode]:
    """按 id 排序，让布局与**输入顺序**无关。

    力导向对初始条件敏感：黄金角螺旋按数组下标铺点，倒个序就等于换了初始条件，
    收敛到另一个局部最优。实测同样 12 个节点倒序输入，位移中位数 0.32–0.46
    （画布对角线归一）—— 用户只是换了检索词的排序方式，图却完全认不出。

    排序键只用 id（内容），不用分数：分数并列时上游的顺序本来就不稳定，拿它当
    排序键等于把不稳定传下来。id 是主键，唯一且稳定。
    """
    return sorted(nodes, key=lambda node: node.id)


def _valid_links(edges: Sequence[NetworkEdge], index: Mapping[str, int]) -> list[tuple[int, int]]:
    """过滤掉悬空边与自环（自环在散点图里画不出意义）。"""
    links: list[tuple[int, int]] = []
    for edge in edges:
        if edge.source == edge.target:
            continue
        source = index.get(edge.source)
        target = index.get(edge.target)
        if source is None or target is None:
            continue
        links.append((source, target))
    return links


def _initial_positions(
    nodes: Sequence[NetworkNode],
    layout: LayoutMode,
    *,
    prior: LayoutSnapshot | None = None,
    links: Sequence[tuple[int, int]] = (),
) -> tuple[np.ndarray, bool]:
    """返回 (位置数组, 是否使用了坐标种子)。"""
    count = len(nodes)
    pos = np.zeros((count, 2), dtype=float)

    if layout is LayoutMode.INCREMENTAL and prior is not None and prior.unit:
        # 增量种子：老节点原地不动，新节点落在**邻居质心**上。质心插值而不是
        # "放在画布中心"，是因为中心会让所有新节点挤成一团，再被斥力炸开 ——
        # 那正好是我们要避免的全局重排。
        known = [i for i, node in enumerate(nodes) if node.id in prior.unit]
        for i in known:
            pos[i] = prior.unit[nodes[i].id]
        missing = [i for i in range(count) if i not in set(known)]
        if missing:
            _place_by_neighbor_centroid(pos, missing, links, known)
        return pos, False

    coords = [(node.x, node.y) for node in nodes]
    available = [i for i, (x, y) in enumerate(coords) if x is not None and y is not None]

    # 少于一半的节点有坐标时不值得当种子（半张种子半张随机只会更乱）。
    # 至少要有 2 个已知坐标才谈得上"布局"；2 节点图则要求两个都有。
    usable = layout is not LayoutMode.FORCE and len(available) >= max(2, (count + 1) // 2)
    if usable:
        for i in available:
            x, y = coords[i]
            assert x is not None and y is not None
            # 先保持 KEGG 原样（y 向下）；坐标系只翻转一次，见 _fit_canvas。
            pos[i] = (x, y)
        known_seed = set(available)
        missing = [i for i in range(count) if i not in known_seed]
        if missing:
            _place_on_circle(pos, missing, pos[available])
        _normalize(pos)
        return pos, True

    # 黄金角螺旋：确定性初始化（同样输入永远得到同样布局，便于快照与回归）。
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(count):
        radius = math.sqrt((i + 0.5) / count)
        angle = i * golden_angle
        pos[i] = (radius * math.cos(angle), radius * math.sin(angle))
    return pos, False


def _place_by_neighbor_centroid(
    pos: np.ndarray,
    missing: Sequence[int],
    links: Sequence[tuple[int, int]],
    known: Sequence[int],
) -> None:
    """把新增节点放到"已知邻居的质心"附近（就地修改）。

    **质心只是起点，不能直接落上去**。两种常见翻车：

    1. 新节点只有一个邻居时，质心就是邻居本身 —— 两点重合，随后的 52px 防重叠
       会把邻居连同它自己一起推开，整块结构被搅乱（实测 pathway 的 stress
       从 0.25 涨到 0.36）；
    2. 两个邻居彼此相邻时，质心落在**边的中点**上，画出来像"节点卡在边中间"，
       读者会以为它是那条边的属性。

    所以质心之后要沿"背离全图中心"的方向退开，直到与任何已知节点的距离不小于
    ``_MIN_SEED_SEPARATION``。方向取背离中心而不是随机角度：新节点向外长，既有
    结构基本不动 —— 这正是增量布局想要的。
    """
    known_set = set(known)
    neighbors: dict[int, list[int]] = {i: [] for i in missing}
    for source, target in links:
        if source in neighbors and target in known_set:
            neighbors[source].append(target)
        if target in neighbors and source in known_set:
            neighbors[target].append(source)

    if known:
        known_pos = pos[list(known)]
        center = known_pos.mean(axis=0)
        extent = float(np.abs(known_pos - center).max()) or 0.5
    else:  # pragma: no cover - 调用方已保证至少一半节点在 prior 里
        known_pos = np.zeros((0, 2))
        center = np.zeros(2)
        extent = 0.5

    orphans: list[int] = []
    for order, i in enumerate(sorted(missing)):
        if neighbors[i]:
            anchor = pos[neighbors[i]].mean(axis=0)
            # 角度按下标排，保证同样的输入得到同样的落点（确定性优先）。
            pos[i] = _push_outward(
                anchor,
                known_pos if known else None,
                center,
                angle_hint=2.0 * math.pi * order / max(len(missing), 1),
                extent=extent,
            )
        else:
            orphans.append(i)
    for order, i in enumerate(orphans):
        angle = 2.0 * math.pi * order / max(len(orphans), 1)
        pos[i] = (
            center[0] + extent * 1.05 * math.cos(angle),
            center[1] + extent * 1.05 * math.sin(angle),
        )


def _push_outward(
    anchor: np.ndarray,
    known_pos: np.ndarray | None,
    center: np.ndarray,
    *,
    angle_hint: float,
    extent: float,
) -> np.ndarray:
    """从 ``anchor`` 沿背离中心的方向退开，直到与已知节点都不重叠。"""
    direction = anchor - center
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        # 锚点正好在中心（例如唯一的邻居就是中心点）：用确定性的角度兜底。
        direction = np.array([math.cos(angle_hint), math.sin(angle_hint)])
    else:
        direction = direction / norm

    if known_pos is None or len(known_pos) == 0:  # pragma: no cover
        return anchor
    if float(np.min(np.linalg.norm(known_pos - anchor, axis=1))) >= _MIN_SEED_SEPARATION:
        return anchor

    # 步长取分离阈值的 1.2 倍，最多退 12 步（≈ 0.14 个单位，远小于画布）。
    for step in range(1, 13):
        candidate = anchor + direction * (_MIN_SEED_SEPARATION * 1.2 * step)
        if float(np.min(np.linalg.norm(known_pos - candidate, axis=1))) >= _MIN_SEED_SEPARATION:
            return candidate
    return anchor + direction * (extent * 0.25)


def _place_on_circle(pos: np.ndarray, targets: Sequence[int], known: np.ndarray) -> None:
    """把缺坐标的节点放在已知节点包围盒外的圆周上。"""
    center = known.mean(axis=0)
    radius = float(np.abs(known - center).max()) + 0.35
    for order, i in enumerate(targets):
        angle = 2.0 * math.pi * order / max(len(targets), 1)
        pos[i] = (center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle))


def _normalize(pos: np.ndarray) -> None:
    """平移到原点并缩放到单位盒（就地修改）。"""
    pos -= pos.mean(axis=0)
    scale = float(np.abs(pos).max())
    if scale > 1e-9:
        pos /= scale


def _run_force(
    pos: np.ndarray,
    links: Sequence[tuple[int, int]],
    iterations: int,
    *,
    temperature: float = _INITIAL_TEMPERATURE,
    normalize_at_end: bool = True,
) -> np.ndarray:
    """Fruchterman–Reingold 力导向迭代。

    选 FR 而不是 FA2 的原因：FA2 的斥力是 ``1/d``、引力是 ``d``，平衡距离由
    常数之比决定，换一个图规模就要重调参；FR 的理想边长 ``k = sqrt(area/n)``
    随节点数自适应，同一套参数在稠密网格与稀疏星形上都能收敛。

    关键点：**只在每 10 轮做一次整体归一化**。每步都归一化会与斥力形成拉锯
    （斥力刚把节点推开、归一化又压回去），实测会让 7×7 网格的 stress 停在
    0.58 而不是 0.1 量级。

    ``temperature`` 决定"能动多远"：全新布局用 0.2（单位坐标系），增量布局用
    0.02 —— 种子已经收敛，温度过高会把微调变成重排，稳定性收益归零。

    ``normalize_at_end=False`` 用于增量：结尾归一化会按新的极值重新缩放，把
    "加了一个偏外的节点"放大成整体缩放，正好抵消增量的意义。
    """
    pos = pos.copy()
    count = len(pos)
    ideal = math.sqrt(4.0 / max(count, 1))
    cooling = temperature / max(iterations, 1)

    for step_index in range(iterations):
        displacement = _repulsion(pos, ideal)

        if links:
            sources = np.array([source for source, _ in links])
            targets = np.array([target for _, target in links])
            delta = pos[sources] - pos[targets]
            distance = np.sqrt((delta * delta).sum(axis=1, keepdims=True)) + 1e-9
            # 引力：d²/k，方向指向对方。
            attraction = (delta / distance) * (distance * distance / ideal)
            _accumulate(displacement, sources, -attraction)
            _accumulate(displacement, targets, attraction)

        length = np.sqrt((displacement * displacement).sum(axis=1, keepdims=True)) + 1e-12
        displacement = displacement / length * np.minimum(length, temperature)
        pos += displacement
        temperature = max(temperature - cooling, 1e-4)

        # 周期性归一化：既防止不连通分量被斥力推到无穷远，又避免每步拉锯。
        if (step_index + 1) % 10 == 0:
            _normalize(pos)

    if normalize_at_end:
        _normalize(pos)
    # 极少数节点可能因对称性重合，加一点确定性抖动帮助后续松弛。
    pos += np.random.default_rng(0).normal(scale=1e-6, size=pos.shape)
    return pos


#: 「碎片分量」的规模上限：绝对 3 个节点，或总节点数的 2%（取大者）。
#:
#: 为什么要有上限：两个规模相当的分量（各 500 节点）本该并排展示，硬把它们贴到
#: 一起只会互相压扁。只有「孤立点 / 两三个点的碎片」才是需要归位的噪声。
_SATELLITE_MAX_NODES = 3
_SATELLITE_MAX_RATIO = 0.02


def _pack_satellites(
    pos: np.ndarray,
    links: Sequence[tuple[int, int]],
    count: int,
) -> tuple[np.ndarray, int]:
    """把孤立点与极小的不连通碎片贴到主分量右侧，按规模降序竖排。

    为什么必须做：FR 的斥力是**全局**的，而碎片内部没有边、也就没有引力把它拉
    回来 —— 它停在哪里完全由斥力平衡决定。实测「20 节点链 + 5 节点环」时，环被
    推到主图右缘 20px 处、纵向拉开 220px；孤立点则随机落在主图包围盒内的空白
    处。两者视觉上都是一个「掉队的节点」，读者第一反应是渲染出错，而不是
    「这块和主体不连通」。

    归位后碎片有固定间距、按规模排序，读起来更像一个「图例区」而不是故障。

    **调用时机**：`_fit_canvas` 之后（像素坐标），且只在坐标不是「官方种子」时
    执行。种子布局（KGML 官方坐标）要保真，跳过；力导向与**增量**布局都要归位
    —— 增量也得归位，否则它用上次的坐标当种子、又被斥力推开，用户看到的是
    「刷新一下就跳」（实测检索图 3 节点场景 drift 0.2096，超出 0.15 预算）。

    返回 ``(pos, 归位的碎片分量数)``。后者只用于生成如实的提示文案。
    """
    if count < 2 or not links:
        return pos, 0
    components = _components(_adjacency(count, links))
    if len(components) < 2:
        return pos, 0

    main = max(components, key=len)
    limit = max(_SATELLITE_MAX_NODES, int(round(count * _SATELLITE_MAX_RATIO)))
    satellites = [comp for comp in components if comp is not main and len(comp) <= limit]
    if not satellites:
        return pos, 0

    pos = pos.copy()
    main_xy = pos[main]
    main_left = float(main_xy[:, 0].min())
    main_right = float(main_xy[:, 0].max())
    main_top = float(main_xy[:, 1].max())
    main_bottom = float(main_xy[:, 1].min())
    # 间距以主图尺寸为基准：主图越大碎片离得越远，避免贴在一起像同一块。
    gap = 0.06 * max(main_right - main_left, main_top - main_bottom, 1e-6)

    satellites.sort(key=lambda comp: (-len(comp), comp[0]))
    heights = [
        max(
            float(np.ptp(pos[comp][:, 1])) if len(comp) > 1 else 0.0,
            # 单点高度为 0：若按真实高度堆叠，多个孤立点会全部重合在同一个 y 上。
            gap,
        )
        for comp in satellites
    ]
    total = sum(heights) + gap * (len(satellites) - 1)
    cursor = (main_top + main_bottom) / 2 + total / 2

    for comp, height in zip(satellites, heights, strict=True):
        xs = pos[comp][:, 0]
        ys = pos[comp][:, 1]
        pos[comp] += np.array([main_right + gap - float(xs.min()), cursor - float(ys.max())])
        cursor -= height + gap
    return pos, len(satellites)


def _repulsion(pos: np.ndarray, ideal: float) -> np.ndarray:
    """斥力 ``k²/d``：O(n²) 精确计算；大图退化为对固定抽样集求和。"""
    count = len(pos)
    if count <= _REPULSION_EXACT_LIMIT:
        delta = pos[:, None, :] - pos[None, :, :]
        # np.linalg.norm 对 (n, n, 2) 会走通用 reduce 路径；显式平方和等价且更快。
        distance = np.sqrt((delta * delta).sum(axis=2)) + 1e-9
        np.fill_diagonal(distance, np.inf)
        # ⚠️ 不要合并成 delta * (k²/d²)：单次浮点差虽只有 1e-15，经 120–192 轮
        # 迭代会放大到改变 neighborhood/crossings 的 round 值（实测 40 节点
        # quality_status 从 unresolved 翻成 ok）。等价性优先于这点速度。
        strength = (ideal * ideal) / distance
        return (delta / distance[:, :, None] * strength[:, :, None]).sum(axis=1)

    rng = np.random.default_rng(0)
    sample = rng.choice(count, size=min(_REPULSION_SAMPLE, count), replace=False)
    delta = pos[:, None, :] - pos[sample][None, :, :]
    distance = np.sqrt((delta * delta).sum(axis=2)) + 1e-9
    strength = (ideal * ideal) / distance
    force = (delta / distance[:, :, None] * strength[:, :, None]).sum(axis=1)
    # 抽样只覆盖 s 个节点，按 n/s 放大以保持量级一致。
    return force * (count / len(sample))


def _accumulate(target: np.ndarray, index: np.ndarray, values: np.ndarray) -> None:
    """按索引累加（``np.add.at`` 对重复索引是安全的）。"""
    np.add.at(target, index, values)


def _relieve_overlaps(
    pos: np.ndarray,
    *,
    min_distance: float,
    iterations: int,
    bounds: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """把过近的节点推开，避免标签叠在一起（不改拓扑，只做局部松弛）。

    ``bounds`` 为 ``(x_min, y_min, x_max, y_max)``：给出时每轮推完都夹回框内。
    ⚠️ 这不是可选修饰 —— 在 ``_fit_canvas`` 之后调用时，推挤会把边界节点顶到
    画布外（实测 400 节点图 24 个越界），夹取是唯一能同时保证"不重叠推进"与
    "不出界"的做法。代价是边界处可能仍残留重叠：那个位置的 52px 间距在几何上
    本就不存在解（画布塞不下），只能让它尽量推开。
    """
    pos = pos.copy()
    count = len(pos)
    if count < 2 or iterations <= 0:
        return pos
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        distance = np.linalg.norm(delta, axis=2)
        too_close = (distance < min_distance) & (distance > 1e-9)
        if not too_close.any():
            break
        np.fill_diagonal(too_close, False)
        overlap = np.where(too_close, min_distance - distance, 0.0)
        direction = delta / (distance[:, :, None] + 1e-9)
        pos += (direction * (overlap * 0.5)[:, :, None] * too_close[:, :, None]).sum(axis=1)
        if bounds is not None:
            pos = _clip_to_bounds(pos, bounds)
    return _clip_to_bounds(pos, bounds) if bounds is not None else pos


def _clip_to_bounds(pos: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """把坐标夹进 ``(x_min, y_min, x_max, y_max)``（就地修改并返回同一个数组）。"""
    x_min, y_min, x_max, y_max = bounds
    # 画布过小（padding 挤掉全部可用空间）时保证区间不倒挂，否则 clip 会抛错。
    x_min, x_max = min(x_min, x_max), max(x_min, x_max)
    y_min, y_max = min(y_min, y_max), max(y_min, y_max)
    pos[:, 0] = np.clip(pos[:, 0], x_min, x_max)
    pos[:, 1] = np.clip(pos[:, 1], y_min, y_max)
    return pos


def _fit_canvas(pos: np.ndarray, *, width: float, height: float, padding: float) -> np.ndarray:
    """等比缩放到画布内，并把 y 翻转成**绘图坐标**（y 向上为正）。

    KEGG / 屏幕坐标的 y 向下为正，而 Plotly / matplotlib 的 y 向上为正。
    ⚠️ 只能在这里翻转一次：若在初始种子处也翻一次，两次翻转会互相抵消，
    通路图会上下颠倒（这个 bug 在演示页里一眼可见）。
    """
    pos = pos.copy()
    span = pos.max(axis=0) - pos.min(axis=0)
    usable_w = max(width - 2 * padding, 1.0)
    usable_h = max(height - 2 * padding, 1.0)
    scale = min(
        usable_w / span[0] if span[0] > 1e-9 else usable_w,
        usable_h / span[1] if span[1] > 1e-9 else usable_h,
    )
    pos *= scale
    pos -= pos.mean(axis=0)
    pos += np.array([width / 2.0, height / 2.0])
    pos[:, 1] = height - pos[:, 1]
    return pos


# --------------------------------------------------------------------------- #
# 质量度量
# --------------------------------------------------------------------------- #
def _adjacency(count: int, links: Sequence[tuple[int, int]]) -> list[set[int]]:
    adjacency = [set() for _ in range(count)]
    for source, target in links:
        adjacency[source].add(target)
        adjacency[target].add(source)
    return adjacency


def _bfs(adjacency: Sequence[set[int]], source: int) -> dict[int, int]:
    distances = {source: 0}
    frontier = [source]
    while frontier:
        current = frontier.pop(0)
        for neighbor in adjacency[current]:
            if neighbor not in distances:
                distances[neighbor] = distances[current] + 1
                frontier.append(neighbor)
    return distances


def _layout_metrics(
    pos: np.ndarray, links: Sequence[tuple[int, int]], count: int
) -> dict[str, float | int]:
    """计算 stress / 邻域保持 / 交叉密度 / 连通分量。

    ⚠️ 必须**按连通分量分别算 stress 再做加权平均**。不同分量在平面上相距
    多远是任意的（斥力会把它们推开），把它们混在一起算会让"分量多"直接变成
    "应力高"，而那不是布局算法的问题，是图本身就不连通。
    """
    adjacency = _adjacency(count, links)
    components = _components(adjacency)
    rng = np.random.default_rng(0)

    # 一次性算出全部点对距离：原实现在 BFS 双重循环里逐对调 np.linalg.norm，
    # 150 节点要调 1.1 万次（修复候选再一遍），实测占渲染 ~0.4s。
    # 对二维数组 add.reduce 与 sum 的加法顺序一致，数值等价。
    delta = pos[:, None, :] - pos[None, :, :]
    screen_distances = np.sqrt((delta * delta).sum(axis=2))

    stress_total = 0.0
    stress_weight = 0.0
    #: 真正参与应力计算的节点数。见返回值里的 stress_coverage。
    measured_nodes = 0

    for component in components:
        if len(component) < 3:
            continue
        measured_nodes += len(component)
        graph_dist: list[float] = []
        screen_dist: list[float] = []
        for source in component:
            distances = _bfs(adjacency, source)
            for target, hops in distances.items():
                if target <= source or hops == 0:
                    continue
                graph_dist.append(float(hops))
                screen_dist.append(float(screen_distances[source, target]))
        if not graph_dist:
            continue
        g = np.array(graph_dist)
        d = np.array(screen_dist)
        optimum = float((d * g).sum() / max((g * g).sum(), 1e-12))
        stress = float(np.sqrt(((d - optimum * g) ** 2).sum() / max((d * d).sum(), 1e-12)))
        stress_total += stress * len(graph_dist)
        stress_weight += len(graph_dist)

    sampled = [node for component in components for node in component]
    if len(sampled) > 40:
        sampled = sorted(rng.choice(sampled, size=40, replace=False).tolist())
    preservation = _neighborhood_preservation(
        pos, adjacency, sampled, k=5, screen_distances=screen_distances
    )

    return {
        "stress": round(stress_total / stress_weight, 4) if stress_weight else 0.0,
        # ⚠️ 必须与 stress 一起回传。Kruskal 应力只在连通分量内部有定义，本函数
        # 对 len(component) < 3 的分量直接跳过，于是"12 个孤点"的 stress 是 0.0
        # —— 看起来完美，实际一个距离对都没算。没有这个字段，质量门就会把
        # "没测量"读成"达标"。
        "stress_coverage": round(measured_nodes / count, 4) if count else 0.0,
        "neighborhood_preservation": round(preservation, 4),
        "crossings_per_1k_pairs": round(_crossing_density(pos, links), 3),
        "components": len(components),
    }


def _neighborhood_preservation(
    pos: np.ndarray,
    adjacency: Sequence[set[int]],
    sources: Sequence[int],
    k: int,
    *,
    screen_distances: np.ndarray | None = None,
) -> float:
    """布局近邻集合与图上 BFS 近邻集合的平均重合率。

    每个节点的 ``k`` 取 ``min(k, 度数)``：度为 1 的节点只要求"它唯一的邻居"
    在空间上最近，而不是硬拿 5 个近邻去比对 —— 后者对稀疏图必然偏低，
    会掩盖真实的可读性差异。
    """
    count = len(pos)
    if count < 2:
        return 1.0
    overlaps: list[float] = []
    for source in sources:
        distances = _bfs(adjacency, source)
        graph_neighbors = [
            i for i, _ in sorted(distances.items(), key=lambda item: item[1]) if i != source
        ]
        if not graph_neighbors:
            continue
        limit = min(k, len(graph_neighbors))

        # 传入预计算距离矩阵时直接 argsort；独立调用（测试）仍可只传 pos。
        # ⚠️ 参数名不能叫 distances —— 上面的 BFS 局部变量同名，会被覆盖成
        # 跳数字典（实测这让 preservation 从 0.88 掉到 0.06）。
        if screen_distances is not None:
            order = np.argsort(screen_distances[source], kind="stable").tolist()
        else:
            order = sorted(range(count), key=lambda i: float(np.linalg.norm(pos[source] - pos[i])))
        # ⚠️ 候选必须限制在**同一连通分量**内。BFS 只能到达本分量，而空间最近邻
        # 可以来自任何分量 —— 两边口径不一致时，另一个分量只要被摆得近一点，
        # 就会挤进 layout_neighbors 把重合率打到 0（实测「4 节点 / 2 分量」的
        # 蝴蝶结图：碎片归位后 preservation 从 1.0 掉到 0.0，质量门因此误判
        # 力导向不如种子）。分量之间本来就没有边，跨分量比较没有语义。
        # `distances` 的键恰好就是该分量可达的全部节点，不用另算一次 BFS。
        reachable = set(distances)
        reachable.add(source)
        layout_neighbors = [i for i in order if i != source and i in reachable][:limit]

        overlaps.append(len(set(layout_neighbors) & set(graph_neighbors[:limit])) / limit)
    return float(sum(overlaps) / len(overlaps)) if overlaps else 0.0


def _crossing_density(pos: np.ndarray, links: Sequence[tuple[int, int]]) -> float:
    """抽样估计"每千对边"的交叉数。

    ⚠️ 这是批量向量化实现，语义必须与逐对的 :func:`_segments_cross` 完全一致：
    严格相交（端点相接不算）、共享端点的边对不参与统计、抽样按固定种子且排序。
    实测 250 条边时 Python 双层循环要 0.5s，向量化后 < 10ms —— 质量门每层
    会算两遍（初始 + 修复候选），这是 150 节点渲染超标的主因之一。
    """
    if len(links) < 2:
        return 0.0
    rng = np.random.default_rng(0)
    sample = list(range(len(links)))
    if len(sample) > 250:
        sample = sorted(rng.choice(len(sample), size=250, replace=False).tolist())
    if len(sample) < 2:
        return 0.0

    a = np.array([links[index][0] for index in sample], dtype=np.int64)
    b = np.array([links[index][1] for index in sample], dtype=np.int64)
    first = pos[a]  # (m, 2)
    second = pos[b]

    # orient(A, B, C) = (B-A) × (C-A)。四维批量：
    #   d1[i,j] = orient(first_i, second_i, first_j)
    #   d2[i,j] = orient(first_i, second_i, second_j)
    #   d3[i,j] = orient(first_j, second_j, first_i) = d1[j,i]
    #   d4[i,j] = orient(first_j, second_j, second_i) = d2[j,i]
    # 反对称来自叉积换序，因此只需算两次再转置。
    def oriented(start: np.ndarray, end: np.ndarray, target: np.ndarray) -> np.ndarray:
        return (end[:, None, 0] - start[:, None, 0]) * (target[None, :, 1] - start[:, None, 1]) - (
            end[:, None, 1] - start[:, None, 1]
        ) * (target[None, :, 0] - start[:, None, 0])

    d1 = oriented(first, second, first)
    d2 = oriented(first, second, second)
    crossing = (d1 * d2 < 0) & (d1.T * d2.T < 0)

    # 原实现用 len({a, b, c, d}) < 4 排除共享端点；等价为四个端点两两相等的 OR。
    shared = (
        (a[:, None] == a[None, :])
        | (a[:, None] == b[None, :])
        | (b[:, None] == a[None, :])
        | (b[:, None] == b[None, :])
    )
    upper = np.triu_indices(len(sample), k=1)  # 只看 j > i，且自然排除对角线
    eligible = ~shared[upper]
    pairs = int(eligible.sum())
    if pairs == 0:
        return 0.0
    crossings = int((crossing[upper] & eligible).sum())
    return crossings / pairs * 1000.0


def _segments_cross(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    """严格相交（端点相接不算交叉，那些是共享节点）。

    保留给单对判定与对照测试；热路径 :func:`_crossing_density` 已改用批量实现，
    两者语义必须一致（``test_crossing_density_matches_pairwise_reference`` 钉住）。
    """

    def orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    d1 = orient(p1, p2, p3)
    d2 = orient(p1, p2, p4)
    d3 = orient(p3, p4, p1)
    d4 = orient(p3, p4, p2)
    return d1 * d2 < 0 and d3 * d4 < 0


def _components(adjacency: Sequence[set[int]]) -> list[list[int]]:
    """返回全部连通分量（含孤立节点，每个孤立点自成一个分量）。"""
    seen: set[int] = set()
    components: list[list[int]] = []
    for start in range(len(adjacency)):
        if start in seen:
            continue
        seen.add(start)
        stack = [start]
        component: list[int] = []
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(component)
    return components


#: 0 边时的默认解释（KGML 拓扑图场景）。
_DEFAULT_ZERO_EDGE_HINT = (
    "该通路没有任何关系边 —— KGML 里代谢通路的底物/产物关系在 "
    "`<reaction>` 中，当前只解析了 `<relation>`，所以只能画出孤立节点。"
)


def _quality_warnings(
    metrics: Mapping[str, float | int],
    node_count: int,
    edge_count: int,
    zero_edge_hint: str | None = None,
    *,
    packed_satellites: int = 0,
) -> list[str]:
    """数据形状类提示（不是布局质量判定）。

    ⚠️ 布局质量的阈值判定已收进 :mod:`viz.quality`（单一来源）。本函数只留
    "这张图的形状本身有什么先天限制" —— 0 边、边太密、节点太多。两边都判
    stress 会导致：改一处阈值，另一处的文案还在按旧线说话。
    """
    warnings: list[str] = []
    # 0 边要单独说明，而且必须**提前返回**：孤立节点图上 stress 接近 0、
    # components 等于节点数，那两条警告会淹没真正的原因，让人误以为布局失败。
    if node_count > 1 and edge_count == 0:
        warnings.append(zero_edge_hint or _DEFAULT_ZERO_EDGE_HINT)
        return warnings
    components = int(metrics.get("components", 1))
    if components > 1:
        # 文案必须与真实行为一致：碎片已经被 `_pack_satellites` 排到主图旁边，
        # 再说「会被引力挤到边缘」就是在描述一个已经不存在的现象。
        note = (
            f"其中 {packed_satellites} 个极小碎片已排到主图右侧，它们与主体之间没有边。"
            if packed_satellites
            else "各分量之间没有边，互不约束，会各自聚成一团。"
        )
        warnings.append(f"图含 {components} 个连通分量；{note}")
    if node_count and edge_count > 3 * node_count:
        warnings.append(
            f"边密度较高（E/N={edge_count / node_count:.1f}），交叉不可避免；"
            "建议先按语义过滤边或启用边捆绑。"
        )
    if node_count > _REPULSION_EXACT_LIMIT:
        warnings.append(
            f"节点数 {node_count} 超过 {_REPULSION_EXACT_LIMIT}，斥力已改为抽样近似，布局质量会下降。"
        )
    return warnings


# --------------------------------------------------------------------------- #
# 质量门：择优重排与诚实降级
# --------------------------------------------------------------------------- #
def _repair_layout(
    nodes: Sequence[NetworkNode],
    edges: Sequence[NetworkEdge],
    *,
    current: LayoutResult,
    current_report: QualityReport,
    used: LayoutMode,
    iterations: int,
    zero_edge_hint: str | None,
    thresholds: QualityThresholds,
    edge_count: int,
) -> tuple[LayoutResult, QualityReport, LayoutMode, str]:
    """不达标时按多指标劣化度择优重排。

    候选只指向同一件事 —— **力导向没收敛或种子坐标不忠实**：

    1. 当前是种子布局 → 试一次力导向。KEGG 坐标忠实于"官方通路图"，而我们是
       从 KGML 抽 ``<relation>`` 重建的图，两者未必对得上（实测 hsa04115：
       种子 stress 0.47 / 交叉 13.9，力导向 0.37 / 4.1）；
    2. 再试一次迭代数更高的力导向。应力最常见的成因就是收敛不足，加迭代是最
       便宜的一试。

    不做"多随机种子扫描"：结果不可复现，而且同一请求两次跑出不同布局，用户会
    以为数据变了（P1.4 要解决的问题，不该在这里引入新的抖动源）。
    """
    best = current
    best_report = current_report
    best_used = used

    attempts: list[tuple[LayoutMode, int]] = []
    if used is LayoutMode.SEED or used is LayoutMode.INCREMENTAL:
        attempts.append((LayoutMode.FORCE, iterations))
    raised = min(
        _MAX_ITERATIONS,
        max(iterations + 20, int(round(iterations * _REPAIR_ITERATION_FACTOR))),
    )
    if raised > iterations:
        attempts.append((LayoutMode.FORCE, raised))

    for candidate_mode, candidate_iterations in attempts:
        alternative = layout_network(
            nodes,
            edges,
            layout=candidate_mode,
            iterations=candidate_iterations,
            zero_edge_hint=zero_edge_hint,
        )
        alternative_report = assess(
            alternative.metrics,
            node_count=len(nodes),
            edge_count=edge_count,
            thresholds=thresholds,
        )
        if alternative_report.severity + _REPAIR_MARGIN < best_report.severity:
            best, best_report, best_used = alternative, alternative_report, candidate_mode
            if alternative_report.ok:
                break  # 已经达标，再试只是浪费 CPU

    if best is current:
        return current, current_report, used, ""

    # 状态要区分"修好了"与"没修好但好些了"：前者用户可以放心看图，后者仍该
    # 看到警告。`assess` 只知道指标，不知道这是第几轮尝试，所以在这里盖戳。
    final_status = GateStatus.REPAIRED if best_report.ok else GateStatus.UNRESOLVED
    best_report = replace(best_report, status=final_status)

    # 说明必须带前后数字。只写"已优化布局"等于什么都没说 —— 用户无法判断
    # 换布局值不值得，也无法复核。
    note = (
        f"质量门：{used.value} 布局未达标（应力 {current.metrics['stress']:.2f} / "
        f"交叉 {current.metrics['crossings_per_1k_pairs']:.0f} 每千对），"
        f"已改用更清晰的力导向布局（应力 {best.metrics['stress']:.2f} / "
        f"交叉 {best.metrics['crossings_per_1k_pairs']:.0f}；"
        f"劣化度 {current_report.severity:.2f} → {best_report.severity:.2f}）"
    )
    if used is LayoutMode.SEED:
        note += "。如需保留 KEGG 官方坐标请传 layout=seed"
    if used is LayoutMode.INCREMENTAL:
        # 增量布局被质量门否掉是**允许发生**的：稳定不能凌驾于"不出坏图"。
        # 但代价必须说清 —— 用户会看到画面整体重排。
        note += "。增量布局未达标，已重建（画面会重排）"
    return best, best_report, best_used, note + "。"


def _degrade_to_ranking(
    nodes: Sequence[NetworkNode],
    degree: Mapping[str, int],
    *,
    title: str | None,
    report: QualityReport,
    sort_key: str,
    source: str | None,
    warnings: Sequence[str],
    layout_result: LayoutResult,
    layout_value: str,
    dropped_edges: int,
    thresholds: QualityThresholds,
    limit: int = 20,
) -> VizSpec:
    """降级产物：按相关性（无分数时按度数）排序的横向条形图。

    为什么是条形图而不是"直接报错"：检索这件事的答案本来就是"哪些通路相关、
    相关到什么程度"。关系层没有信息（一条边都没有）时，排序层的信息仍然完整 ——
    把它丢掉才是浪费。

    ⚠️ Plotly 横向条形图的类目是**自下而上**排列的，所以数组按分数升序放置，
    最高的那条才会出现在顶部。这跟直觉相反，是这一节唯一容易写错的地方。
    """
    warnings = list(warnings)
    # 降级是"处理过了"的终态，不是"没解决的遗留问题"。状态在这里盖戳，
    # 否则调用方读到的永远是 unresolved，无法区分"已处理"与"没处理"。
    report = replace(report, status=GateStatus.DEGRADED)
    scored = sort_key == "score"

    def key(node: NetworkNode) -> tuple[float, float, str]:
        primary = (node.score or 0.0) if scored else float(degree[node.id])
        secondary = float(degree[node.id]) if scored else float(node.score or 0.0)
        return (primary, secondary, node.id)

    ranked = sorted(nodes, key=key, reverse=True)
    if len(ranked) > limit:
        warnings.append(
            f"降级图只展示相关性最高的 {limit} 条（共 {len(ranked)} 条）；"
            "完整清单请用 /api/search 或增大 limit。"
        )
        ranked = ranked[:limit]
    # 自下而上 -> 升序放置，使最高分居顶。
    ordered = list(reversed(ranked))

    values = [((node.score or 0.0) if scored else float(degree[node.id])) for node in ordered]
    peak = max(values) if values else 0.0
    cfg = get_config()
    kinds = {node.kind for node in nodes}
    axis_y = "pathway" if kinds == {"pathway"} else "node"
    axis_x = "relevance (r)" if scored else "degree"

    trace = {
        "type": "bar",
        "orientation": "h",
        "name": "relevance" if scored else "degree",
        "y": [node.label for node in ordered],
        "x": values,
        # 数值直接标注在条端：条形图的长度是失真的（我们没有从 0 起算的强约束），
        # 数字不会。
        "text": [f"{value:.4g}" for value in values],
        "textposition": "outside",
        "hovertemplate": "%{y}<br>%{x:.4g}<extra></extra>",
        "marker": {
            "color": cfg.palette_colors(1)[0],
            # 透明度按数值梯度，给"多少"一个第二通道，避免只靠长度。
            "opacity": [
                round(0.45 + 0.55 * (value / peak), 3) if peak else 0.6 for value in values
            ],
            "line": {"color": cfg.background_color, "width": 0.5},
        },
    }

    stats: dict[str, Any] = {
        "node_count": len(nodes),
        "edge_count": 0,
        "labelled": len(ordered),
        "degraded_from": "network",
        "degrade_reason": (
            "没有任何关系边，网络图只能画出一屏孤立点；"
            f"已改为按{'相关性' if scored else '度数'}排序的条形图"
        ),
        "ranking": {"sort_by": sort_key, "shown": len(ordered), "total": len(nodes)},
        # ⚠️ 以下字段在降级图上**没有意义**，但必须存在：P1.2 踩过"mmr=false 时
        # stats 缺字段，调用方读一次就 KeyError"的坑。字段集恒定比"只给有意义的
        # 键"重要得多 —— 调用方不该为了读一个诊断值先判断图表类型。
        "layout": layout_value,
        "layout_used": ("seed" if layout_result.seeded else "force"),
        "seeded": layout_result.seeded,
        "iterations": layout_result.iterations,
        "dropped_edges": dropped_edges,
        "salience_method": "none",
        "salience_status": "not_applicable",
        "salience_spearman": None,
        "nodes_without_score": sum(1 for node in nodes if node.score is None),
        **report.summary(),
        "quality_thresholds": {
            "max_stress": thresholds.max_stress,
            "max_crossings": thresholds.max_crossings,
            "min_neighborhood": thresholds.min_neighborhood,
            "min_stress_coverage": thresholds.min_stress_coverage,
        },
        "layout_stability": "not_applicable",
        "prior_matched": 0,
        "drift_budget": DEFAULT_DRIFT_BUDGET,
        **drift_stats(None),
        # 把原布局指标一并保留：调用方需要它来复核"降级确实是因为没边，
        # 而不是因为布局算法被关掉了"。
        **{key_: value for key_, value in layout_result.metrics.items() if key_ != "components"},
    }
    if source is not None:
        stats["source"] = source

    return VizSpec(
        chart_type=ChartType.BAR,
        mode=RenderMode.TWO_D,
        data={
            "traces": [trace],
            "items": [
                {
                    "id": node.id,
                    "label": node.label,
                    "kind": node.kind,
                    "score": node.score,
                    "degree": degree[node.id],
                }
                for node in ranked
            ],
        },
        encoding={
            "x": axis_x,
            "y": axis_y,
            "title": title or ("通路相关性排序" if scored else "节点度数排序"),
            "degraded_from": "network",
        },
        stats=stats,
        warnings=warnings,
    )


# --------------------------------------------------------------------------- #
# 成图：布局 -> VizSpec
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class NodeStyle:
    """单个节点的视觉编码（尺寸/透明度/层序/是否给标签）。"""

    size: float
    opacity: float
    z_order: int
    label_shown: bool


def _node_hover(node: NetworkNode, degree: int) -> str:
    """hover 文本。相关性只在这里以数字形式出现 —— 视觉通道会失真，数字不会。"""
    detail = f"type={node.kind} · degree={degree}"
    if node.score is not None:
        detail += f" · r={node.score:.4g}"
    return f"{node.label}<br>{detail}"


def _node_styles(
    nodes: Sequence[NetworkNode],
    degree: Mapping[str, int],
    *,
    label_top_n: int,
) -> tuple[dict[str, NodeStyle], dict[str, Any], list[str]]:
    """相关性 → 视觉通道（P1.1）。没有分数时退回旧的"按度数"编码。

    ⚠️ 有分数时**尺寸只由相关性决定**，不再叠加度数。度数与相关性经常反向
    （枢纽基因可能完全不在检索词附近），两者相加会把排序搅乱 —— 而排序正是
    §5.1 要守恒的东西。度数仍在 hover 里可见，信息没有丢。
    """
    scores = [node.score for node in nodes]
    known = [value for value in scores if value is not None]
    if not known:
        styles = {
            node.id: NodeStyle(
                size=8.0 + min(degree[node.id] * 1.4, 10.0),
                opacity=1.0,
                z_order=0,
                label_shown=False,
            )
            for node in nodes
        }
        for node in sorted(nodes, key=lambda item: (-degree[item.id], item.id))[:label_top_n]:
            current = styles[node.id]
            styles[node.id] = NodeStyle(
                size=current.size,
                opacity=current.opacity,
                z_order=current.z_order,
                label_shown=True,
            )
        stats: dict[str, Any] = {
            "salience_method": "degree",
            "salience_status": "not_applicable",
            "salience_spearman": None,
            "nodes_without_score": 0,
        }
        return styles, stats, []

    warnings: list[str] = []
    missing = len(scores) - len(known)
    floor = min(known)
    if missing:
        # 缺失按最低分处理：填平均值会把"未知"抬成"中等重要"，凭空造出
        # 一个不存在的中间层。最低分则明确表达"没有证据支持它更相关"。
        warnings.append(
            f"{missing}/{len(scores)} 个节点没有相关性分数，已按最低分 {floor:g} 处理"
            "（这会让它们在视觉上一致地偏弱，而不是随机位置）。"
        )
    filled = [floor if value is None else float(value) for value in scores]
    saliences = assign_salience(
        filled,
        label_top_n=label_top_n,
        # 分数并列时（BM25 很常见）用度数决定谁先拿标签：比"按输入顺序"有语义。
        tie_breaker=[float(degree[node.id]) for node in nodes],
    )
    report = conservation(filled, saliences)
    styles = {
        node.id: NodeStyle(
            size=saliences[index].size,
            opacity=saliences[index].opacity,
            z_order=saliences[index].z_order,
            label_shown=saliences[index].label_shown,
        )
        for index, node in enumerate(nodes)
    }

    if report.status == "violated":
        warnings.append(
            f"相关性守恒未达标：{report.reason}。尺寸/透明度可能让相关度低的节点"
            "看起来更重要，请勿据此排序。"
        )
    elif report.status == "degenerate":
        # 不区分两种 degenerate 就会写出假警告：节点少的时候映射其实工作正常。
        warnings.append(f"{report.reason}。")

    stats = {
        "salience_method": "relevance",
        "salience_status": report.status,
        "salience_spearman": report.spearman,
        "nodes_without_score": missing,
        "relevance_min": round(min(known), 4),
        "relevance_max": round(max(known), 4),
    }
    return styles, stats, warnings


def build_network_spec(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    *,
    mode: RenderMode = RenderMode.TWO_D,
    title: str | None = None,
    layout: LayoutMode | str = LayoutMode.AUTO,
    iterations: int = 120,
    label_top_n: int = 25,
    source: str | None = None,
    on_bad_layout: str = "degrade",
    prior: LayoutSnapshot | None = None,
    trace: LayoutTrace | None = None,
    bundle: float = 0.0,
    bundle_segments: int = DEFAULT_BUNDLE_SEGMENTS,
    bundle_groups: Mapping[str, int] | None = None,
) -> VizSpec:
    """把节点/边（dict 或 Schema）渲染成网络图 VizSpec。

    ``on_bad_layout``：

    * ``degrade``（默认）：不达标且**一条边都没有**时，改出按相关性排序的
      横向条形图 —— 关系层没有信息可画，排序层还有；
    * ``report``：保留网络图，只把问题写进 ``warnings`` 与 ``stats.quality_*``。

    有边但画得不好时**不会**降级（换条形图会丢掉拓扑），只会重排 + 警告。

    ``prior`` / ``trace``（P1.4）：传入上一次布局的快照即可走增量；``trace`` 是出参，
    把本次布局的归一化坐标交回调用方，供下一次做种子。

    ``bundle``（P3.2）：边捆绑强度，0 = 关闭（默认，坐标与开启前逐位一致）。
    ``bundle_groups`` 给"节点 → 分组"时按分组算锚点（例如社区检测结果）；
    不给则在 `viz.bundling` 内部按度数枢纽退让。捆绑只改 trace 坐标，
    ``data["edges"]`` 里的 source/target 仍是真实端点。
    """
    if on_bad_layout not in {"degrade", "report"}:
        raise ValueError(f"on_bad_layout 只能是 'degrade' 或 'report'，当前为 {on_bad_layout!r}")
    node_models = coerce_nodes(nodes)
    if not node_models:
        raise ValueError("网络图没有节点，无法渲染")
    edge_models = coerce_edges(edges)

    warnings: list[str] = []
    if mode is RenderMode.THREE_D:
        warnings.append("通路网络图不支持 3D（透视会让'看起来近'误导连通判断），已降级为 2D。")
    if source == "bipartite":
        warnings.append(
            "该通路尚无 KGML 拓扑，当前为「通路–基因」二部图兜底，缺少方向与激活/抑制语义。"
        )
    if label_top_n < 0:
        raise ValueError("label_top_n 不能为负")
    # ⚠️ 这里是两条入口（`/api/viz/render` 的 encoding、`/api/viz/network` 的 query）
    # 的共同收口。`RenderNetworkParams` 与 network 路由都声明了 10–500，但
    # `render_chart` 的 `encoding` 是自由 dict，此前可以把 iterations 传成 100000
    # —— 单次请求就锁住 CPU（400 节点约 100ms/千轮）。边界只在收口处强制一次。
    if not _MIN_ITERATIONS <= iterations <= _MAX_ITERATIONS:
        raise ValueError(
            f"iterations 必须在 {_MIN_ITERATIONS}–{_MAX_ITERATIONS} 之间，当前为 {iterations}"
        )

    requested = LayoutMode(layout)
    # 0 边的"为什么"取决于数据来源：KGML 拓扑缺 `<reaction>`，而通路相似度图
    # 缺边意味着"命中的通路之间没有共享基因"。同一套布局服务两种图，解释不能共用。
    zero_edge_hint = None
    if source == "retrieval":
        zero_edge_hint = (
            "检索命中的通路之间没有共享基因（或相似度低于 min_similarity），"
            "因此没有连边，只能画出孤立节点；调低 min_similarity 或增大 limit 可增加连边。"
        )
    result = layout_network(
        node_models,
        edge_models,
        layout=requested,
        iterations=iterations,
        zero_edge_hint=zero_edge_hint,
        prior=prior,
    )
    if result.incremental:
        used: LayoutMode = LayoutMode.INCREMENTAL
    else:
        used = LayoutMode.SEED if result.seeded else LayoutMode.FORCE

    # 边与度数要**先**算：质量门判的是"实际画出来的图"。若把引用不存在节点的
    # 悬空边算进去，E/N 与交叉统计会偏高，一张正常的图会被判成不达标。
    node_ids = {node.id for node in node_models}
    renderable = [
        edge
        for edge in edge_models
        if edge.source != edge.target and edge.source in node_ids and edge.target in node_ids
    ]
    degree = {node.id: 0 for node in node_models}
    for edge in renderable:
        degree[edge.source] += 1
        degree[edge.target] += 1

    # ---- 质量门（P1.3）：判定 -> 择优重排 -> 诚实降级 --------------------- #
    # 旧实现只做"seed 不行换 force"的二选一，判据是 `stress + 交叉/500` 这一个
    # 加权分。加权分会互相抵消：应力 0.6（严重失真）+ 交叉 0 与应力 0.3 + 交叉
    # 150 得到同一个分数，而前者的病重得多。这里改成**逐指标判定 + 逐指标超额
    # 累加**，每个维度都不能被别的维度补偿。
    thresholds = DEFAULT_THRESHOLDS
    report = assess(
        result.metrics,
        node_count=len(node_models),
        edge_count=len(renderable),
        thresholds=thresholds,
    )
    if (
        (used is LayoutMode.INCREMENTAL or requested is LayoutMode.AUTO)
        and report.needs_repair
        and len(node_models) <= _AUTO_GATE_LIMIT
    ):
        result, report, used, note = _repair_layout(
            node_models,
            edge_models,
            current=result,
            current_report=report,
            used=used,
            iterations=iterations,
            zero_edge_hint=zero_edge_hint,
            thresholds=thresholds,
            edge_count=len(renderable),
        )
        if note:
            warnings.append(note)

    warnings.extend(result.warnings)
    # 单节点时 `_quality_warnings` 不会触发（它在 node_count > 1 才解释 0 边），
    # 但"一屏只有一个点"同样需要原因说明，否则用户会以为图画坏了。
    if source == "retrieval" and len(node_models) == 1:
        warnings.append(
            "只命中了 1 条通路，没有可以连线的对象；换更泛的检索词或增大 limit 才能成图。"
        )

    plan = plan_degradation(
        report,
        scores={node.id: node.score for node in node_models if node.score is not None},
        degrees=degree,
        enabled=on_bad_layout == "degrade",
    )
    if plan.eligible:
        # 条形图没有"位置"可复用，明确清空 trace，避免调用方拿上一次的快照
        # 去给下一次网络图当种子（那会把两个坐标系混在一起）。
        if trace is not None:
            trace.snapshot = None
            trace.used = None
        return _degrade_to_ranking(
            node_models,
            degree,
            title=title,
            report=report,
            sort_key=plan.sort_key,
            source=source,
            warnings=warnings,
            layout_result=result,
            layout_value=requested.value,
            dropped_edges=len(edge_models) - len(renderable),
            thresholds=thresholds,
        )
    if not report.ok:
        # 只回传 layout 层：structure 层的 0 边/覆盖率问题已有专门文案（
        # `zero_edge_hint` 与降级说明），再叠一层就成了同一件事说两遍。
        warnings.extend(issue.message for issue in report.issues if issue.layer == "layout")

    cfg = get_config()
    kinds = list(dict.fromkeys(node.kind for node in node_models))
    colors = dict(zip(kinds, cfg.palette_colors(len(kinds)), strict=True))

    styles, salience_stats, salience_warnings = _node_styles(
        node_models, degree, label_top_n=label_top_n
    )
    warnings.extend(salience_warnings)

    bundle_result: BundledEdges | None = None
    if bundle > 0.0 and renderable:
        bundle_result = bundle_edges(
            result.positions,
            [(edge.source, edge.target) for edge in renderable],
            strength=bundle,
            segments=bundle_segments,
            groups=bundle_groups,
        )
        warnings.append(
            "边捆绑已启用：连线是绕行曲线，不是直线；`crossings_per_1k_pairs` 等"
            "布局指标描述的是**直线骨架**，不能用来说明捆绑后交叉更少。"
        )

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_hover: list[str] = []
    for index, edge in enumerate(renderable):
        if bundle_result is not None:
            points = bundle_result.polylines[index]
        else:
            points = (
                result.positions[edge.source],
                result.positions[edge.target],
            )
        label = edge.subtype or edge.relation or "relation"
        hover = f"{edge.source} → {edge.target}<br>{label}"
        # 逐点重复 hover 文案：Plotly 按点索引取 text，折线有 K+1 个点，
        # 只给一条边一个文案会让后面的点错位取到下一条边的说明（旧实现的 bug）。
        for x, y in points:
            edge_x.append(x)
            edge_y.append(y)
            edge_hover.append(hover)
        edge_x.append(None)
        edge_y.append(None)
        edge_hover.append("")

    traces: list[dict[str, Any]] = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": "relations",
            "x": edge_x,
            "y": edge_y,
            "line": {"color": cfg.grid_color, "width": 0.9},
            "hoverinfo": "text",
            "text": edge_hover,
            "showlegend": False,
        }
    ]

    for kind in kinds:
        # 层序：Plotly 按数组顺序绘制，后画的压在上面。低相关先画（垫底），
        # 高相关后画（不被遮挡）—— 这是 §5.1 里 z_order 通道的落地。
        members = sorted(
            (node for node in node_models if node.kind == kind),
            key=lambda node: (styles[node.id].z_order, node.id),
        )
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": kind,
                "x": [result.positions[node.id][0] for node in members],
                "y": [result.positions[node.id][1] for node in members],
                "text": [_node_hover(node, degree[node.id]) for node in members],
                "hovertemplate": "%{text}<extra></extra>",
                "marker": {
                    "color": colors[kind],
                    "size": [styles[node.id].size for node in members],
                    "opacity": [styles[node.id].opacity for node in members],
                    "line": {"color": cfg.background_color, "width": 1.0},
                },
            }
        )

    labelled = [node for node in node_models if styles[node.id].label_shown]
    # 标签层按相关性降序（没有分数时按度数）：文字 trace 的绘制顺序同样决定压盖，
    # 让最相关的标签最后画，避免被低相关标签盖住。
    labelled.sort(key=lambda node: (-(node.score or 0.0), -degree[node.id], node.id))
    if labelled:
        traces.append(
            {
                "type": "scatter",
                "mode": "text",
                "name": "labels",
                "x": [result.positions[node.id][0] for node in labelled],
                # 绘图坐标 y 向上，+9 才是"节点上方"；负偏移会把标签压到节点下面。
                "y": [result.positions[node.id][1] + 9.0 for node in labelled],
                "text": [node.label for node in labelled],
                "textfont": {"size": 10, "color": cfg.text_color},
                "hoverinfo": "skip",
                "showlegend": False,
            }
        )

    layout_value = LayoutMode(layout).value
    # 稳定性状态只有三种，且必须是三者之一：`fresh`（没有上一次可比）、
    # `incremental`（沿用了上一次）、`rebuilt`（有上一次但没用上：覆盖不足或
    # 质量门判定它不可接受）。用 "rebuilt" 而不是把 `incremental` 置 false 了事，
    # 是因为"重建"是一个**发生了的代价**，用户有权知道画面为什么重排。
    stability = (
        "incremental" if result.incremental else ("rebuilt" if prior is not None else "fresh")
    )
    drift = result.drift
    if drift is None and prior is not None:
        # 重建时的漂移对照仍然有意义：它是"这次重建付出了多少"的证据。
        drift = measure_drift(prior.pixels, result.positions)
    if trace is not None:
        trace.used = used
        trace.snapshot = LayoutSnapshot(
            unit=result.unit_positions,
            pixels=result.positions,
            canvas=DEFAULT_CANVAS,
        )
    stats: dict[str, Any] = {
        "node_count": len(node_models),
        "edge_count": len(renderable),
        "dropped_edges": len(edge_models) - len(renderable),
        "layout": layout_value,
        "layout_used": used.value,
        "seeded": result.seeded,
        "iterations": result.iterations,
        "labelled": len(labelled),
        **result.metrics,
        **salience_stats,
        # 质量门结论与逐条 issue 全量回传：调用方要能回答"这图为什么长这样"。
        # 字段集恒定（status/severity/issues 三个键始终存在），report 达标时
        # issues 是空数组，不是缺失。
        **report.summary(),
        "quality_thresholds": {
            "max_stress": thresholds.max_stress,
            "max_crossings": thresholds.max_crossings,
            "min_neighborhood": thresholds.min_neighborhood,
            "min_stress_coverage": thresholds.min_stress_coverage,
        },
        # P1.4：布局是不是沿用了上一次、沿用了多少、位移多大。键集合恒定
        # （`drift_stats` 在无可比对象时也返回全部键，值为 null）。
        "layout_stability": stability,
        "prior_matched": result.prior_matched,
        # P3.2：捆绑是"画法"不是"数据"，必须自证启用没启用、捆了多少条。
        # 键集合恒定（关闭时 applied=False、计数为 0），调用方不必判空。
        "edge_bundle": {
            "applied": bundle_result is not None,
            "strength": bundle,
            "segments": bundle_segments,
            "group_count": bundle_result.group_count if bundle_result is not None else 0,
            "bundled_edges": bundle_result.bundled if bundle_result is not None else 0,
            "straight_edges": (
                bundle_result.straight if bundle_result is not None else len(renderable)
            ),
        },
        "drift_budget": DEFAULT_DRIFT_BUDGET,
        **drift_stats(drift),
    }
    if source is not None:
        stats["source"] = source

    return VizSpec(
        chart_type=ChartType.NETWORK,
        mode=RenderMode.TWO_D,
        data={
            "nodes": [
                {
                    "id": node.id,
                    "label": node.label,
                    "kind": node.kind,
                    "x": result.positions[node.id][0],
                    "y": result.positions[node.id][1],
                    "degree": degree[node.id],
                    "score": node.score,
                    "size": styles[node.id].size,
                    "opacity": styles[node.id].opacity,
                    "z_order": styles[node.id].z_order,
                    "label_shown": styles[node.id].label_shown,
                }
                for node in node_models
            ],
            "edges": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "relation": edge.relation,
                    "subtype": edge.subtype,
                    # 聚合视图里是原始边数；普通边为 null（字段集保持稳定，
                    # 调用方不必先判断键是否存在）。
                    "weight": edge.weight,
                }
                for edge in renderable
            ],
            "traces": traces,
        },
        encoding={
            "x": "x",
            "y": "y",
            "label": "label",
            "group": "kind",
            "title": title or "Pathway network",
            "layout": layout_value,
            "layout_used": used.value,
            "seeded": result.seeded,
            "label_policy": (
                "top_relevance"
                if salience_stats["salience_method"] == "relevance"
                else "top_degree"
            ),
            "salience_method": salience_stats["salience_method"],
        },
        stats=stats,
        warnings=warnings,
    )
