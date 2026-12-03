"""tests/test_stability.py — 布局稳定性（P1.4）的单元测试。

三层分开测，因为它们失败的后果不同：

* :func:`measure_drift` —— 度量本身错了，后面所有"稳定性达标"都是假话；
* :class:`LayoutCache` —— 缓存错了，症状是"同一句话两次画得不一样"（最难查的那类）；
* `layout_network` 的顺序无关 / 增量 —— 用户直接看到的画面。
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from viz.network import (
    LayoutMode,
    LayoutTrace,
    NetworkEdge,
    NetworkNode,
    build_network_spec,
    layout_network,
)
from viz.stability import (
    DEFAULT_DRIFT_BUDGET,
    DriftReport,
    LayoutCache,
    LayoutSnapshot,
    drift_stats,
    measure_drift,
)


# --------------------------------------------------------------------------- #
# 度量
# --------------------------------------------------------------------------- #
def test_identical_layouts_have_zero_drift() -> None:
    positions = {"a": (10.0, 20.0), "b": (300.0, 400.0)}

    report = measure_drift(positions, positions)

    assert report is not None
    assert report.cost == 0.0
    assert report.worst == 0.0
    assert report.within_budget


def test_drift_is_normalised_by_canvas_diagonal() -> None:
    """位移 100px 在 960×640 上是 100/1152，不是 100 —— 归一化不能忘。"""
    previous = {"a": (0.0, 0.0), "b": (0.0, 0.0)}
    current = {"a": (100.0, 0.0), "b": (100.0, 0.0)}

    report = measure_drift(previous, current)

    assert report is not None
    assert report.cost == pytest.approx(100.0 / math.hypot(960.0, 640.0))


def test_added_and_removed_nodes_do_not_enter_the_median() -> None:
    """新增节点"位移无穷大"，混进中位数会让"加了一条"看起来像"全炸了"。"""
    previous = {"a": (0.0, 0.0), "b": (0.0, 0.0)}
    current = {"a": (0.0, 0.0), "b": (0.0, 0.0), "c": (900.0, 600.0)}

    report = measure_drift(previous, current)

    assert report is not None
    assert report.cost == 0.0
    assert (report.added, report.removed, report.matched) == (1, 0, 2)


def test_no_overlap_is_none_not_zero() -> None:
    """没有可比对象 ≠ 没动。返回 0.0 会被读成"稳如磐石"。"""
    assert measure_drift({"a": (0.0, 0.0)}, {"b": (0.0, 0.0)}) is None


def test_worst_is_at_least_median() -> None:
    previous = dict.fromkeys("abcd", (0.0, 0.0))
    current = {"a": (10.0, 0.0), "b": (10.0, 0.0), "c": (10.0, 0.0), "d": (500.0, 0.0)}

    report = measure_drift(previous, current)

    assert report is not None
    assert report.worst > report.cost


def test_invalid_canvas_is_rejected() -> None:
    with pytest.raises(ValueError, match="画布尺寸"):
        measure_drift({"a": (0.0, 0.0)}, {"a": (0.0, 0.0)}, width=0.0)


def test_drift_stats_has_constant_keys() -> None:
    """字段集必须恒定：调用方不该为了读一个诊断值先判断有没有漂移。"""
    empty = drift_stats(None)
    full = drift_stats(DriftReport(cost=0.1, worst=0.2, matched=3, added=0, removed=0))

    assert set(empty) == set(full)
    assert empty["drift_cost"] is None
    assert full["drift_cost"] == pytest.approx(0.1)


# --------------------------------------------------------------------------- #
# 缓存
# --------------------------------------------------------------------------- #
def _snapshot(ids: tuple[str, ...] = ("a", "b")) -> LayoutSnapshot:
    return LayoutSnapshot(
        unit=dict.fromkeys(ids, (0.0, 0.0)),
        pixels=dict.fromkeys(ids, (1.0, 1.0)),
    )


def test_cache_roundtrip_and_counters() -> None:
    cache = LayoutCache()
    cache.put("k", _snapshot())

    assert cache.get("k") is not None
    assert cache.get("missing") is None
    assert (cache.hits, cache.misses) == (1, 1)


def test_cache_expires_after_ttl() -> None:
    cache = LayoutCache(ttl=10.0)
    cache.put("k", _snapshot())
    created = cache.get("k")
    assert created is not None

    assert cache.get("k", now=created.created_at + 10.5) is None


def test_cache_evicts_least_recently_used() -> None:
    cache = LayoutCache(max_entries=2)
    cache.put("a", _snapshot())
    cache.put("b", _snapshot())
    cache.get("a")  # a 变成最近使用
    cache.put("c", _snapshot())

    assert cache.get("b") is None
    assert cache.get("a") is not None
    assert cache.get("c") is not None


def test_cache_rejects_degenerate_limits() -> None:
    with pytest.raises(ValueError):
        LayoutCache(ttl=0)
    with pytest.raises(ValueError):
        LayoutCache(max_entries=0)


def test_coverage_counts_known_nodes() -> None:
    snapshot = _snapshot(("a", "b", "c"))

    assert snapshot.coverage(["a", "b"]) == 1.0
    assert snapshot.coverage(["a", "x"]) == 0.5
    assert snapshot.coverage([]) == 0.0
    assert snapshot.coverage(["x", "y"]) == 0.0


# --------------------------------------------------------------------------- #
# 布局：顺序无关
# --------------------------------------------------------------------------- #
def _ring(count: int = 12) -> tuple[list[NetworkNode], list[NetworkEdge]]:
    nodes = [NetworkNode(id=f"n{index:02d}", label=f"N{index}") for index in range(count)]
    edges = [
        NetworkEdge(source=f"n{index:02d}", target=f"n{(index + 1) % count:02d}")
        for index in range(count)
    ]
    return nodes, edges


def _positions(spec: Any) -> dict[str, tuple[float, float]]:
    return {node["id"]: (node["x"], node["y"]) for node in spec.data["nodes"]}


def test_layout_is_invariant_to_input_order() -> None:
    """倒序输入必须画出**同一个**布局。

    力导向对初始条件敏感，而节点顺序会随 BM25 并列、SQLite 执行计划变化。
    实测倒序输入时 12 个节点的位移中位数是 0.42（画布对角线归一）—— 用户只是
    换了排序方式，图却完全认不出。
    """
    nodes, edges = _ring(12)

    forward = layout_network(nodes, edges, layout="force", iterations=60)
    backward = layout_network(
        list(reversed(nodes)), list(reversed(edges)), layout="force", iterations=60
    )

    for key, (x, y) in forward.positions.items():
        assert backward.positions[key] == pytest.approx((x, y), abs=1e-9)


def test_spec_stats_report_fresh_layout_without_prior() -> None:
    nodes, edges = _ring(6)

    spec = build_network_spec(nodes, edges, layout="force", iterations=40)

    assert spec.stats["layout_stability"] == "fresh"
    assert spec.stats["drift_cost"] is None
    assert spec.stats["prior_matched"] == 0
    assert spec.stats["drift_budget"] == DEFAULT_DRIFT_BUDGET


# --------------------------------------------------------------------------- #
# 布局：增量
# --------------------------------------------------------------------------- #
def _grow(spec_snapshot: LayoutSnapshot, extra: str) -> tuple[list[NetworkNode], list[NetworkEdge]]:
    nodes, edges = _ring(12)
    nodes.append(NetworkNode(id=extra, label=extra.upper()))
    edges.append(NetworkEdge(source=extra, target="n00"))
    return nodes, edges


def test_incremental_layout_keeps_the_picture_almost_still() -> None:
    """加一个节点后，老节点几乎不动 —— 验收线就是 `DEFAULT_DRIFT_BUDGET`。"""
    nodes, edges = _ring(12)
    trace = LayoutTrace()
    first = build_network_spec(nodes, edges, layout="force", iterations=120, trace=trace)
    assert trace.snapshot is not None

    grown, grown_edges = _grow(trace.snapshot, "n12")
    second = build_network_spec(
        grown, grown_edges, layout="auto", iterations=120, prior=trace.snapshot
    )

    assert second.stats["layout_stability"] == "incremental"
    assert second.stats["prior_matched"] == 12
    assert second.stats["drift_cost"] < DEFAULT_DRIFT_BUDGET

    before = _positions(first)
    after = _positions(second)
    shifts = [math.dist(before[key], after[key]) for key in before]
    assert max(shifts) < 0.15 * math.hypot(960.0, 640.0)


def test_incremental_places_new_node_away_from_its_neighbour() -> None:
    """单邻居的新节点不能落在邻居身上 —— 否则会被防重叠推开，搅乱整块结构。"""
    nodes, edges = _ring(12)
    trace = LayoutTrace()
    build_network_spec(nodes, edges, layout="force", iterations=120, trace=trace)
    assert trace.snapshot is not None, "开了 trace 就必须留下快照"

    grown, grown_edges = _grow(trace.snapshot, "n12")  # 只连 n00
    second = build_network_spec(
        grown, grown_edges, layout="auto", iterations=120, prior=trace.snapshot
    )

    positions = _positions(second)
    nearest = min(math.dist(positions["n12"], positions[key]) for key in positions if key != "n12")
    # 画布上至少 30px：52px 的防重叠阈值以下就算"贴着"，这里留一点余量。
    assert nearest > 30.0


def test_incremental_without_prior_falls_back_and_says_so() -> None:
    nodes, edges = _ring(6)

    result = layout_network(nodes, edges, layout="incremental", iterations=40)

    assert result.incremental is False
    assert any("没有上一次布局" in warning for warning in result.warnings)


def test_prior_covering_too_few_nodes_is_ignored() -> None:
    """一半新一半旧等于拿残缺初始条件再收敛一次 —— 不如重建，并且要说出来。"""
    nodes, edges = _ring(12)
    # 12 个节点里只认识 2 个（覆盖率 17% < 50%）
    stale = LayoutSnapshot(
        unit={"n00": (0.0, 0.0), "n01": (0.1, 0.0)},
        pixels={"n00": (480.0, 320.0), "n01": (480.0, 320.0)},
    )

    spec = build_network_spec(nodes, edges, layout="auto", iterations=40, prior=stale)

    assert spec.stats["layout_stability"] == "rebuilt"
    assert any("只覆盖" in warning for warning in spec.warnings)


def test_stale_prior_still_reports_how_much_it_moved() -> None:
    """重建也是"发生了的代价"，漂移数字必须给出来，不能因为没采用就变成 null。"""
    nodes, edges = _ring(12)
    stale = LayoutSnapshot(
        unit={node.id: (0.0, 0.0) for node in nodes},
        pixels={node.id: (480.0, 320.0) for node in nodes},
    )

    spec = build_network_spec(nodes, edges, layout="auto", iterations=40, prior=stale)

    assert spec.stats["layout_stability"] == "rebuilt"
    assert spec.stats["drift_cost"] is not None


def test_degraded_chart_clears_the_trace() -> None:
    """降级成条形图后必须清空快照：条形图的"位置"不是画布坐标。"""
    nodes = [
        NetworkNode(id=f"n{index}", label=f"N{index}", score=1.0 - index * 0.1)
        for index in range(4)
    ]
    trace = LayoutTrace()
    trace.snapshot = _snapshot()

    spec = build_network_spec(nodes, [], layout="force", iterations=40, trace=trace)

    assert spec.chart_type.value == "bar"
    assert trace.snapshot is None
    assert spec.stats["layout_stability"] == "not_applicable"


def test_unknown_layout_mode_lists_incremental() -> None:
    nodes, edges = _ring(3)

    with pytest.raises(ValueError, match="incremental"):
        layout_network(nodes, edges, layout="magic")
    assert LayoutMode.INCREMENTAL.value == "incremental"
