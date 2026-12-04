"""tests/test_large_graph_degenerate.py — 两类边界：脏权重、无社区结构的图。

这两个缺陷都属于「不报错但结果不可用」，测试要盯的正是**用户看到什么**：

* 边权为 ``null`` 时，旧代码在 ``float(None)`` 处抛 TypeError → HTTP 500。
  真实调用方（pandas 的 NaN → JSON null）很容易送进这种值，端点不该崩。
* 无社区结构的图（随机图）上，Louvain 在低 γ 会把**全图合并成一个社区**，
  而 ``auto`` 策略按「平台最宽」选 γ，恰好最喜欢这段连续的塌缩平台 ——
  于是一个 5 000 节点的图被画成 1 个点、0 条边。这是最坏的可读性：
  用户以为加载失败。

修复分两层，测试也分两层：

1. ``auto`` 不该选中「只有 1 个社区」的划分（治本，正常路径就拿到有结构的视图）；
2. 即便调用方**显式**指定了会塌缩的 γ，也要回退到节点级抽样并如实说明（兜底）。
"""

from __future__ import annotations

import math
import random
from typing import Any

import pytest

from viz.large_graph import _normalize_edges, build_large_graph_layers


def _random_graph(
    node_count: int = 600, degree: int = 6, seed: int = 1
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Erdős–Rényi 随机图：**不存在**社区结构，正是塌缩的触发条件。

    固定 seed 保证失败可复现；规模取 600（> 默认 max_nodes=150），确保走聚合路径。
    """
    rng = random.Random(seed)
    nodes = [{"id": f"n{i}", "score": rng.random()} for i in range(node_count)]
    edges: list[dict[str, Any]] = []
    for i in range(node_count):
        for _ in range(degree):
            j = rng.randrange(node_count)
            if j != i:
                edges.append({"source": f"n{i}", "target": f"n{j}", "weight": 1.0})
    return nodes, edges


# --------------------------------------------------------------------------- #
# 1. 边权：null 视为「没给」，非有限值与负数必须硬失败
# --------------------------------------------------------------------------- #


def test_null_weight_defaults_to_one() -> None:
    """``weight: null`` 与省略 weight 等价 —— 不能把端点打成 500。

    pandas 的 NaN 经 JSON 序列化就是 null，这不是理论输入。
    """
    assert _normalize_edges([{"source": "a", "target": "b", "weight": None}]) == [("a", "b", 1.0)]


def test_missing_weight_defaults_to_one() -> None:
    assert _normalize_edges([{"source": "a", "target": "b"}]) == [("a", "b", 1.0)]


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_non_finite_weight_rejected(bad: float) -> None:
    """inf / nan 会让 modularity 变成 nan，最终在 JSON 里变 null。

    症状是「图能画出来，但统计量全是 null」，比直接报错更难查。
    """
    with pytest.raises(ValueError, match="weight"):
        _normalize_edges([{"source": "a", "target": "b", "weight": bad}])


@pytest.mark.parametrize("bad", [-1.0, -0.001])
def test_negative_weight_rejected(bad: float) -> None:
    """Louvain 的模块度以「边权非负」为前提，负权会让 Q 的上界与单调性都不成立。"""
    with pytest.raises(ValueError, match="weight"):
        _normalize_edges([{"source": "a", "target": "b", "weight": bad}])


def test_zero_weight_allowed_but_dropped_from_graph() -> None:
    """0 权是合法的（表示同现但无强度），归一化保留，建图阶段自然不连边。"""
    assert _normalize_edges([{"source": "a", "target": "b", "weight": 0}]) == [("a", "b", 0.0)]


# --------------------------------------------------------------------------- #
# 2. 无社区结构的图：auto 不能停在「1 个社区」
# --------------------------------------------------------------------------- #


def test_random_graph_does_not_collapse_to_single_node() -> None:
    """600 节点随机图，旧行为是 n_shown=1 / edge_count=0 —— 用户看到空白。"""
    nodes, edges = _random_graph()
    spec, _clusters = build_large_graph_layers(nodes, edges, max_nodes=150)
    stats = spec.stats

    assert stats["n_shown"] > 1, f"聚合塌缩成 {stats['n_shown']} 个节点"
    assert stats["cluster_count"] > 1, "auto 选中的划分只有 1 个社区（Q=0）"


def test_random_graph_partition_still_reports_honest_quality() -> None:
    """随机图上模块度本来就该很低 —— 修的是「选哪个划分」，不是伪造 Q。"""
    nodes, edges = _random_graph()
    spec, _clusters = build_large_graph_layers(nodes, edges, max_nodes=150)
    assert spec.stats["community_modularity"] < 0.4


def test_forced_collapsing_resolution_falls_back_to_node_view() -> None:
    """显式 γ=0.5 会把整张图并成一个社区；此时回退节点抽样，而不是画 1 个点。"""
    nodes, edges = _random_graph()
    spec, clusters = build_large_graph_layers(nodes, edges, max_nodes=150, resolution=0.5)
    stats = spec.stats

    assert stats["n_shown"] > 1
    assert stats["aggregation_applied"] is False
    assert stats["zoom_level"] == "node"
    assert clusters == [], "回退到节点视图时不该再给出可展开的簇"
    assert any("社区" in warning and "节点" in warning for warning in spec.warnings)


def test_fallback_warning_explains_why() -> None:
    """回退必须说明原因，否则用户会以为自己点错了缩放层级。"""
    nodes, edges = _random_graph()
    spec, _clusters = build_large_graph_layers(nodes, edges, max_nodes=150, resolution=0.5)
    joined = " ".join(spec.warnings)
    assert "1 个社区" in joined or "没有社区结构" in joined


# --------------------------------------------------------------------------- #
# 3. 真的只有 1 个社区的图：不崩、不死循环、如实说明
# --------------------------------------------------------------------------- #


def test_fully_connected_graph_is_reported_not_crashed() -> None:
    """完全图本来就只有一个社区（任何划分都不如它），不该被当成缺陷。"""
    node_count = 200
    nodes = [{"id": f"m{i}", "score": 1.0} for i in range(node_count)]
    edges = [
        {"source": f"m{i}", "target": f"m{j}", "weight": 1.0}
        for i in range(node_count)
        for j in range(i + 1, node_count)
    ]
    spec, _clusters = build_large_graph_layers(nodes, edges, max_nodes=150)

    assert math.isfinite(spec.stats["community_modularity"])
    assert spec.stats["n_shown"] >= 1
