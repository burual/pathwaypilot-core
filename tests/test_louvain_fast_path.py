"""tests/test_louvain_fast_path.py — CSR 内核 vs dict 参考实现的差分防线。

`viz/large_graph.py` 里有两份 Louvain：dict 版的 `_build_graph` / `_local_moving`
/ `_aggregate_level`（可读、按公式直译）和 CSR 版的 `_build_csr` /
`_local_moving_fast` / `_aggregate_fast`（生产路径，快 3 倍以上）。两份实现同时
存在是有意的，但**必须互相校验**，否则"优化"会悄悄变成"改了算法"。

这里断言三件事：

1. 两种图结构表达同一张图（邻居表、加权度、2m 完全一致）；
2. 聚合时 `2m` 逐层守恒、成员自环被继承（多层能被正确归一化的前提）；
3. 队列调度得到的局部最优**不劣于**全量扫描（Q 不下降）。

第 3 条是队列调度的正当性依据：它只改遍历顺序，不改增益判据。两者可能收敛到
不同的等价局部最优，但更快的那条路不能换来更差的划分。实测 5k 图上唯一的差异
点（γ=0.25）是队列版 Q 更高（40 社区 vs 39，更接近注入真值）。
"""

from __future__ import annotations

import random
from itertools import pairwise
from typing import Any

import pytest

from viz.large_graph import (
    RESOLUTION_LADDER,
    _aggregate_fast,
    _aggregate_level,
    _build_csr,
    _build_graph,
    _local_moving,
    _local_moving_fast,
    _louvain,
    _normalize_edges,
    modularity,
)

# ---------------------------------------------------------------------------
# 图构造
# ---------------------------------------------------------------------------


def ring_of_cliques(cliques: int, size: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """`cliques` 个 `size`-clique 首尾相连 —— 分辨率极限的标准反例图。"""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    for index in range(cliques):
        base = index * size
        for offset in range(size):
            nodes.append({"id": f"r{base + offset:04d}"})
        for left in range(size):
            for right in range(left + 1, size):
                edges.append({"source": f"r{base + left:04d}", "target": f"r{base + right:04d}"})
        edges.append({"source": f"r{base:04d}", "target": f"r{base + size - 1:04d}"})
        edges.append({"source": f"r{base:04d}", "target": f"r{(index + 1) % cliques * size:04d}"})
    return nodes, edges


def bridged_blocks(
    blocks: int = 4, size: int = 12, density: float = 0.5, seed: int = 7
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """`blocks` 个稠密块 + 每块一条桥边连到下一块。

    这正是"小超图上模块度会错误合并"的检验图：聚合时丢了自环就会被合成一团。

    稀疏化必须用随机数，不能用 `(left + right) % 2 == 0` 这类模运算 —— 后者只
    在"同奇偶"之间连边，等于把每个块劈成两个二分团，得到 8 个社区而不是 4 个。
    """
    rng = random.Random(seed)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    for block in range(blocks):
        for offset in range(size):
            nodes.append({"id": f"b{block}-{offset}"})
        for left in range(size):
            for right in range(left + 1, size):
                if rng.random() < density:
                    edges.append({"source": f"b{block}-{left}", "target": f"b{block}-{right}"})
    for block in range(blocks):
        edges.append({"source": f"b{block}-0", "target": f"b{(block + 1) % blocks}-1"})
    return nodes, edges


def chain(count: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """一条链：社区结构为零，最容易暴露"每个节点一个社区"的退化。"""
    nodes = [{"id": f"c{index:03d}"} for index in range(count)]
    edges = [
        {"source": f"c{index:03d}", "target": f"c{index + 1:03d}"} for index in range(count - 1)
    ]
    return nodes, edges


CASES = {
    "ring30x5": ring_of_cliques(30, 5),
    "ring12x4": ring_of_cliques(12, 4),
    "blocks": bridged_blocks(),
    "chain": chain(40),
}


# ---------------------------------------------------------------------------
# 1. 两种图结构表达同一张图
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CASES))
def test_csr_row_equals_reference_adjacency(name: str) -> None:
    """CSR 的邻居行必须与 dict 版逐项一致（含排序）。"""
    nodes, edges = CASES[name]
    node_ids = sorted(str(node["id"]) for node in nodes)
    normalized = _normalize_edges(edges)

    adjacency, loops, degree = _build_graph(node_ids, normalized)
    graph = _build_csr(node_ids, normalized)

    assert graph.ids == tuple(node_ids)
    for position, node_id in enumerate(node_ids):
        row = list(
            zip(
                graph.nbrs[graph.offsets[position] : graph.offsets[position + 1]],
                graph.weights[graph.offsets[position] : graph.offsets[position + 1]],
                strict=True,
            )
        )
        expected = sorted(adjacency[node_id].items())
        assert [(node_ids[nb], weight) for nb, weight in row] == expected
        assert graph.degree[position] == pytest.approx(degree[node_id])
        assert graph.loops[position] == pytest.approx(loops.get(node_id, 0.0))


@pytest.mark.parametrize("name", sorted(CASES))
def test_csr_offsets_are_monotone(name: str) -> None:
    """`offsets` 必须单调且以邻接区长度收尾，否则切片会静默错位。"""
    nodes, edges = CASES[name]
    node_ids = sorted(str(node["id"]) for node in nodes)
    graph = _build_csr(node_ids, _normalize_edges(edges))

    assert graph.offsets[0] == 0
    assert graph.offsets[-1] == len(graph.nbrs) == len(graph.weights)
    assert all(left <= right for left, right in pairwise(graph.offsets))


def test_csr_total_weight_is_symmetric() -> None:
    """无向图里 Σweights = 2 × 边权和 —— `2m` 的来源，错了模块度全错。"""
    nodes, edges = CASES["blocks"]
    node_ids = sorted(str(node["id"]) for node in nodes)
    normalized = _normalize_edges(edges)
    graph = _build_csr(node_ids, normalized)

    assert sum(graph.weights) == pytest.approx(2.0 * sum(weight for _, _, weight in normalized))
    assert sum(graph.degree) == pytest.approx(sum(graph.weights))


def test_csr_skips_unknown_and_self_edges() -> None:
    """未知端点跳过、自环由 `loops` 承担而不是当成普通边。"""
    graph = _build_csr(["a", "b"], [("a", "b", 2.0), ("a", "ghost", 5.0)])
    assert graph.offsets == (0, 1, 2)
    assert sum(graph.weights) == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# 2. 聚合层的守恒律
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CASES))
def test_aggregate_fast_conserves_two_m(name: str) -> None:
    """聚合一层后 Σdegree 不变（= 2 × 全图边权和）。

    `2m` 塌缩会让模块度的惩罚项跟着缩水，桥边相连的稠密社区被错误合并 ——
    这是 §7.13 那个 bug 的根因。
    """
    nodes, edges = CASES[name]
    node_ids = sorted(str(node["id"]) for node in nodes)
    graph = _build_csr(node_ids, _normalize_edges(edges))

    for _level in range(3):
        before = sum(graph.degree)
        labels = _local_moving_fast(graph, 1.0)
        if len(set(labels)) == len(graph.ids) or len(set(labels)) <= 1:
            break
        graph, remap = _aggregate_fast(graph, labels)
        assert sum(graph.degree) == pytest.approx(before)
        assert all(label in remap for label in set(labels))


def test_aggregate_fast_inherits_member_loops() -> None:
    """第二层必须看见"上一层已经合并过的内部权重"。

    只把本轮内部边变成自环、忘掉成员原有自环，`2m` 每层都会缩水：5k 图实测
    第二层从 59 272 掉到 3 316，40 个社区被续并到 13 个。
    """
    nodes, edges = bridged_blocks()
    node_ids = sorted(str(node["id"]) for node in nodes)
    graph = _build_csr(node_ids, _normalize_edges(edges))
    before = sum(graph.degree)

    first = _local_moving_fast(graph, 1.0)
    level1, _remap1 = _aggregate_fast(graph, first)
    second = _local_moving_fast(level1, 1.0)
    level2, _remap2 = _aggregate_fast(level1, second)

    assert level1.loops and level2.loops, "聚合层必须产生自环"
    assert sum(level1.degree) == pytest.approx(before)
    assert sum(level2.degree) == pytest.approx(before)


def _label_members(node_ids: list[str], assignment: dict[str, int]) -> dict[int, frozenset[str]]:
    """社区标签 → 成员集合。两套实现的标签编号互不相干，只能用它来对齐。"""
    buckets: dict[int, set[str]] = {}
    for node_id in node_ids:
        buckets.setdefault(assignment[node_id], set()).add(node_id)
    return {label: frozenset(members) for label, members in buckets.items()}


def test_aggregate_fast_matches_reference_edges() -> None:
    """CSR 聚合出的跨社区权重 / 自环必须与 dict 版逐条相等。"""
    nodes, edges = bridged_blocks()
    node_ids = sorted(str(node["id"]) for node in nodes)
    normalized = _normalize_edges(edges)

    adjacency, loops, degree = _build_graph(node_ids, normalized)
    reference_labels = _local_moving(node_ids, adjacency, loops, degree, 1.0)
    reference_edges, reference_loops = _aggregate_level(
        node_ids, adjacency, loops, reference_labels
    )
    label_members = _label_members(node_ids, reference_labels)

    # 参考实现：按成员集合坐标重写跨社区边
    expected: dict[tuple[frozenset[str], frozenset[str]], float] = {}
    for source, target, weight in reference_edges:
        left = label_members[int(source[1:])]
        right = label_members[int(target[1:])]
        expected[tuple(sorted((left, right)))] = weight
    expected_loops = {
        label_members[int(label[1:])]: weight for label, weight in reference_loops.items()
    }

    # CSR 实现：同一套坐标
    graph = _build_csr(node_ids, normalized)
    labels = _local_moving_fast(graph, 1.0)
    fast_members = _label_members(node_ids, dict(zip(node_ids, labels, strict=True)))
    level1, _remap = _aggregate_fast(graph, labels)
    position_members = [fast_members[label] for label in sorted(set(labels))]

    observed: dict[tuple[frozenset[str], frozenset[str]], float] = {}
    for node in range(len(level1.ids)):
        for slot in range(level1.offsets[node], level1.offsets[node + 1]):
            neighbor = level1.nbrs[slot]
            if neighbor > node:
                observed[tuple(sorted((position_members[node], position_members[neighbor])))] = (
                    level1.weights[slot]
                )
    observed_loops = {
        position_members[position]: weight for position, weight in enumerate(level1.loops) if weight
    }

    assert observed == expected
    assert observed_loops == pytest.approx(expected_loops)


def _canonical(communities: dict[str, int]) -> dict[str, int]:
    """按成员集合把社区重编号为 0..k-1（与 `_louvain` 的收尾规则一致）。"""
    groups: dict[int, list[str]] = {}
    for node_id, label in communities.items():
        groups.setdefault(label, []).append(node_id)
    order = {
        label: index
        for index, label in enumerate(sorted(groups, key=lambda label: sorted(groups[label])))
    }
    return {node_id: order[label] for node_id, label in communities.items()}


# ---------------------------------------------------------------------------
# 3. 队列调度：更快，但不能更差
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", RESOLUTION_LADDER)
@pytest.mark.parametrize("name", ["ring30x5", "blocks", "chain"])
def test_queue_schedule_is_never_worse(name: str, gamma: float) -> None:
    """队列版的模块度不得低于全量扫描版（同 γ 比较）。

    队列调度只改遍历顺序：节点移动后立刻重算受影响的邻居，而不是等下一轮。
    两条路都可能收敛到不同的局部最优，但"更快"不能"更差" —— 否则这个优化
    就是拿质量换时间。
    """
    nodes, edges = CASES[name]
    node_ids = sorted(str(node["id"]) for node in nodes)
    normalized = _normalize_edges(edges)

    adjacency, loops, degree = _build_graph(node_ids, normalized)
    scan = _local_moving(node_ids, adjacency, loops, degree, gamma)
    graph = _build_csr(node_ids, normalized)
    queue = _local_moving_fast(graph, gamma)

    scan_q = modularity(nodes, normalized, scan, resolution=gamma)
    queue_q = modularity(
        nodes, normalized, dict(zip(node_ids, queue, strict=True)), resolution=gamma
    )
    assert queue_q >= scan_q - 1e-9


@pytest.mark.parametrize("name", ["ring30x5", "blocks"])
def test_fast_partition_equals_reference_at_coarse_gamma(name: str) -> None:
    """社区结构清晰时（γ=4），两条路必须给出同一个划分，不只是同样好的划分。"""
    nodes, edges = CASES[name]
    node_ids = sorted(str(node["id"]) for node in nodes)
    normalized = _normalize_edges(edges)

    adjacency, loops, degree = _build_graph(node_ids, normalized)
    scan = _canonical(_local_moving(node_ids, adjacency, loops, degree, 4.0))
    queue = _canonical(
        dict(zip(node_ids, _local_moving_fast(_build_csr(node_ids, normalized), 4.0), strict=True))
    )
    assert scan == queue


def test_multilevel_does_not_merge_bridged_blocks() -> None:
    """4 个稠密块 + 3 条桥边 → 4 个社区（多层聚合的自环守恒检验）。"""
    nodes, edges = bridged_blocks()
    communities, levels = _louvain(nodes, edges, resolution=1.0, max_levels=8)
    assert len(set(communities.values())) == 4
    assert levels >= 1


def test_louvain_is_deterministic() -> None:
    """同一输入跑两次必须逐位相同（P1.4）。"""
    nodes, edges = ring_of_cliques(12, 4)
    first, first_levels = _louvain(nodes, edges, resolution=1.0, max_levels=8)
    second, second_levels = _louvain(nodes, edges, resolution=1.0, max_levels=8)
    assert first == second
    assert first_levels == second_levels


def test_louvain_edge_cases() -> None:
    """空图、单点、孤立点：都不能抛，且层数记 0 / 1。"""
    assert _louvain([], [], resolution=1.0, max_levels=8) == ({}, 0)
    single, levels = _louvain([{"id": "a"}], [], resolution=1.0, max_levels=8)
    assert single == {"a": 0} and levels == 1
    isolated, _levels = _louvain(
        [{"id": "a"}, {"id": "b"}, {"id": "c"}], [], resolution=1.0, max_levels=8
    )
    assert len(set(isolated.values())) == 3


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_invalid_resolution_raises(bad: float) -> None:
    nodes, edges = ring_of_cliques(4, 3)
    with pytest.raises(ValueError, match="resolution"):
        _louvain(nodes, edges, resolution=bad, max_levels=8)


def test_invalid_max_levels_raises() -> None:
    nodes, edges = ring_of_cliques(4, 3)
    with pytest.raises(ValueError, match="max_levels"):
        _louvain(nodes, edges, resolution=1.0, max_levels=0)
