"""tests/test_network_components.py — 不连通图的碎片归位与邻域度量。

两个问题同源：**FR 的斥力是全局的，而连通分量内部没有跨分量的边**。

1. 碎片（孤立点、两三个点的碎片）内部没有引力把自己拉回来，停在哪完全由
   斥力平衡决定。实测「20 节点链 + 5 节点环」时环被推到主图右缘 20px 处，
   孤立点则随机落在主图包围盒内的空白处 —— 视觉上像一个掉队的节点，读者
   第一反应是渲染出错。修复：`_pack_satellites` 把它们按规模降序竖排到主图
   右侧，间距以主图尺寸为基准。

2. 邻域保持率此前从**全图**取空间最近邻，却拿本分量的 BFS 邻居去比。两个
   分量被摆得近一点，另一个分量的节点就会挤进「布局近邻」，把重合率打到 0。
   实测 4 节点 / 2 分量的蝴蝶结图：修复前 preservation 恒为 0，质量门因此
   误判力导向不如种子，连带两条「交叉修复」的用例是靠这个缺陷才通过的。
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from viz.network import (
    NetworkEdge,
    NetworkNode,
    _adjacency,
    _neighborhood_preservation,
    _pack_satellites,
    layout_network,
)

#: 画布与内边距，与 `DEFAULT_CANVAS` / `layout_network` 的默认值一致。
_WIDTH, _HEIGHT, _PADDING = 960.0, 640.0, 44.0


def _chain(length: int = 20) -> tuple[list[NetworkNode], list[NetworkEdge]]:
    nodes = [NetworkNode(id=f"c{index}", label=f"C{index}") for index in range(length)]
    edges = [NetworkEdge(f"c{index}", f"c{index + 1}") for index in range(length - 1)]
    return nodes, edges


def _bbox(positions: dict[str, tuple[float, float]], keys: list[str]) -> tuple[float, ...]:
    xs = [positions[key][0] for key in keys]
    ys = [positions[key][1] for key in keys]
    return min(xs), min(ys), max(xs), max(ys)


# --------------------------------------------------------------------------- #
# 1. 碎片归位
# --------------------------------------------------------------------------- #


def test_isolated_node_sits_beside_the_main_component() -> None:
    """孤立点应贴在主图右侧，而不是漂在画布空白处。"""
    nodes, edges = _chain()
    nodes.append(NetworkNode(id="iso", label="ISO"))

    result = layout_network(nodes, edges, layout="force", iterations=120)
    main_bbox = _bbox(result.positions, [f"c{index}" for index in range(20)])
    isolated_x = result.positions["iso"][0]

    # 在主图右缘之外，但仍在画布内框里（不是被甩到画布外）
    assert main_bbox[2] < isolated_x < _WIDTH - _PADDING
    assert 10.0 <= isolated_x - main_bbox[2] <= 120.0


def test_multiple_isolated_nodes_are_stacked_without_overlap() -> None:
    """多个孤立点必须竖排且互不重合 —— 否则看起来像只画了一个点。"""
    nodes, edges = _chain()
    nodes.extend(NetworkNode(id=f"s{index}", label=f"S{index}") for index in range(4))

    result = layout_network(nodes, edges, layout="force", iterations=120)
    isolated = [result.positions[f"s{index}"] for index in range(4)]

    # 归位后 `_relieve_overlaps` 还会做防重叠微调，所以只要求"基本同列"。
    xs = [point[0] for point in isolated]
    assert max(xs) - min(xs) <= 8.0, f"孤立点应排在同一列，实际 x 跨度 {max(xs) - min(xs):.1f}px"
    ys = sorted(point[1] for point in isolated)
    gaps = [later - earlier for earlier, later in pairwise(ys)]
    assert all(gap >= 20.0 for gap in gaps), f"孤立点纵向间距过小：{gaps}"


def test_packed_fragments_stay_inside_the_padded_canvas() -> None:
    """归位用的是平移，必须仍然落在内框里（贴边标签会被裁掉）。"""
    nodes, edges = _chain()
    nodes.extend(NetworkNode(id=f"s{index}", label=f"S{index}") for index in range(6))

    result = layout_network(nodes, edges, layout="force", iterations=120)

    for node_id, (x, y) in result.positions.items():
        assert _PADDING - 1e-6 <= x <= _WIDTH - _PADDING + 1e-6, f"{node_id} 的 x 越界"
        assert _PADDING - 1e-6 <= y <= _HEIGHT - _PADDING + 1e-6, f"{node_id} 的 y 越界"


def test_seed_layout_is_never_repacked() -> None:
    """KGML 官方坐标必须保真：种子布局不参与归位。

    ⚠️ 必须显式给坐标：没有坐标时 seed 会回退力导向（并附一条 warning），
    那样测的就不是「种子布局不被重排」了。
    """
    nodes = [
        NetworkNode(id=f"c{index}", label=f"C{index}", x=100.0 * index, y=0.0) for index in range(4)
    ]
    edges = [NetworkEdge(f"c{index}", f"c{index + 1}") for index in range(3)]
    nodes.append(NetworkNode(id="iso", label="ISO", x=0.0, y=100.0))

    result = layout_network(nodes, edges, layout="seed", iterations=60)

    assert result.seeded, "带完整坐标的 seed 布局不该回退"
    # 孤立点仍在主图左侧（官方坐标的相对关系），没有被搬到主图右侧
    main_bbox = _bbox(result.positions, [f"c{index}" for index in range(4)])
    assert result.positions["iso"][0] <= main_bbox[0] + 1.0


def test_pack_is_idempotent_for_already_packed_graphs() -> None:
    """已连通的图不该被改动：没有碎片就没有平移。"""
    nodes, edges = _chain(10)
    from viz.network import coerce_nodes

    coerce = coerce_nodes(nodes)
    order = {node.id: index for index, node in enumerate(coerce)}
    links = [(order[edge.source], order[edge.target]) for edge in edges]
    pos = np.array([[float(index), 0.0] for index in range(10)])

    packed, count = _pack_satellites(pos, links, len(coerce))

    assert count == 0
    assert np.array_equal(packed, pos)


# --------------------------------------------------------------------------- #
# 2. 邻域保持率不跨分量比较
# --------------------------------------------------------------------------- #


def test_neighborhood_preservation_ignores_other_components() -> None:
    """两个分量各 2 个节点：每个节点的最近邻居只能是自己的同伴。

    修复前这条必然得到 0.0 —— 另一个分量的节点被算成"布局近邻"，却不可能是
    它的图邻居。分量之间没有边，跨分量比较没有语义。
    """
    # a-b 一行、c-d 一行，两行贴得很近（模拟碎片归位后的紧凑排布）
    pos = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 12.0], [10.0, 12.0]])
    links = [(0, 1), (2, 3)]
    adjacency = _adjacency(4, links)

    value = _neighborhood_preservation(pos, adjacency, sources=list(range(4)), k=5)

    assert value == 1.0
