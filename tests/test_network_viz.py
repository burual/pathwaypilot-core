"""tests/test_network_viz.py — 网络图布局与 VizSpec 规格的单元测试。

不依赖数据库：布局是纯函数，输入节点/边即可。
"""

from __future__ import annotations

import pytest

from viz.network import (
    LayoutMode,
    NetworkEdge,
    NetworkNode,
    build_network_spec,
    coerce_edges,
    coerce_nodes,
    layout_network,
)
from viz.spec import ChartType, RenderMode


def _chain(count: int) -> tuple[list[NetworkNode], list[NetworkEdge]]:
    nodes = [NetworkNode(id=str(i), label=f"N{i}") for i in range(count)]
    edges = [NetworkEdge(str(i), str(i + 1)) for i in range(count - 1)]
    return nodes, edges


# --------------------------------------------------------------------------- #
# 输入归一化
# --------------------------------------------------------------------------- #
def test_coerce_accepts_dict_and_entry_id_aliases() -> None:
    # Arrange：模拟 PathwayNodeSchema 的字段名
    raw_nodes = [{"entry_id": "10", "name": "ATM", "node_type": "gene", "x": 1, "y": 2}]
    raw_edges = [
        {"src_entry": "10", "dst_entry": "9", "rel_type": "PPrel", "subtype": "activation"}
    ]

    # Act
    nodes = coerce_nodes(raw_nodes)
    edges = coerce_edges(raw_edges)

    # Assert
    assert nodes[0].id == "10"
    assert nodes[0].label == "ATM"
    assert nodes[0].kind == "gene"
    assert edges[0].source == "10"
    assert edges[0].relation == "PPrel"


def test_duplicate_node_ids_are_rejected() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="重复"):
        coerce_nodes([{"id": "a"}, {"id": "a"}])


def test_node_without_id_is_rejected() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="缺少 id"):
        coerce_nodes([{"label": "no-id"}])


# --------------------------------------------------------------------------- #
# 布局
# --------------------------------------------------------------------------- #
def test_seed_layout_preserves_vertical_order_and_flips_y() -> None:
    # Arrange：KEGG 的 y 轴向下，屏幕 y 轴向上，必须翻转
    nodes = [
        NetworkNode(id="top", label="top", x=0.0, y=0.0),
        NetworkNode(id="bottom", label="bottom", x=0.0, y=100.0),
    ]

    # Act
    result = layout_network(nodes, [NetworkEdge("top", "bottom")], layout=LayoutMode.SEED)

    # Assert
    assert result.seeded is True
    assert result.positions["top"][1] > result.positions["bottom"][1]


def test_force_layout_separates_coincident_nodes() -> None:
    # Arrange：三个节点坐标完全重合，力导向必须把它们推开
    nodes = [NetworkNode(id=str(i), label=str(i), x=0.0, y=0.0) for i in range(3)]
    edges = [NetworkEdge("0", "1"), NetworkEdge("1", "2")]

    # Act
    result = layout_network(nodes, edges, layout=LayoutMode.FORCE, iterations=120)

    # Assert
    positions = list(result.positions.values())
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            distance = (
                (positions[i][0] - positions[j][0]) ** 2 + (positions[i][1] - positions[j][1]) ** 2
            ) ** 0.5
            assert distance > 1.0


def test_unknown_layout_mode_raises() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="未知布局模式"):
        layout_network([NetworkNode(id="a", label="a")], [], layout="spiral")


def test_empty_network_is_rejected() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="至少需要 1 个节点"):
        layout_network([], [], layout=LayoutMode.AUTO)


# --------------------------------------------------------------------------- #
# 成图
# --------------------------------------------------------------------------- #
def test_build_spec_returns_network_with_quality_metrics() -> None:
    # Arrange
    nodes, edges = _chain(8)

    # Act
    spec = build_network_spec(nodes, edges, title="chain")

    # Assert
    assert spec.chart_type is ChartType.NETWORK
    assert spec.mode is RenderMode.TWO_D
    assert spec.encoding["title"] == "chain"
    for key in (
        "stress",
        "neighborhood_preservation",
        "crossings_per_1k_pairs",
        "components",
        "layout_used",
    ):
        assert key in spec.stats
    assert 0.0 <= spec.stats["stress"] <= 1.0
    assert 0.0 <= spec.stats["neighborhood_preservation"] <= 1.0
    assert spec.stats["components"] == 1
    assert spec.data["traces"][0]["mode"] == "lines"


def test_network_3d_is_downgraded_with_warning() -> None:
    # Arrange
    nodes, edges = _chain(4)

    # Act
    spec = build_network_spec(nodes, edges, mode=RenderMode.THREE_D)

    # Assert
    assert spec.mode is RenderMode.TWO_D
    assert any("3D" in warning for warning in spec.warnings)


def test_dangling_edges_and_self_loops_are_dropped() -> None:
    # Arrange
    nodes = [NetworkNode(id="a", label="a"), NetworkNode(id="b", label="b")]
    edges = [
        NetworkEdge("a", "b"),
        NetworkEdge("a", "ghost"),
        NetworkEdge("a", "a"),
    ]

    # Act
    spec = build_network_spec(nodes, edges, layout=LayoutMode.FORCE)

    # Assert
    assert spec.stats["edge_count"] == 1
    assert spec.stats["dropped_edges"] == 2
    assert len(spec.data["edges"]) == 1


def _crossing_ladder() -> tuple[list[NetworkNode], list[NetworkEdge]]:
    """8 节点 / 8 边：种子坐标让 4 条对角边与 4 条平行边大量交叉。

    为什么不用更小的蝴蝶结图：质量门对**边数 < 8** 的图不判交叉密度
    （见 `viz/quality.py`：六条边以内用户一眼看得完，没有追踪负担）。旧的
    2 边用例其实是被「邻域保持率恒为 0」这个度量缺陷触发的 —— 那个缺陷修掉
    之后它就不再红了，说明它测的从来不是交叉。
    """
    nodes: list[NetworkNode] = []
    for index in range(4):
        nodes.append(NetworkNode(id=f"p{index}", label=f"P{index}", x=100.0 * index, y=100.0))
        nodes.append(NetworkNode(id=f"q{index}", label=f"Q{index}", x=100.0 * index, y=0.0))
    edges = [NetworkEdge(f"p{index}", f"q{3 - index}") for index in range(4)]  # 对角：两两交叉
    edges += [NetworkEdge(f"p{index}", f"q{index}") for index in range(4)]  # 竖线：不交叉
    return nodes, edges


def test_auto_switches_to_force_when_seed_layout_crosses() -> None:
    # Arrange：种子坐标下对角线两两相交（实测 500 交叉 / 千对，阈值 150）
    nodes, edges = _crossing_ladder()

    # Act
    spec = build_network_spec(nodes, edges, layout=LayoutMode.AUTO)

    # Assert
    assert spec.stats["layout"] == "auto"
    assert spec.stats["layout_used"] == "force"
    assert any("力导向" in warning for warning in spec.warnings)


def test_small_multi_component_graph_keeps_seed_layout() -> None:
    """边数不足 8 时不判交叉，也就不该为了"交叉"去重排。

    这是上一条测试的反面：2 条边的蝴蝶结确实有交叉，但按设计不构成负担。
    修复前这条会失败 —— 因为邻域保持率把**另一个分量**的节点也算成了"布局
    近邻"，结果恒为 0，任何多分量小图都会被误判成布局很差。
    """
    nodes = [
        NetworkNode(id="a", label="a", x=0.0, y=0.0),
        NetworkNode(id="b", label="b", x=100.0, y=100.0),
        NetworkNode(id="c", label="c", x=0.0, y=100.0),
        NetworkNode(id="d", label="d", x=100.0, y=0.0),
    ]
    edges = [NetworkEdge("a", "b"), NetworkEdge("c", "d")]

    spec = build_network_spec(nodes, edges, layout=LayoutMode.AUTO)

    assert spec.stats["layout_used"] == "seed"
    assert spec.stats["quality_status"] == "ok"


def test_seed_layout_can_be_forced_for_canonical_diagram() -> None:
    # Arrange：同样的蝴蝶结，显式要求 seed 时必须保留官方坐标
    nodes = [
        NetworkNode(id="a", label="a", x=0.0, y=0.0),
        NetworkNode(id="b", label="b", x=100.0, y=100.0),
        NetworkNode(id="c", label="c", x=0.0, y=100.0),
        NetworkNode(id="d", label="d", x=100.0, y=0.0),
    ]
    edges = [NetworkEdge("a", "b"), NetworkEdge("c", "d")]

    # Act
    spec = build_network_spec(nodes, edges, layout=LayoutMode.SEED)

    # Assert
    assert spec.stats["layout_used"] == "seed"
    assert spec.stats["seeded"] is True


# --------------------------------------------------------------------------- #
# 画布边界与迭代数边界（回归）
# --------------------------------------------------------------------------- #
def _dense_graph(count: int, degree: int = 3, seed: int = 7):
    """确定性稠密图：每个节点连出 `degree` 条边（随机但可复现）。"""
    import random

    rng = random.Random(seed)
    nodes = [NetworkNode(id=str(i), label=f"N{i}") for i in range(count)]
    edges = [
        NetworkEdge(str(i), str(j))
        for i in range(count)
        for j in (rng.randrange(count) for _ in range(degree))
        if i != j
    ]
    return nodes, edges


def test_layout_keeps_every_node_inside_the_padded_canvas() -> None:
    """回归：`_relieve_overlaps` 在 `_fit_canvas` 之后把节点推出了画布。

    修复前实测 200 节点图 y 落在 [-11.4, 638.1]（画布 640）、300 节点图有 7 个
    节点完全在画布外，前端表现为节点被裁掉/标签飞出。断言用 **padding 内框**
    而不是原始画布：贴边的节点虽然还在画布里，但标签和边会被裁。
    """
    # Arrange
    width, height, padding = 960.0, 640.0, 44.0
    nodes, edges = _dense_graph(200)

    # Act
    spec = build_network_spec(nodes, edges, layout=LayoutMode.FORCE, iterations=120)

    # Assert
    for node in spec.data["nodes"]:
        assert padding - 1e-6 <= node["x"] <= width - padding + 1e-6
        assert padding - 1e-6 <= node["y"] <= height - padding + 1e-6


def test_network_spec_rejects_out_of_range_iterations() -> None:
    """回归：`render_chart` 的 encoding 是自由 dict，此前可传 iterations=100000。

    network 路由与 `RenderNetworkParams` 都写了 10–500，但 `chart_type=network`
    走 `encoding` 绕过了这层校验；单次请求能把 CPU 锁死（400 节点约 100ms/千轮）。
    """
    # Arrange
    nodes, edges = _dense_graph(6, degree=2)

    # Act / Assert
    with pytest.raises(ValueError, match="iterations"):
        build_network_spec(nodes, edges, iterations=100_000)
    with pytest.raises(ValueError, match="iterations"):
        build_network_spec(nodes, edges, iterations=1)


# --------------------------------------------------------------------------- #
# 0 边通路：必须给出"为什么只有孤点"的解释（回归）
# --------------------------------------------------------------------------- #
def test_network_with_no_relations_explains_why_instead_of_layout_warnings() -> None:
    """回归：代谢通路（底物/产物关系在 `<reaction>`）导入后是 0 边。

    修复前这类图只会给「含 N 个连通分量」+「stress 偏高」两条通用警告，
    用户看到一屏孤点会以为是布局算法坏了。0 边时应当只给一条**原因**警告。
    """
    # Arrange：6 个节点、0 条边（模拟 hsa01200 Carbon metabolism）
    nodes = [NetworkNode(id=str(i), label=f"N{i}") for i in range(6)]

    # Act
    spec = build_network_spec(nodes, [], layout=LayoutMode.FORCE, iterations=60)

    # Assert
    assert spec.stats["edge_count"] == 0
    assert len(spec.warnings) == 1
    assert "reaction" in spec.warnings[0]
    assert not any("连通分量" in warning for warning in spec.warnings)


# --------------------------------------------------------------------------- #
# P1.1 相关性守恒：分数 -> 视觉通道（回归：度数不得抢走尺寸通道）
# --------------------------------------------------------------------------- #
def _rho(left: list, right: list) -> float:
    """Spearman，但把"测不出"（None）压成 -1。

    用例要断言的是"顺序有没有守恒"，``None`` 在这里必须算失败而不是被跳过 ——
    否则映射一旦退化成常量，断言会因为类型不可比而静默通过。
    """
    from viz.salience import spearman_rank

    value = spearman_rank(left, right)
    return -1.0 if value is None else value


def _star_with_inverted_scores(count: int = 7):
    """星形图：hub 的度数最高，但相关性**最低**。

    这是最容易被"顺手用度数编码尺寸"破坏的场景——枢纽基因看起来最大、
    最显眼，而它恰恰与检索词无关。
    """
    hub = NetworkNode(id="hub", label="HUB", score=0.05)
    leaves = [NetworkNode(id=f"g{i}", label=f"G{i}", score=1.0 - i * 0.1) for i in range(count)]
    edges = [NetworkEdge("hub", f"g{i}") for i in range(count)]
    return [hub, *leaves], edges


def test_relevance_drives_size_and_hub_does_not_win_on_degree() -> None:
    # Arrange
    nodes, edges = _star_with_inverted_scores()

    # Act
    spec = build_network_spec(nodes, edges, layout="force", iterations=40, label_top_n=3)

    # Assert：hub 度数最高（6），但相关性最低 → 必须是全图最小的点且没有标签
    by_id = {node["id"]: node for node in spec.data["nodes"]}
    assert by_id["hub"]["degree"] == max(node["degree"] for node in spec.data["nodes"])
    assert by_id["hub"]["size"] == min(node["size"] for node in spec.data["nodes"])
    assert by_id["hub"]["opacity"] == min(node["opacity"] for node in spec.data["nodes"])
    assert by_id["hub"]["label_shown"] is False
    assert spec.stats["salience_method"] == "relevance"
    assert spec.encoding["label_policy"] == "top_relevance"


def test_spec_output_conserves_relevance_end_to_end() -> None:
    """不用内部函数，直接对**渲染产物**算 Spearman —— 这才是用户看到的东西。

    如果哪天有人把 size 改成"相关性 + 度数"的混合，或者把 z 序倒过来，
    这里就会跌破 0.8。
    """
    import random

    from viz.salience import conservation, spearman_rank, visual_salience

    rng = random.Random(11)
    count = 40
    nodes = [
        NetworkNode(id=f"n{i}", label=f"N{i}", score=round(rng.random(), 4)) for i in range(count)
    ]
    edges = [NetworkEdge(f"n{i}", f"n{i + 1}") for i in range(count - 1)]

    spec = build_network_spec(nodes, edges, layout="force", iterations=60, label_top_n=10)

    emitted = spec.data["nodes"]
    scores = [node["score"] for node in emitted]
    sizes = [node["size"] for node in emitted]
    opacities = [node["opacity"] for node in emitted]
    labels = [1.0 if node["label_shown"] else 0.0 for node in emitted]
    z_orders = [node["z_order"] for node in emitted]

    assert _rho(scores, sizes) >= 0.8
    assert _rho(scores, opacities) >= 0.8
    assert _rho(scores, z_orders) == pytest.approx(1.0)  # 层序严格单调
    assert _rho(scores, labels) > 0  # 标签偏高相关侧
    assert spec.stats["salience_status"] == "ok"
    reported = spec.stats["salience_spearman"]
    assert reported is not None and reported >= 0.8
    # 这两个导入只是为了让用例显式依赖"验收线来自 salience 模块"，
    # 避免有人把阈值改在别处而这里静默通过。
    assert visual_salience is not None and conservation is not None


def test_missing_scores_are_treated_as_lowest_and_explained() -> None:
    """部分节点没分数：按最低分处理（不是平均值），并明确告知数量。

    ⚠️ 这里必须**有边**：0 边 + 可排序的图会被质量门降级成条形图（P1.3），
    走的就不是这条编码链路了。降级行为由 `test_quality_gate.py` 单独覆盖。
    """
    nodes = [
        NetworkNode(id="a", label="A", score=1.0),
        NetworkNode(id="b", label="B", score=0.6),
        NetworkNode(id="c", label="C"),  # 无分数
    ]
    edges = [NetworkEdge("a", "b"), NetworkEdge("b", "c")]
    spec = build_network_spec(nodes, edges, layout="force", iterations=20, label_top_n=2)

    by_id = {node["id"]: node for node in spec.data["nodes"]}
    assert spec.stats["nodes_without_score"] == 1
    assert by_id["c"]["size"] == min(node["size"] for node in spec.data["nodes"])
    assert by_id["a"]["size"] == max(node["size"] for node in spec.data["nodes"])
    assert any("没有相关性分数" in warning for warning in spec.warnings)


def test_all_scores_equal_falls_back_to_uniform_visuals_with_warning() -> None:
    nodes = [NetworkNode(id=f"n{i}", label=f"N{i}", score=1.0) for i in range(5)]
    spec = build_network_spec(nodes, [], layout="force", iterations=20, label_top_n=2)

    sizes = {node["size"] for node in spec.data["nodes"]}
    assert len(sizes) == 1
    assert spec.stats["salience_status"] == "degenerate"
    assert any("统一值" in warning for warning in spec.warnings)


def test_without_any_score_the_old_degree_encoding_still_applies() -> None:
    """向后兼容：没有分数时行为不变（按度数），且不产生守恒结论。"""
    nodes, edges = _chain(5)
    spec = build_network_spec(nodes, edges, layout="force", iterations=30)

    assert spec.stats["salience_method"] == "degree"
    assert spec.stats["salience_spearman"] is None
    assert spec.encoding["label_policy"] == "top_degree"
    middle = {node["id"]: node for node in spec.data["nodes"]}["2"]
    ends = {node["id"]: node for node in spec.data["nodes"]}["0"]
    assert middle["size"] > ends["size"]


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), "high"])
def test_non_finite_scores_are_rejected_at_the_boundary(bad_score: object) -> None:
    """NaN 参与比较恒为 False —— 排序不报错、图静默错位，比崩溃难查得多。"""
    with pytest.raises(ValueError, match="score"):
        coerce_nodes([{"id": "a", "label": "A", "score": bad_score}])


def test_retrieval_graph_explains_zero_edges_by_missing_overlap() -> None:
    """回归：同一条 0 边提示不能同时用于 KGML 拓扑图和通路相似度图。"""
    nodes = [
        NetworkNode(id=f"hsa{i}", label=f"P{i}", kind="pathway", score=1.0 - i * 0.1)
        for i in range(3)
    ]
    spec = build_network_spec(nodes, [], layout="force", iterations=20, source="retrieval")

    assert len(spec.warnings) == 1
    assert "共享基因" in spec.warnings[0]
    assert "reaction" not in spec.warnings[0]
