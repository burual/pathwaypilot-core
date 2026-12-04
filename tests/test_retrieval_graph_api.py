"""tests/test_retrieval_graph_api.py — `GET /api/viz/search-graph` 的集成测试。

跑真实链路：路由 → SearchService（FTS5）→ PathwayTopologyRepository（基因集合）
→ `viz/retrieval_graph`（Jaccard 连边）→ `viz/network`（布局 + 相关性映射）。

这一层是 P1.1 唯一能被端到端验证的地方：只有在**多分数**的图上，
"相关性守恒"才有可测的语义。
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.integration


def _seed(db_engine: Any) -> None:
    """三条通路 + 有重叠的基因集合。

    * `hsa90001` / `hsa90002` 共享 4 个基因（Jaccard = 4/5 = 0.8）→ 有一条边；
    * `hsa90003` 与前两条零重叠 → 孤立点，用来验证"孤点不代表布局失败"。

    `hsa90001` 的名称与分类里都含 "Apoptosis"（命中两个索引列，bm25 更高），
    这样三条命中的相关性分数不同，映射才有顺序可守恒。
    """
    from sqlalchemy.orm import Session

    from db_models import Pathway, PathwayNode

    with Session(db_engine) as session:
        session.add_all(
            [
                Pathway(
                    id="hsa90001",
                    name="Apoptosis alpha",
                    category="Apoptosis",
                    organism="hsa",
                    gene_count=5,
                ),
                Pathway(
                    id="hsa90002",
                    name="Apoptosis beta",
                    category="Cellular processes",
                    organism="hsa",
                    gene_count=4,
                ),
                Pathway(
                    id="hsa90003",
                    name="Apoptosis gamma",
                    category="Cellular processes",
                    organism="hsa",
                    gene_count=2,
                ),
            ]
        )
        session.add_all(
            [
                PathwayNode(
                    pathway_id="hsa90001",
                    entry_id=str(index),
                    name=f"A{index}",
                    kegg_ids=f"hsa:{index}",
                )
                for index in range(1, 6)
            ]
            + [
                PathwayNode(
                    pathway_id="hsa90002",
                    entry_id=str(index),
                    name=f"B{index}",
                    kegg_ids=f"hsa:{index}",
                )
                for index in range(1, 5)
            ]
            + [
                PathwayNode(
                    pathway_id="hsa90003",
                    entry_id=str(index),
                    name=f"C{index}",
                    kegg_ids=f"hsa:{index}",
                )
                for index in (91, 92)
            ]
        )
        session.commit()


def _seed_crowded(db_engine: Any) -> None:
    """6 条命中：4 条近重复（Jaccard 0.8）+ 2 条互不相同。

    这是 P1.2 的靶场。6 条通路的 name 与 category 完全同构，因此 BM25 会给它们
    **同一个分数** —— 这正是真实语料里的常态（实测 signaling 6 条命中里 5 条并列
    0.9842）。此时 top-k 只能靠 id 序凑出 3 条同族，而 MMR 应该只留 1 条。
    """
    from sqlalchemy.orm import Session

    from db_models import Pathway, PathwayNode

    shared = [f"hsa:{index}" for index in range(1, 9)]
    with Session(db_engine) as session:
        for index in range(1, 5):
            session.add(
                Pathway(
                    id=f"fam{index}",
                    name=f"Mitosis variant {index}",
                    category="Mitosis",
                    organism="hsa",
                    gene_count=9,
                )
            )
            session.add_all(
                [
                    PathwayNode(
                        pathway_id=f"fam{index}",
                        entry_id=str(offset),
                        name=f"G{offset}",
                        kegg_ids=kegg,
                    )
                    for offset, kegg in enumerate([*shared, f"hsa:10{index}"])
                ]
            )
        for index in range(1, 3):
            session.add(
                Pathway(
                    id=f"sol{index}",
                    name=f"Mitosis variant {index + 4}",
                    category="Mitosis",
                    organism="hsa",
                    gene_count=5,
                )
            )
            session.add_all(
                [
                    PathwayNode(
                        pathway_id=f"sol{index}",
                        entry_id=str(offset),
                        name=f"S{offset}",
                        kegg_ids=f"hsa:9{index}{offset}",
                    )
                    for offset in range(5)
                ]
            )
        session.commit()


def _graph(client: Any, **params: Any) -> dict[str, Any]:
    response = client.get("/api/viz/search-graph", params=params)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    return body


# --------------------------------------------------------------------------- #
# 正常路径
# --------------------------------------------------------------------------- #
def test_search_graph_encodes_relevance_and_links_overlapping_pathways(
    client: Any, db_engine: Any
) -> None:
    _seed(db_engine)

    body = _graph(client, q="apoptosis", limit=10)

    spec = body["data"]
    nodes = {node["id"]: node for node in spec["data"]["nodes"]}
    assert set(nodes) == {"hsa90001", "hsa90002", "hsa90003"}
    # 只有 alpha/beta 共享基因
    assert len(spec["data"]["edges"]) == 1
    edge = spec["data"]["edges"][0]
    assert {edge["source"], edge["target"]} == {"hsa90001", "hsa90002"}
    assert edge["relation"] == "gene_overlap"
    assert "Jaccard" in edge["subtype"]

    # 每条节点都带得分与视觉编码，前端/LLM 不必自己反推
    for node in nodes.values():
        assert node["score"] is not None
        assert node["size"] > 0 and 0 < node["opacity"] <= 1
        assert isinstance(node["label_shown"], bool)
        assert isinstance(node["z_order"], int)

    assert spec["stats"]["salience_method"] == "relevance"
    assert spec["encoding"]["label_policy"] == "top_relevance"
    assert spec["stats"]["source"] == "retrieval"
    assert body["meta"]["hits"] == 3


def test_visual_salience_is_monotone_in_score_on_the_wire(client: Any, db_engine: Any) -> None:
    """守恒的**可观测**形式：分数更高的节点，每个通道都不更弱。

    直接读响应里的 size/opacity/z_order/label_shown，不碰内部函数 —— 这才是
    "用户看到的东西有没有骗人"。同分节点之间不比较（没有顺序可比较）。
    """
    _seed(db_engine)

    nodes = _graph(client, q="apoptosis", limit=10)["data"]["data"]["nodes"]
    for better in nodes:
        for worse in nodes:
            if better["score"] <= worse["score"]:
                continue
            assert better["size"] >= worse["size"]
            assert better["opacity"] >= worse["opacity"]
            assert better["z_order"] >= worse["z_order"]
            assert not (worse["label_shown"] and not better["label_shown"])


def test_spearman_is_reported_and_meets_the_acceptance_line(client: Any, db_engine: Any) -> None:
    from viz.salience import SPEARMAN_MIN

    _seed(db_engine)

    stats = _graph(client, q="apoptosis", limit=10)["data"]["stats"]
    if len({node["score"] for node in _graph(client, q="apoptosis")["data"]["data"]["nodes"]}) < 2:
        assert stats["salience_status"] == "degenerate"
        return
    assert stats["salience_status"] == "ok"
    assert stats["salience_spearman"] >= SPEARMAN_MIN


def test_similarity_threshold_removes_edges_and_degrades(client: Any, db_engine: Any) -> None:
    """阈值是可靠闸门：0.9 > 实测 0.8，边必须消失。

    边一消失，网络图就只剩孤立点 —— 关系层的信息量为 0。此时质量门（P1.3）
    会把图降级成按相关性排序的条形图：检索的价值本来就在排序，那部分信息
    仍然完整，画一屏散点等于把它全丢掉。
    """
    _seed(db_engine)

    spec = _graph(client, q="apoptosis", limit=10, min_similarity=0.9)["data"]

    assert spec["chart_type"] == "bar"
    assert spec["stats"]["degraded_from"] == "network"
    assert spec["stats"]["edge_count"] == 0
    assert spec["stats"]["quality_status"] == "degraded"
    assert any("共享基因" in warning for warning in spec["warnings"])


def test_similarity_threshold_with_report_mode_keeps_the_network(
    client: Any, db_engine: Any
) -> None:
    """`on_bad_layout=report`：保留网络图，把"为什么全是孤点"写进 warnings。"""
    _seed(db_engine)

    spec = _graph(client, q="apoptosis", limit=10, min_similarity=0.9, on_bad_layout="report")[
        "data"
    ]

    assert spec["chart_type"] == "network"
    assert spec["data"]["edges"] == []
    assert any("共享基因" in warning for warning in spec["warnings"])


def test_high_similarity_threshold_does_not_blame_mmr(client: Any, db_engine: Any) -> None:
    """回归：用户把连边阈值调到 0.9 时，边消失的原因是阈值本身，不是 MMR。

    归因错了会把用户送去调 `redundancy_floor` —— 越调越远，边还是不会回来。
    """
    _seed_crowded(db_engine)

    spec = _graph(client, q="mitosis", limit=3, pool=6, min_similarity=0.9)["data"]

    assert spec["stats"]["edge_count"] == 0
    assert not any("MMR 已把" in warning for warning in spec["warnings"])
    assert any("共享基因" in warning or "相似度" in warning for warning in spec["warnings"])


# --------------------------------------------------------------------------- #
# P1.2 MMR 子图选择
# --------------------------------------------------------------------------- #
def test_mmr_replaces_near_duplicates_that_topk_would_keep(client: Any, db_engine: Any) -> None:
    """同一条 query、同一份池子：top-k 拿 3 条同族，MMR 只留 1 条。

    这是 P1.2 在**真实链路**上的验收 —— 检索（FTS5）→ 基因集合 → MMR →
    建边 → 布局，全部走一遍，而不是只测算法。
    """
    _seed_crowded(db_engine)

    picked = _graph(client, q="mitosis", limit=3, pool=6)["data"]
    mmr_ids = [node["id"] for node in picked["data"]["nodes"]]

    assert picked["stats"]["selection"] == "mmr"
    assert picked["stats"]["mmr_effective"] is True
    assert picked["stats"]["pool_size"] == 6
    assert sum(pid.startswith("fam") for pid in mmr_ids) == 1

    # 对照组：关掉 MMR 就是纯 top-k，4 条近重复会占满 3 个名额
    baseline = _graph(client, q="mitosis", limit=3, pool=6, mmr="false")["data"]
    topk_ids = [node["id"] for node in baseline["data"]["nodes"]]

    assert baseline["stats"]["selection"] == "top_k"
    assert sum(pid.startswith("fam") for pid in topk_ids) == 3
    assert set(mmr_ids) != set(topk_ids)


def test_mmr_remembers_the_highest_scoring_pathway(client: Any, db_engine: Any) -> None:
    """去重不能把最相关的那条挤掉 —— 那是 top-1，不是"重复"。"""
    _seed_crowded(db_engine)

    picked = _graph(client, q="mitosis", limit=3, pool=6)["data"]
    scores = [node["score"] for node in picked["data"]["nodes"]]

    assert max(scores) == picked["stats"]["relevance_max"]


def test_lambda_one_switches_mmr_off_behaviourally(client: Any, db_engine: Any) -> None:
    """λ=1 与 `mmr=false` 必须选出**同一批节点**，并列边界处也不例外。

    ⚠️ `lambda` 是 Python 保留字，只能通过 `**{...}` 传 —— HTTP 客户端不受影响。

    这条曾经失败：`mmr=false` 用的是 BM25 返回顺序的切片，而分数并列时那个顺序
    由 SQLite 执行计划决定，于是两条"关掉多样性"的路径差了 1 个通路。
    """
    _seed_crowded(db_engine)

    spec = _graph(client, q="mitosis", limit=3, pool=6, **{"lambda": 1.0})["data"]
    baseline = _graph(client, q="mitosis", limit=3, pool=6, mmr="false")["data"]

    assert spec["stats"]["mmr_lambda"] == 1.0
    assert spec["stats"]["mmr_effective"] is False
    assert {node["id"] for node in spec["data"]["nodes"]} == {
        node["id"] for node in baseline["data"]["nodes"]
    }


def test_pool_without_slack_is_reported_instead_of_faked(client: Any, db_engine: Any) -> None:
    """池子不够大时 MMR 什么也没做 —— 不能静默装作做过。"""
    _seed_crowded(db_engine)

    spec = _graph(client, q="mitosis", limit=6, pool=3)["data"]

    assert spec["stats"]["mmr_effective"] is False
    assert spec["stats"]["pool_size"] == 6  # 池被抬到 limit
    assert any("没有可选余地" in warning for warning in spec["warnings"])


def test_mmr_false_keeps_the_same_stats_schema(client: Any, db_engine: Any) -> None:
    """关掉 MMR 只是换了取值，**不能少字段**。

    真实的坑：`mmr=false` 曾只回 `selection`/`pool_size`，于是读 `mmr_lambda`
    的客户端直接 KeyError —— 而这正是不开 MMR 做对照实验的人最先读的字段。
    """
    _seed_crowded(db_engine)

    on = _graph(client, q="mitosis", limit=3, pool=6)["data"]["stats"]
    off = _graph(client, q="mitosis", limit=3, pool=6, mmr="false")["data"]["stats"]

    assert set(off) == set(on)
    assert off["selection"] == "top_k"
    assert off["mmr_stop_reason"] == "disabled"
    assert off["mmr_lambda"] == 0.6


def test_redundancy_floor_out_of_range_returns_422(client: Any, db_engine: Any) -> None:
    """floor=1 会让分母为 0，必须在入口挡住，而不是静默降级。"""
    _seed_crowded(db_engine)

    response = client.get(
        "/api/viz/search-graph",
        params={"q": "mitosis", "limit": 3, "redundancy_floor": 1.0},
    )

    assert response.status_code == 422


# --------------------------------------------------------------------------- #
# 错误与边界
# --------------------------------------------------------------------------- #
def test_unknown_query_returns_404_instead_of_empty_graph(client: Any, db_engine: Any) -> None:
    _seed(db_engine)

    response = client.get("/api/viz/search-graph", params={"q": "no-such-thing-zzz"})

    assert response.status_code == 404
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "NOT_FOUND"


def test_similarity_out_of_range_returns_422(client: Any, db_engine: Any) -> None:
    _seed(db_engine)

    response = client.get("/api/viz/search-graph", params={"q": "apoptosis", "min_similarity": 2.0})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_query_too_short_returns_422(client: Any, db_engine: Any) -> None:
    _seed(db_engine)

    response = client.get("/api/viz/search-graph", params={"q": "a"})

    assert response.status_code == 422


def test_single_hit_explains_that_no_edge_is_possible(client: Any, db_engine: Any) -> None:
    """只有 1 条命中时说"没有共享基因"是错的 —— 根本没有第二个节点。"""
    from sqlalchemy.orm import Session

    from db_models import Pathway

    with Session(db_engine) as session:
        session.add(
            Pathway(
                id="hsa99999",
                name="Solitary pathway",
                category="Test",
                organism="hsa",
                gene_count=1,
            )
        )
        session.commit()

    spec = _graph(client, q="solitary", limit=10)["data"]

    assert spec["stats"]["node_count"] == 1
    assert any("只命中了 1 条通路" in warning for warning in spec["warnings"])
    assert spec["stats"]["salience_status"] == "degenerate"


def test_pathways_without_gene_annotation_say_so(client: Any, db_engine: Any) -> None:
    """没有 KGML 基因注释时，相似度必然全为 0 —— 必须说出来，而不是画一屏孤点。"""
    from sqlalchemy.orm import Session

    from db_models import Pathway

    with Session(db_engine) as session:
        session.add_all(
            [
                Pathway(id="hsa91001", name="Ungoverned one", organism="hsa"),
                Pathway(id="hsa91002", name="Ungoverned two", organism="hsa"),
            ]
        )
        session.commit()

    spec = _graph(client, q="ungoverned", limit=10)["data"]

    assert spec["data"]["edges"] == []
    assert any("基因注释" in warning for warning in spec["warnings"])


# --------------------------------------------------------------------------- #
# P1.4 布局稳定性
# --------------------------------------------------------------------------- #
def test_second_render_reuses_the_previous_layout(client: Any, db_engine: Any) -> None:
    """同一句话连问两次，第二次必须沿用上一次的位置。

    用户感知的不是"代码里有没有缓存"，而是"我刷新了一下，图有没有跳"。
    """
    _seed(db_engine)

    first = _graph(client, q="apoptosis", limit=3)["data"]
    second = _graph(client, q="apoptosis", limit=3)["data"]

    assert first["stats"]["layout_stability"] == "fresh"
    assert second["stats"]["layout_stability"] == "incremental"
    assert second["stats"]["prior_matched"] == first["stats"]["node_count"]
    assert second["stats"]["drift_cost"] < second["stats"]["drift_budget"]

    before = {node["id"]: (node["x"], node["y"]) for node in first["data"]["nodes"]}
    after = {node["id"]: (node["x"], node["y"]) for node in second["data"]["nodes"]}
    assert set(before) == set(after)
    for key, point in before.items():
        assert abs(point[0] - after[key][0]) + abs(point[1] - after[key][1]) < 60.0


def test_stable_false_forces_a_fresh_layout(client: Any, db_engine: Any) -> None:
    """`stable=false` 是逃生口：不读也不写快照，方便对比"算法本身会画出什么"。"""
    _seed(db_engine)

    _graph(client, q="apoptosis", limit=3)
    fresh = _graph(client, q="apoptosis", limit=3, stable="false")["data"]

    assert fresh["stats"]["layout_stability"] == "fresh"
    assert fresh["stats"]["drift_cost"] is None


def test_growing_limit_keeps_old_nodes_almost_still(client: Any, db_engine: Any) -> None:
    """limit 3 → 4：多一条通路，老节点不该整体重排。

    这是 P1.4 的核心验收 —— 全新布局下同样的变化实测漂移 0.16–0.45，远超预算。
    """
    from sqlalchemy.orm import Session

    from db_models import Pathway, PathwayNode

    _seed(db_engine)
    # 第 4 条通路：与前面三条零重叠，因此不会改变已有的边，只多一个节点。
    with Session(db_engine) as session:
        session.add(
            Pathway(
                id="hsa90004",
                name="Apoptosis delta",
                category="Cellular processes",
                organism="hsa",
                gene_count=4,
            )
        )
        session.add_all(
            [
                PathwayNode(
                    pathway_id="hsa90004",
                    entry_id=str(index),
                    name=f"D{index}",
                    kegg_ids=f"hsa:{index}",
                )
                for index in range(20, 24)
            ]
        )
        session.commit()

    # ⚠️ `mmr=false` 不是为了省事：MMR 会刻意换掉 90001/90002 这对近重复
    # （Jaccard 0.8），子集里就没有边了，质量门会把它降级成条形图 —— 而条形图
    # 没有"位置"可复用，这个用例就测不到增量布局。要测的是布局，就让选择保持 top-k。
    small = _graph(client, q="apoptosis", limit=3, mmr="false")["data"]
    big = _graph(client, q="apoptosis", limit=4, mmr="false")["data"]

    assert small["stats"]["node_count"] == 3
    assert big["stats"]["node_count"] == 4
    assert big["stats"]["layout_stability"] == "incremental"
    assert big["stats"]["prior_matched"] == 3
    assert big["stats"]["drift_cost"] < big["stats"]["drift_budget"]


# --------------------------------------------------------------------------- #
# 边捆绑（P3.2）：只改画法，不改数据
# --------------------------------------------------------------------------- #
def test_bundle_turns_edge_segments_into_polylines(client: Any, db_engine: Any) -> None:
    """`bundle>0` 时连线变折线，但节点坐标与 `edges` 的端点一字不改。

    `stable=false`：两次都要走同一条冷启动布局路径。否则第二次会命中增量布局，
    坐标不同就不再能证明"捆绑没挪节点"。
    """
    _seed(db_engine)

    straight = _graph(client, q="apoptosis", limit=10, stable="false")["data"]
    bundled = _graph(client, q="apoptosis", limit=10, stable="false", bundle=0.5)["data"]

    assert straight["stats"]["edge_bundle"]["applied"] is False
    assert bundled["stats"]["edge_bundle"]["applied"] is True

    straight_x = straight["data"]["traces"][0]["x"]
    bundled_x = bundled["data"]["traces"][0]["x"]
    edge_count = len(straight["data"]["edges"])
    assert len(straight_x) == 3 * edge_count  # 两点 + 一个 None 分隔
    assert len(bundled_x) > 3 * edge_count  # 折线：多点 + 一个 None 分隔

    # 端点坐标没被移动：捆绑改的是中间走法
    for left, right in zip(straight["data"]["nodes"], bundled["data"]["nodes"], strict=True):
        assert (left["id"], left["x"], left["y"]) == (right["id"], right["x"], right["y"])
    assert straight["data"]["edges"] == bundled["data"]["edges"]


def test_bundle_out_of_range_returns_422(client: Any, db_engine: Any) -> None:
    _seed(db_engine)

    response = client.get("/api/viz/search-graph", params={"q": "apoptosis", "bundle": 1.5})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
