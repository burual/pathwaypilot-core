"""tests/test_mmr.py — MMR 子图选择的纯逻辑测试。

这里不碰数据库、不碰布局：MMR 的每个决策都能用"给定这份基因集合与分数，
应该选中哪几个"来断言。凡是需要解释"为什么选了它"的地方，都同时断言
``steps`` 里的账目（relevance / redundancy / mmr），否则测试只会锁住结论、
锁不住理由。

⚠️ 默认参数下（λ=0.6、floor=0.2）MMR 的**核心价值**是"去掉近重复"，
不是"惩罚一切相似" —— 后者会把图里的边一起消掉。第 5 条与模块文档第 5 条
对应，两个 floor 用例是这一课的可执行版本。
"""

from __future__ import annotations

import pytest

from viz.mmr import (
    DEFAULT_FLOOR,
    DEFAULT_LAMBDA,
    MMRSelection,
    select_diverse,
    topk_summary,
)
from viz.retrieval_graph import RetrievalHit, gene_jaccard

#: 同族条目的共享骨架：8 个基因。每条再加一个独有基因 → |A|=|B|=9、
#: |A∩B|=8、|A∪B|=10 → Jaccard 恰为 0.8（近重复的典型量级）。
_FAMILY = frozenset(f"g{index}" for index in range(1, 9))


def _hit(pathway_id: str, score: float, genes: frozenset[str]) -> RetrievalHit:
    return RetrievalHit(pathway_id=pathway_id, name=pathway_id, score=score, genes=genes)


def _family_hit(index: int, score: float) -> RetrievalHit:
    """同族第 ``index`` 条：共享骨架 + 一个独有基因。"""
    return _hit(f"fam{index}", score, _FAMILY | {f"u{index}"})


def _lonely_hit(index: int, score: float) -> RetrievalHit:
    """与任何条目零重叠的独立条目。"""
    return _hit(f"sol{index}", score, frozenset(f"z{index}_{slot}" for slot in range(5)))


#: 5 条近重复（分数 1.00 → 0.88）+ 3 条互不相同（0.85）。
#: top-4 全是同族；MMR 应该只留 1 条同族、其余换成独立条目。
_CROWDED = [
    _family_hit(1, 1.00),
    _family_hit(2, 0.97),
    _family_hit(3, 0.94),
    _family_hit(4, 0.91),
    _family_hit(5, 0.88),
    _lonely_hit(1, 0.85),
    _lonely_hit(2, 0.85),
    _lonely_hit(3, 0.85),
]


# --------------------------------------------------------------------------- #
# 核心行为：MMR 与 top-k 的差别
# --------------------------------------------------------------------------- #
def test_mmr_drops_near_duplicates_that_topk_would_keep() -> None:
    """这是 P1.2 存在的唯一理由：同族条目不该占满画面。"""
    selection = select_diverse(_CROWDED, k=4)

    chosen = [hit.pathway_id for hit in selection.hits]
    assert chosen[0] == "fam1"  # 最高分无条件入选
    # 后三位里有 2 条独立条目，且同族只剩 1 条
    assert sum(pid.startswith("fam") for pid in chosen) == 1
    assert sum(pid.startswith("sol") for pid in chosen) == 3
    # 对照组：纯 top-k 会拿 4 条同族
    assert selection.topk_overlap == 1
    assert selection.effective is True
    assert selection.stop_reason == "k_reached"


def test_selection_reports_why_each_node_was_picked() -> None:
    """账目要能解释结论：第二轮的 redundancy 必须等于 0.8 折过 floor 后的值。"""
    selection = select_diverse(_CROWDED, k=4)

    first = selection.steps[0]
    assert first.redundancy == 0.0  # 首轮没有已选集合
    assert first.mmr == pytest.approx(DEFAULT_LAMBDA * first.relevance)

    n = len(selection.steps)
    assert [step.step for step in selection.steps] == list(range(n))
    # 每轮的 mmr 都必须能由 relevance / redundancy 复算出来
    for step in selection.steps:
        expected = DEFAULT_LAMBDA * step.relevance - (1 - DEFAULT_LAMBDA) * step.redundancy
        assert step.mmr == pytest.approx(expected, abs=1e-3)


def test_rejected_hits_explain_why_they_lost() -> None:
    selection = select_diverse(_CROWDED, k=4)

    rejected = {item.pathway_id: item for item in selection.rejected}
    assert len(rejected) == 4
    # 被挤掉的 4 条同族：冗余度（折过 floor）都是 0.75
    for pid in ("fam2", "fam3", "fam4", "fam5"):
        assert rejected[pid].redundancy == pytest.approx(0.75, abs=1e-6)
        assert rejected[pid].reason == "k_full"


def test_diversity_is_measured_on_raw_overlap_not_the_penalised_matrix() -> None:
    """`diversity_before/after` 是"平均两两 Jaccard"的字面意思。

    若误用折过 floor 的矩阵，``diversity_before`` 会偏小 —— 这个测试就是防止
    有人把两个矩阵合并成一个。
    """
    selection = select_diverse(_CROWDED, k=4)

    family_pairs = 10  # C(5,2)
    all_pairs = 28  # C(8,2)
    assert selection.diversity_before == pytest.approx(family_pairs * 0.8 / all_pairs, abs=1e-6)
    assert selection.diversity_after == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# λ 的两个极端：退化行为必须可预测
# --------------------------------------------------------------------------- #
def test_lambda_one_reproduces_top_k_exactly() -> None:
    selection = select_diverse(_CROWDED, k=4, lambda_=1.0)

    assert [hit.pathway_id for hit in selection.hits] == ["fam1", "fam2", "fam3", "fam4"]
    assert selection.topk_overlap == 4
    assert selection.effective is False  # 什么都没改变，不能冒领功劳


def test_lambda_one_breaks_ties_by_id_exactly_like_top_k() -> None:
    """λ=1 与 `mmr=false` 必须选出**同一个集合**，并列处也不例外。

    ⚠️ 这条是实测打出来的：枢纽度 tie-break 在 λ=1 时仍然生效，于是 19 条候选、
    12 个名额的 `pathway` 查询上，`lambda=1` 与 `mmr=false` 差了 1 个节点 ——
    用户关掉多样性却得到了另一张图。
    """
    pool = [
        _hit("aaa", 1.0, frozenset({"g1"})),
        _hit("bbb", 1.0, frozenset({"g2"})),
        _hit("ccc", 1.0, frozenset({"g1", "g2"})),  # 枢纽度最高，但 id 最大
    ]

    pure = select_diverse(pool, k=1, lambda_=1.0)
    assert pure.hits[0].pathway_id == "aaa"  # 与 top-k（id 序）一致
    assert pure.effective is False

    # λ<1 时多样性参与，枢纽度才允许打破并列
    diverse = select_diverse(pool, k=1, lambda_=0.6)
    assert diverse.hits[0].pathway_id == "ccc"


def test_lambda_zero_maximises_diversity() -> None:
    """λ=0 时第二轮就会挑"离已选集合最远"的那条，与分数无关。"""
    pool = [
        _family_hit(1, 1.00),
        _family_hit(2, 0.99),
        _family_hit(3, 0.98),
        _lonely_hit(1, 0.01),
    ]

    selection = select_diverse(pool, k=2, lambda_=0.0)

    assert [hit.pathway_id for hit in selection.hits] == ["fam1", "sol1"]


# --------------------------------------------------------------------------- #
# floor：结构关联 ≠ 信息重复
# --------------------------------------------------------------------------- #
def test_floor_zero_is_textbook_mmr() -> None:
    """floor=0 必须严格退化为标准公式，否则这个参数就不可信。"""
    pool = [_family_hit(1, 1.00), _family_hit(2, 0.97)]

    selection = select_diverse(pool, k=2, redundancy_floor=0.0)

    # 标准 MMR 下第二轮的惩罚就是原始 Jaccard 0.8
    assert selection.steps[1].redundancy == pytest.approx(0.8, abs=1e-6)
    assert selection.diversity_after == pytest.approx(0.8, abs=1e-6)


def test_similarity_below_floor_is_not_penalised() -> None:
    """低于重复下限的相似度一律不扣分 —— 这类通路"相关"，但不"重复"。"""
    pool = [
        _hit("a", 0.9, frozenset({"x1", "x2"})),
        _hit("b", 0.9, frozenset({"y1", "y2"})),
    ]

    # 用自定义相似度精确控制输入，避免依赖 Jaccard 的整数比
    low = select_diverse(pool, k=2, redundancy_floor=0.2, similarity=lambda _, __: 0.15)
    assert low.steps[1].redundancy == 0.0

    # floor=0 时同一个相似度要全额计入
    strict = select_diverse(pool, k=2, redundancy_floor=0.0, similarity=lambda _, __: 0.15)
    assert strict.steps[1].redundancy == pytest.approx(0.15)

    # 折过 floor 之后按剩余区间线性拉伸
    mid = select_diverse(pool, k=2, redundancy_floor=0.1, similarity=lambda _, __: 0.55)
    assert mid.steps[1].redundancy == pytest.approx(0.5)


def test_floor_above_edge_threshold_keeps_structure() -> None:
    """floor 必须高于建边阈值，否则去重会把边一起消掉（模块文档第 5 条）。

    这条用真实量级复现事故现场：Jaccard 0.11 的两条通路在
    ``retrieval_graph`` 里会连边（阈值 0.08）。floor=0 时它们被判成冗余、
    只留一条；floor=0.2 时判成"结构相关但不重复"，两条都留。
    """
    left = _hit("left", 0.9, frozenset({"g1", "g2", "g3", "g4", "g5", "g6"}))
    right = _hit("right", 0.9, frozenset({"g1", "g4", "g7", "g8", "g9", "g10"}))
    assert gene_jaccard(left.genes, right.genes) == pytest.approx(2 / 10)

    hmm = select_diverse([left, right], k=2, redundancy_floor=0.0)
    assert hmm.steps[1].redundancy == pytest.approx(0.2, abs=1e-6)

    ok = select_diverse([left, right], k=2, redundancy_floor=0.2)
    assert ok.steps[1].redundancy == 0.0


# --------------------------------------------------------------------------- #
# τ：提前停
# --------------------------------------------------------------------------- #
def test_threshold_stops_on_low_relevance_high_overlap() -> None:
    """低相关 + 几乎完全重复 = 加了也没信息，该停。"""
    duplicate = _hit("dup", 0.2, _FAMILY)
    anchor = _hit("anchor", 1.0, _FAMILY)

    selection = select_diverse([anchor, duplicate], k=5)

    assert [hit.pathway_id for hit in selection.hits] == ["anchor"]
    assert selection.stop_reason == "below_threshold"
    assert selection.rejected[0].reason == "below_threshold"
    # MMR = 0.6·0.2 − 0.4·1.0 < 0
    assert selection.steps[0].mmr > 0


def test_first_node_is_always_selected_even_at_the_threshold_ceiling() -> None:
    """τ 的语义对空集不成立：图不能为空，否则整个端点会返回一张空画布。"""
    selection = select_diverse(_CROWDED, k=4, threshold=DEFAULT_LAMBDA)

    assert len(selection.hits) == 1
    assert selection.stop_reason == "below_threshold"


def test_threshold_zero_never_cuts_a_merely_average_candidate() -> None:
    """τ=0 只拒绝边际收益为负的候选；分数正常时不该提前停。"""
    selection = select_diverse(_CROWDED, k=4, threshold=0.0)

    assert selection.stop_reason == "k_reached"


# --------------------------------------------------------------------------- #
# 边界与契约
# --------------------------------------------------------------------------- #
def test_pool_smaller_than_k_is_exhausted_and_not_called_mmr() -> None:
    selection = select_diverse(_CROWDED[:3], k=10)

    assert len(selection.hits) == 3
    assert selection.stop_reason == "exhausted"
    assert selection.effective is False
    assert selection.diversity_after is not None


def test_empty_pool_and_zero_k() -> None:
    empty = select_diverse([], k=5)
    assert empty.hits == ()
    assert empty.stop_reason == "exhausted"
    assert empty.diversity_before is None

    none = select_diverse(_CROWDED, k=0)
    assert none.hits == ()
    assert none.stop_reason == "empty"


def test_single_hit_has_no_pairwise_diversity() -> None:
    """`None` ≠ 0：一个节点"没有可比的对"，不是"完全不相似"。"""
    selection = select_diverse(_CROWDED[:1], k=5)

    assert selection.diversity_before is None
    assert selection.diversity_after is None


def test_result_is_independent_of_input_order() -> None:
    """输入乱序不改变结果（并列时也按内容 tie-break，不按数组下标）。"""
    forward = select_diverse(_CROWDED, k=4)
    backward = select_diverse(list(reversed(_CROWDED)), k=4)

    assert [hit.pathway_id for hit in forward.hits] == [hit.pathway_id for hit in backward.hits]


def test_zero_similarity_pool_degrades_to_relevance_order() -> None:
    """没有基因注释时相似度恒为 0，MMR 无从去重 —— 必须承认自己等于 top-k。"""
    pool = [
        _hit("a", 0.9, frozenset()),
        _hit("b", 0.7, frozenset()),
        _hit("c", 0.5, frozenset()),
    ]

    selection = select_diverse(pool, k=2)

    assert [hit.pathway_id for hit in selection.hits] == ["a", "b"]
    assert selection.effective is False


def test_duplicate_scores_are_broken_by_structure_not_by_array_position() -> None:
    """BM25 并列很常见。并列时用枢纽度（行和）做 tie-break，而不是输入顺序。"""
    # 三条同分；只有 `hub` 与另外两条都有重叠
    hub = _hit("hub", 1.0, frozenset({"g1", "g2", "g3", "g4"}))
    left = _hit("left", 1.0, frozenset({"g1", "g2"}))
    right = _hit("right", 1.0, frozenset({"g3", "g4"}))

    selection = select_diverse([left, right, hub], k=1)

    assert selection.hits[0].pathway_id == "hub"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"k": -1}, "k 不能为负"),
        ({"k": 2, "lambda_": 1.5}, "lambda 必须在"),
        ({"k": 2, "lambda_": -0.1}, "lambda 必须在"),
        ({"k": 2, "threshold": 0.9}, "threshold 必须在"),
        ({"k": 2, "threshold": -0.1}, "threshold 必须在"),
        ({"k": 2, "redundancy_floor": 1.0}, "redundancy_floor 必须在"),
        ({"k": 2, "redundancy_floor": -0.5}, "redundancy_floor 必须在"),
    ],
)
def test_invalid_parameters_raise(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        select_diverse(_CROWDED, **kwargs)


def test_nan_score_is_rejected_instead_of_silently_treated_as_zero() -> None:
    pool = [_hit("a", float("nan"), frozenset()), _hit("b", 0.5, frozenset())]

    with pytest.raises(ValueError, match="NaN"):
        select_diverse(pool, k=1)


def test_out_of_range_score_is_clamped_not_rescaled() -> None:
    """钳位只防越界，不做缩放 —— 缩放会在小池子里造出假零点。"""
    pool = [_hit("a", 1.4, frozenset()), _hit("b", 0.5, frozenset())]

    selection = select_diverse(pool, k=1)

    assert selection.steps[0].relevance == 1.0


# --------------------------------------------------------------------------- #
# 统计摘要（直接并入 VizSpec.stats）
# --------------------------------------------------------------------------- #
def test_summary_carries_every_field_the_router_needs() -> None:
    selection = select_diverse(_CROWDED, k=4)

    summary = selection.summary()
    assert summary["selection"] == "mmr"
    assert summary["pool_size"] == 8
    assert summary["selected"] == 4
    assert summary["mmr_stop_reason"] == "k_reached"
    assert summary["mmr_effective"] is True
    assert summary["mmr_redundancy_floor"] == DEFAULT_FLOOR
    assert summary["diversity_before"] is not None
    assert summary["mmr_dropped"] == 4


def test_selection_is_immutable() -> None:
    """结果对象是 frozen dataclass：路由与测试都不该能就地改它。"""
    selection: MMRSelection = select_diverse(_CROWDED, k=4)

    with pytest.raises(AttributeError):
        selection.hits = ()  # type: ignore[misc]


def test_topk_summary_has_exactly_the_same_field_set() -> None:
    """关闭 MMR 时 stats 字段不能少一个。

    否则调用方必须先判断 `selection` 再决定读哪些键 —— 漏判就是一个 500。
    这不是假设：`mmr=false` 上真的踩过 `KeyError: 'mmr_lambda'`。
    """
    baseline = topk_summary(_CROWDED, k=4)
    selection = select_diverse(_CROWDED, k=4)

    assert set(baseline) == set(selection.summary())
    assert baseline["selection"] == "top_k"
    assert baseline["mmr_stop_reason"] == "disabled"
    assert baseline["mmr_effective"] is False
    # "与 top-k 完全一致"是字面事实，不是缺省值
    assert baseline["mmr_topk_overlap"] == baseline["selected"]
    # 不开 MMR 时最该对照的就是多样性数字，所以照常计算
    assert baseline["diversity_before"] == selection.summary()["diversity_before"]


def test_topk_summary_on_empty_pool() -> None:
    summary = topk_summary([], k=5)

    assert summary["selected"] == 0
    assert summary["diversity_before"] is None
    assert summary["diversity_after"] is None
