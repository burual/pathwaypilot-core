"""tests/test_salience.py — 相关性守恒映射（P1.1）的纯函数测试。

不碰数据库、不碰 HTTP：这一层是"输入分数 → 输出视觉编码"的纯映射，
所有性质都可以直接断言（单调性、秩相关、退化处理）。
"""

from __future__ import annotations

import dataclasses
import random
from itertools import pairwise

import pytest

from viz.salience import (
    DEFAULT_POLICY,
    SPEARMAN_MIN,
    SaliencePolicy,
    assign_salience,
    broken_channels,
    conservation,
    normalize_scores,
    spearman_rank,
    visual_salience,
)


def _random_scores(count: int, seed: int = 7) -> list[float]:
    rng = random.Random(seed)
    return [round(rng.random(), 4) for _ in range(count)]


# --------------------------------------------------------------------------- #
# 归一化与秩
# --------------------------------------------------------------------------- #
def test_normalize_scores_maps_extremes_to_zero_and_one() -> None:
    assert normalize_scores([2.0, 4.0, 6.0]) == [0.0, 0.5, 1.0]


def test_normalize_scores_uses_midpoint_when_all_equal() -> None:
    """全同分不能压成 0 或 1：那会让一屏节点全变最小点或全撑到最大。"""
    assert normalize_scores([3.0, 3.0, 3.0]) == [0.5, 0.5, 0.5]


def test_spearman_is_exactly_one_for_monotone_transforms() -> None:
    """秩相关只承诺"顺序不变"，对 sqrt/log 这类单调变换必须给 1.0。"""
    scores = [0.1, 0.2, 0.5, 1.0, 2.0]
    assert spearman_rank(scores, [value**0.5 for value in scores]) == pytest.approx(1.0)
    assert spearman_rank(scores, [1.0 - value for value in scores]) == pytest.approx(-1.0)


def test_spearman_uses_average_rank_for_ties() -> None:
    """并列值取平均秩：否则同分节点的先后取决于排序稳定性，凭空造出顺序。"""
    assert spearman_rank([1.0, 1.0, 2.0], [5.0, 5.0, 9.0]) == pytest.approx(1.0)


def test_spearman_returns_none_instead_of_zero_when_undefined() -> None:
    """``None`` = 测不出来；``0.0`` = 测出来没有相关。两者不能混。"""
    assert spearman_rank([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert spearman_rank([1.0, 2.0], [1.0, 2.0]) is None  # 样本 < 3


def test_spearman_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="长度不一致"):
        spearman_rank([1.0, 2.0, 3.0], [1.0, 2.0])


# --------------------------------------------------------------------------- #
# 四个通道必须同向
# --------------------------------------------------------------------------- #
def test_all_four_channels_are_monotone_in_relevance() -> None:
    scores = _random_scores(60)
    saliences = assign_salience(scores, label_top_n=15)

    order = sorted(range(len(scores)), key=lambda index: scores[index])
    for previous, current in pairwise(order):
        # 相关性更高的节点：不小于、更靠上、更不透明
        assert saliences[current].size >= saliences[previous].size
        assert saliences[current].opacity >= saliences[previous].opacity
        assert saliences[current].z_order >= saliences[previous].z_order
        # 标签是"前缀"：拿到了就不能比它更相关的节点没拿到
        assert not (saliences[previous].label_shown and not saliences[current].label_shown)


def test_sizes_use_sqrt_so_area_tracks_relevance() -> None:
    """面积才是人眼感知"量"的通道，所以半径按 sqrt 而不是线性缩放。"""
    saliences = assign_salience([0.0, 1.0], label_top_n=0)
    assert saliences[0].size == pytest.approx(DEFAULT_POLICY.size_min)
    assert saliences[1].size == pytest.approx(DEFAULT_POLICY.size_max)


def test_salience_stays_within_declared_ranges() -> None:
    saliences = assign_salience(_random_scores(40), label_top_n=8)
    for item in saliences:
        assert DEFAULT_POLICY.size_min <= item.size <= DEFAULT_POLICY.size_max
        assert DEFAULT_POLICY.opacity_min <= item.opacity <= DEFAULT_POLICY.opacity_max


def test_label_quota_goes_to_the_most_relevant_nodes() -> None:
    scores = [0.1, 0.9, 0.5, 0.7]
    saliences = assign_salience(scores, label_top_n=2)
    assert [item.label_shown for item in saliences] == [False, True, False, True]


def test_label_top_n_zero_and_over_count_are_both_safe() -> None:
    assert not any(item.label_shown for item in assign_salience([0.1, 0.5], label_top_n=0))
    assert all(item.label_shown for item in assign_salience([0.1, 0.5], label_top_n=99))


def test_assign_salience_rejects_negative_label_quota() -> None:
    with pytest.raises(ValueError, match="label_top_n"):
        assign_salience([0.1, 0.2], label_top_n=-1)


# --------------------------------------------------------------------------- #
# 守恒体检：软指标 + 硬门禁
# --------------------------------------------------------------------------- #
def test_conservation_passes_on_a_large_batch() -> None:
    scores = _random_scores(80)
    report = conservation(scores, assign_salience(scores, label_top_n=20))
    assert report.status == "ok"
    assert report.passed is True
    assert report.spearman is not None and report.spearman >= SPEARMAN_MIN


def test_weighted_spearman_can_hide_a_single_channel_inversion() -> None:
    """回归：加权标量会**稀释单通道反转**，所以门禁不能只靠 Spearman。

    构造一个尺寸占绝对权重的策略（0.9 / 0.1）：把透明度整体反向之后，尺寸
    通道仍然主导，加权 Spearman 依旧在 0.8 以上"看起来达标"，而透明度的语义
    已经完全反过来（越不重要越显眼）。逐对单调性检查必须当场抓住它。
    """
    scores = _random_scores(40)
    size_heavy = SaliencePolicy(weight_size=0.9, weight_opacity=0.1)
    saliences = assign_salience(scores, label_top_n=10)
    inverted = [dataclasses.replace(item, opacity=1.35 - item.opacity) for item in saliences]

    soft = spearman_rank(scores, visual_salience(inverted, size_heavy))
    assert soft is not None and soft > SPEARMAN_MIN  # 软指标被"骗"过去了

    assert broken_channels(scores, inverted) == ("opacity",)
    report = conservation(scores, inverted, size_heavy)
    assert report.status == "violated"
    assert report.passed is False
    assert report.broken_channels == ("opacity",)
    assert "opacity" in report.reason


def test_inverted_size_is_caught_too() -> None:
    scores = _random_scores(30)
    saliences = assign_salience(scores, label_top_n=5)
    inverted = [dataclasses.replace(item, size=28.0 - item.size) for item in saliences]
    assert broken_channels(scores, inverted) == ("size",)
    assert conservation(scores, inverted).status == "violated"


def test_all_equal_scores_report_degenerate_not_failure() -> None:
    """全部同分不是"失败"，是"没有顺序可守恒"——这里映射确实退化了。"""
    report = conservation([1.0] * 6, assign_salience([1.0] * 6, label_top_n=2))
    assert report.status == "degenerate"
    assert report.passed is False  # 测不出 ≠ 通过
    assert report.spearman is None
    assert "统一值" in report.reason


def test_two_nodes_with_distinct_scores_are_degenerate_for_sampling_reasons_only() -> None:
    """回归：n=2 时映射其实正常工作，不能说"尺寸已退化为统一值"。

    两种 degenerate 混为一谈会让上层写出假警告——比不给警告更误导。
    """
    scores = [1.0, 0.4]
    saliences = assign_salience(scores, label_top_n=2)
    assert saliences[0].size > saliences[1].size  # 映射生效
    report = conservation(scores, saliences)
    assert report.status == "degenerate"
    assert "样本不足" in report.reason
    assert "统一值" not in report.reason


def test_conservation_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="长度不一致"):
        conservation([1.0, 2.0, 3.0], assign_salience([1.0, 2.0], label_top_n=0))


# --------------------------------------------------------------------------- #
# 策略参数
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kwargs",
    [
        {"opacity_min": -0.1},
        {"opacity_min": 0.9, "opacity_max": 0.5},
        {"size_min": 0.0},
        {"size_max": 3.0, "size_min": 5.0},
        {"weight_size": -1.0},
        {"weight_size": 0.0, "weight_opacity": 0.0, "weight_label": 0.0},
    ],
)
def test_policy_rejects_impossible_ranges(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SaliencePolicy(**kwargs)


def test_custom_weights_change_the_composite_but_not_the_gate() -> None:
    """权重可调，但"不能反向"这条底线与权重无关。"""
    scores = _random_scores(30)
    saliences = assign_salience(scores, label_top_n=6)
    no_label_policy = SaliencePolicy(weight_label=0.0)
    report = conservation(scores, saliences, no_label_policy)
    assert report.status == "ok"
    assert report.spearman is not None and report.spearman >= SPEARMAN_MIN


def test_tie_breaker_decides_label_quota_within_equal_scores() -> None:
    """并列分数下标签给谁：默认按输入顺序，传 tie_breaker 则按它优先。

    BM25 经常把一批文档归一化成同一个分数（真实数据里 6 条命中 5 条并列），
    此时"谁先拿到标签"必须是一条可解释的规则，而不是输入顺序的副作用。
    """
    scores = [1.0, 0.9, 0.9, 0.9]
    default = assign_salience(scores, label_top_n=3)
    assert [item.label_shown for item in default] == [True, True, True, False]

    by_breaker = assign_salience(scores, label_top_n=3, tie_breaker=[0, 1, 5, 9])
    assert [item.label_shown for item in by_breaker] == [True, False, True, True]


def test_tie_breaker_length_must_match_scores() -> None:
    with pytest.raises(ValueError, match="tie_breaker"):
        assign_salience([0.1, 0.2], label_top_n=1, tie_breaker=[1.0])


def test_label_channel_never_inverts_across_distinct_scores() -> None:
    """标签守恒由硬门禁保证：低相关节点不得比高相关节点先拿到标签。"""
    scores = [0.2, 0.9, 0.5, 0.9, 0.1]
    saliences = assign_salience(scores, label_top_n=2, tie_breaker=[0, 7, 0, 3, 9])
    assert broken_channels(scores, saliences) == ()
    # 两个并列最高分拿到了名额（tie_breaker 更大的排前面），低相关的一个都没有
    assert [item.label_shown for item in saliences] == [False, True, False, True, False]
