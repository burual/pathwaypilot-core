"""tests/test_bench_cold_start.py — 「首次惩罚」判定的逻辑。

`eval/bench_cold_start.py` 本身是**测量**脚本，绝对时间随机器浮动，所以它不做断言。
但其中 `compare_first_vs_warm` 是个纯函数：给定「首次 miss」与若干次「热 miss」，
它必须输出一个确定的判定。这个判定是整条证据链的结论句 —— 判反了，文档就会写
「没有首次惩罚」而实际有。所以逻辑本身要钉住。

三条边界：

* 差值小于热 miss 自身抖动 → 噪声，不算惩罚（**不能**把 60ms 的抖动说成开销）；
* 差值明显超过抖动 → 算惩罚（宁可多报一次假警报，也不要把一次性开销说成噪声）；
* 一次热 miss 都没有 → 直接报错。没有基准就没有结论，返回 0 会被读成"测过了"。
"""

from __future__ import annotations

import pytest

from eval.bench_cold_start import PENALTY_TOLERANCE_MS, compare_first_vs_warm


def test_delta_within_spread_is_noise() -> None:
    # 热 miss 跨度 100ms，首次比中位慢 70ms —— 落在抖动里，不能声称有惩罚。
    verdict = compare_first_vs_warm(920.0, [800.0, 850.0, 900.0])
    assert verdict["warm_median_ms"] == 850.0
    assert verdict["warm_spread_ms"] == 100.0
    assert verdict["delta_ms"] == 70.0
    assert verdict["penalty"] is False


def test_delta_beyond_spread_is_penalty() -> None:
    verdict = compare_first_vs_warm(1100.0, [800.0, 850.0, 900.0])
    assert verdict["penalty"] is True


def test_flat_warm_samples_fall_back_to_floor_tolerance() -> None:
    # 跨度 0 时不能把容差也算成 0：那样任何 1ms 差异都会被判成"惩罚"。
    verdict = compare_first_vs_warm(860.0, [840.0, 840.0, 840.0])
    assert verdict["warm_spread_ms"] == 0.0
    assert verdict["tolerance_ms"] == PENALTY_TOLERANCE_MS
    assert verdict["penalty"] is False


def test_faster_first_is_not_penalty() -> None:
    # 首次比热 miss 还快，显然是噪声；负差值不能被当成"惩罚"。
    verdict = compare_first_vs_warm(700.0, [800.0, 850.0, 900.0])
    assert verdict["delta_ms"] == -150.0
    assert verdict["penalty"] is False


def test_no_warm_samples_is_an_error() -> None:
    with pytest.raises(ValueError):
        compare_first_vs_warm(900.0, [])
