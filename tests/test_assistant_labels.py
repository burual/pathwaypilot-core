"""代理标注的完整性检查。

这些测试不能证明标注"对"，只能证明标注"没漏"：每条候选都有等级、客观 query
没被误标、造池漏掉的目标通路确实补进来了。标注是否可信仍需人工抽检。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval.assistant_labels import GOLD, GOLD_EXTRAS, build_labels

ROOT = Path(__file__).resolve().parents[1]


def test_every_manual_query_has_gold_rules() -> None:
    queries = [
        json.loads(line)
        for line in (ROOT / "eval" / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    manual = {str(q["qid"]) for q in queries if q.get("label_source") != "objective"}
    assert set(GOLD) == manual
    assert set(GOLD_EXTRAS) <= manual


def test_gold_grades_in_range() -> None:
    for qid, grades in GOLD.items():
        for docid, grade in grades.items():
            assert docid.startswith("hsa"), (qid, docid)
            assert grade in (0, 1, 2), (qid, docid, grade)


def test_unanswerable_queries_are_all_zero() -> None:
    assert GOLD["q49"] == {}
    assert GOLD["q50"] == {}


def test_every_non_unanswerable_query_has_a_positive() -> None:
    for qid, grades in GOLD.items():
        if qid in ("q49", "q50"):
            continue
        assert any(g > 0 for g in grades.values()), qid


def test_build_labels_fills_zero_and_skips_objective() -> None:
    pool: list[dict[str, Any]] = [
        {
            "qid": "q01",
            "label_source": "manual",
            "candidates": [{"id": "hsa04115"}, {"id": "hsa04010"}],
        },
        {
            "qid": "q35",
            "label_source": "objective",
            "candidates": [{"id": "hsa03440"}],
        },
    ]
    out = build_labels(pool)
    assert set(out) == {"q01"}
    assert out["q01"]["hsa04115"] == 2
    assert out["q01"]["hsa04010"] == 0


@pytest.mark.parametrize("qid", sorted(GOLD_EXTRAS))
def test_gold_extras_have_positive_grade(qid: str) -> None:
    assert any(g > 0 for g in GOLD_EXTRAS[qid].values())
    assert set(GOLD_EXTRAS[qid]) <= set(GOLD[qid])


def test_real_pool_is_fully_covered() -> None:
    """pool.jsonl 是生成物，CI 里可能没有；有就检查，没有就跳过。"""
    path = ROOT / "eval" / "pool.jsonl"
    if not path.exists():
        pytest.skip("pool.jsonl 未生成")
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    labels = build_labels(rows)
    for qid, grades in labels.items():
        expected = {str(c["id"]) for c in next(r for r in rows if r["qid"] == qid)["candidates"]}
        expected |= set(GOLD_EXTRAS.get(qid, {}))
        assert set(grades) == expected, qid
