"""抽检第二意见的诚信边界与可复现性测试。

钉住三件事：
1. 抽样固定种子可复现、分层配额正确；
2. 第二意见文件绝不冒充人工金标（manifest 显式声明）；
3. 判据/等级完整、等级合法、与抽样集一致。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from eval.gold_review import RATIONALES, REVIEW, REVIEWER
from eval.sample_gold import SAMPLE_SEED, STRATA_QUOTA, sample

_EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"


def _load_queries() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (_EVAL_DIR / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_sample_is_reproducible_and_stratified() -> None:
    queries = _load_queries()
    first = sample(queries)
    assert first == sample(queries)  # 固定种子
    assert len(first) == 20
    strata = {q["qid"]: q["stratum"] for q in queries}
    counts = Counter(strata[qid] for qid in first)
    assert dict(counts) == STRATA_QUOTA
    assert SAMPLE_SEED == 20261204


def test_sample_sheet_has_no_grades() -> None:
    """审阅表不能带等级，否则复核就是抄答案。"""
    sheet = json.loads((_EVAL_DIR / "gold_sample.json").read_text(encoding="utf-8"))
    for row in sheet["queries"]:
        assert "grade" not in row
        for cand in row["candidates"]:
            assert "grade" not in cand and "auto_grade" not in cand


def test_gold_manifest_denies_human_gold() -> None:
    manifest = json.loads((_EVAL_DIR / "gold_manifest.json").read_text(encoding="utf-8"))
    assert manifest["reviewer"] == REVIEWER == "ai-review"
    assert manifest["is_human_gold"] is False
    assert "不可用于" in manifest["disclaimer"] or "非人工金标" in manifest["disclaimer"]


def test_gold_labels_are_legal_and_cover_sample() -> None:
    rows = [
        json.loads(line)
        for line in (_EVAL_DIR / "gold.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sampled = set(sample(_load_queries()))
    assert {r["qid"] for r in rows} <= sampled
    assert all(r["grade"] in (0, 1, 2) for r in rows)
    # 每行都在抽样集内，且 q50 不可答不带正例
    assert not any(r["qid"] == "q50" and r["grade"] > 0 for r in rows)


def test_review_has_rationale_for_every_scored_query() -> None:
    # q50 不可答全 0，REVIEW 不列正例，但 RATIONALES 仍要写明理由
    assert set(REVIEW) <= set(RATIONALES)
    assert set(RATIONALES) - set(REVIEW) == {"q50"}
    assert len(REVIEW) == 19


@pytest.mark.parametrize("qid", ["q35", "q39"])
def test_gene_queries_match_kgml_fact(qid: str) -> None:
    # 基因通道等级必须来自节点表客观事实，不是主观判断
    expected = {
        "q35": {"hsa03440", "hsa03460", "hsa04120"},
        "q39": {"hsa04550", "hsa04630"},
    }[qid]
    assert set(REVIEW[qid]) == expected
