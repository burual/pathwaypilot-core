"""tests/test_retrieval_eval.py — 标注集工件（指标 / 池子 / qrels 读写）。

为什么这些要进 pytest 而不是"跑一下看看"：标注集是**后面所有检索改动的裁判**。
裁判自己算错分，P2 的每一次 A/B 都白做。所以把三件事钉死：

1. 指标的算术 —— 用能心算的例子（DCG 3.5、AP 0.5），不靠"看起来差不多"；
2. `None` 与 `0.0` 的区别 —— 没有样本和测了得零分，在决策上是两回事；
3. 池子的两条硬约束 —— 池必须填满（分母太小会让 NDCG 失去意义），
   且 `probe` 绝不能污染基线 run（那等于偷偷给 BM25 加同义词表）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from db_models import Pathway, PathwayNode
from eval.build_pool import build_pool, load_queries
from eval.metrics import (
    average_precision_at_k,
    dcg,
    evaluate,
    load_qrels,
    load_run,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from repositories.pathway_search_repository import PathwaySearchRepository


# --------------------------------------------------------------------------- #
# 1. 指标算术
# --------------------------------------------------------------------------- #
def test_dcg_uses_exponential_gain_and_log_discount() -> None:
    # 3/log2(2) + 0/log2(3) + 1/log2(4) = 3 + 0 + 0.5
    assert dcg([2, 0, 1], 3) == pytest.approx(3.5)


def test_ndcg_is_one_for_the_ideal_ordering() -> None:
    assert ndcg_at_k(["a", "b"], {"a": 2, "b": 0}, 2) == 1.0


def test_ndcg_is_zero_when_the_only_relevant_doc_is_pushed_out() -> None:
    assert ndcg_at_k(["b", "c"], {"a": 2, "b": 0}, 2) == 0.0


def test_ndcg_returns_none_when_qrels_has_no_positive_grade() -> None:
    """不可答 query 的理想 DCG 为 0；不能返回 0.0（那会被读成"测了得零分"）。"""
    assert ndcg_at_k(["a"], {"a": 0}, 10) is None


def test_graded_relevance_makes_order_matter() -> None:
    """把 2 分挤到第 2 位、1 分放第 1 位，必须掉分 —— 否则等级就是摆设。"""
    perfect = ndcg_at_k(["a", "b"], {"a": 2, "b": 1}, 2)
    swapped = ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, 2)
    assert perfect is not None and swapped is not None
    assert perfect > swapped


def test_recall_counts_grade_one_as_relevant() -> None:
    # 指标统一 round 到 4 位，比较时留同量级的容差
    assert recall_at_k(["a", "b"], {"a": 1, "b": 1, "c": 2}, 2) == pytest.approx(2 / 3, abs=1e-4)


def test_mrr_distinguishes_zero_from_no_sample() -> None:
    """前 k 条全不相关是**测过的 0**；没有正例才是 None。"""
    assert mrr_at_k(["x", "y"], {"a": 1}, 2) == 0.0
    assert mrr_at_k(["x"], {}, 2) is None
    assert mrr_at_k(["x", "a"], {"a": 1}, 2) == 0.5


def test_average_precision_normalises_by_min_relevant_and_k() -> None:
    # 命中 a（1/1）、b（2/2）→ 1.0，除以 min(2, 3) = 2
    assert average_precision_at_k(["a", "b"], {"a": 1, "b": 1}, 3) == 1.0
    # 只命中 1 个、相关共 2 个 → 0.5
    assert average_precision_at_k(["a", "x"], {"a": 1, "b": 1}, 2) == 0.5


# --------------------------------------------------------------------------- #
# 2. 文件读写
# --------------------------------------------------------------------------- #
def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    return path


def test_load_qrels_last_write_wins(tmp_path: Path) -> None:
    """标注工具支持改判，导出文件里会留历史行；后写的覆盖先写的。"""
    path = _write(
        tmp_path / "qrels.jsonl",
        [
            {"qid": "q01", "docid": "hsa04115", "grade": 1},
            {"qid": "q01", "docid": "hsa04115", "grade": 2},
        ],
    )
    assert load_qrels(path) == {"q01": {"hsa04115": 2}}


def test_load_qrels_rejects_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "qrels.jsonl"
    path.write_text('{"qid": "q01"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="合法 qrels"):
        load_qrels(path)


def test_load_run_sorts_by_rank_field_not_row_order(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "run.jsonl",
        [
            {
                "qid": "q01",
                "ranked": [
                    {"docid": "c", "rank": 3},
                    {"docid": "a", "rank": 1},
                    {"docid": "b", "rank": 2},
                ],
            }
        ],
    )
    assert load_run(path) == {"q01": ["a", "b", "c"]}


def test_load_run_accepts_plain_docid_lists(tmp_path: Path) -> None:
    path = _write(tmp_path / "run.jsonl", [{"qid": "q01", "ranked": ["a", "b"]}])
    assert load_run(path) == {"q01": ["a", "b"]}


# --------------------------------------------------------------------------- #
# 3. 汇总口径
# --------------------------------------------------------------------------- #
def test_evaluate_reports_unanswerable_separately() -> None:
    """不可答 query 不进均值：否则等于用语料里没有的概念惩罚检索器。"""
    qrels = {"q01": {"a": 2}, "q49": {"x": 0}, "q50": {"y": 0}}
    run = {"q01": ["a", "b"], "q49": ["x"], "q50": []}

    result = evaluate(qrels, run, ks=(10,), unanswerable=("q49", "q50"))

    assert result["overall"]["queries"] == 1
    assert result["overall"]["ndcg@10"] == 1.0
    assert result["unanswerable"]["queries"] == 2
    assert result["unanswerable"]["empty"] == 1
    assert result["unanswerable"]["returned_something"] == ["q49"]


def test_evaluate_skips_queries_without_any_positive_grade() -> None:
    result = evaluate({"q01": {"a": 2}, "q02": {"b": 0}}, {"q01": ["a"]}, ks=(10,))
    assert result["overall"]["queries"] == 1
    assert result["skipped_no_positive"] == ["q02"]


def test_evaluate_breaks_down_by_stratum() -> None:
    qrels = {"q01": {"a": 2}, "q27": {"b": 2}}
    run = {"q01": ["a"], "q27": []}
    result = evaluate(qrels, run, ks=(10,), strata={"q01": "exact", "q27": "zh"})

    assert result["by_stratum"]["exact"]["ndcg@10"] == 1.0
    assert result["by_stratum"]["zh"]["ndcg@10"] == 0.0


def test_evaluate_returns_none_instead_of_zero_for_empty_groups() -> None:
    result = evaluate({}, {}, ks=(10,))
    assert result["overall"]["ndcg@10"] is None
    assert result["overall"]["queries"] == 0


# --------------------------------------------------------------------------- #
# 4. 池子构建
# --------------------------------------------------------------------------- #
def _seed(session: Any) -> None:
    session.add_all(
        [
            Pathway(
                id="hsa04115",
                name="p53 signaling pathway",
                category="Cellular Processes",
                organism="hsa",
                gene_count=68,
            ),
            Pathway(
                id="hsa04210",
                name="Apoptosis",
                category="Cellular Processes",
                organism="hsa",
                gene_count=136,
            ),
            Pathway(
                id="hsa00010",
                name="Glycolysis / Gluconeogenesis",
                category="Metabolism",
                organism="hsa",
                gene_count=67,
            ),
            Pathway(
                id="hsa00600",
                name="Sphingolipid metabolism",
                category="Metabolism",
                organism="hsa",
                gene_count=50,
            ),
        ]
    )
    session.add_all(
        [
            PathwayNode(pathway_id="hsa04115", entry_id="1", name="TP53", node_type="gene"),
            PathwayNode(pathway_id="hsa04210", entry_id="2", name="TP53", node_type="gene"),
            PathwayNode(pathway_id="hsa04115", entry_id="3", name="BRCA1", node_type="gene"),
        ]
    )
    session.flush()


def _catalog(session: Any) -> list[dict[str, str]]:
    return [
        {"id": "hsa04115", "name": "p53 signaling pathway", "category": "Cellular Processes"},
        {"id": "hsa04210", "name": "Apoptosis", "category": "Cellular Processes"},
        {"id": "hsa00010", "name": "Glycolysis / Gluconeogenesis", "category": "Metabolism"},
        {"id": "hsa00600", "name": "Sphingolipid metabolism", "category": "Metabolism"},
    ]


def _query(**kw: Any) -> dict[str, Any]:
    base = {
        "qid": "q01",
        "text": "p53",
        "stratum": "exact",
        "label_source": "manual",
        "lang": "en",
        "probe": None,
        "expect": "",
        "notes": "",
    }
    base.update(kw)
    return base


def test_pool_is_filled_to_capacity_even_when_bm25_finds_nothing(in_memory_session: Any) -> None:
    """BM25 零命中时，池子仍要填满 —— 4 条候选的池子算不出 NDCG@10。"""
    _seed(in_memory_session)
    repo = PathwaySearchRepository(in_memory_session)

    pool, run = build_pool(
        [_query(text="autophagy")],
        repo=repo,
        session=in_memory_session,
        catalog=_catalog(in_memory_session),
        pool_size=4,
    )

    assert run[0]["ranked"] == []
    assert len(pool[0]["candidates"]) == 4
    assert {c["id"] for c in pool[0]["candidates"]} == {
        "hsa04115",
        "hsa04210",
        "hsa00010",
        "hsa00600",
    }


def test_pool_keeps_bm25_top_hit_first(in_memory_session: Any) -> None:
    _seed(in_memory_session)
    repo = PathwaySearchRepository(in_memory_session)

    pool, _run = build_pool(
        [_query()],
        repo=repo,
        session=in_memory_session,
        catalog=_catalog(in_memory_session),
        pool_size=4,
    )

    assert pool[0]["candidates"][0]["id"] == "hsa04115"
    assert pool[0]["candidates"][0]["bm25_rank"] == 1


def test_objective_query_pools_every_gold_node_pathway(in_memory_session: Any) -> None:
    """基因类 query 靠节点表客观标注；金标漏进池子会直接制造假阴性。"""
    _seed(in_memory_session)
    repo = PathwaySearchRepository(in_memory_session)

    pool, _run = build_pool(
        [_query(qid="q35", text="TP53", stratum="gene", label_source="objective")],
        repo=repo,
        session=in_memory_session,
        catalog=_catalog(in_memory_session),
        pool_size=4,
    )

    auto = {c["id"]: c["auto_grade"] for c in pool[0]["candidates"] if c["auto_grade"] is not None}
    assert auto == {"hsa04115": 2, "hsa04210": 2}


def test_pool_is_deterministic_for_the_same_seed(in_memory_session: Any) -> None:
    """标注会分多次做完；池子每次重跑都变的话，续标就对不上号了。"""
    _seed(in_memory_session)
    repo = PathwaySearchRepository(in_memory_session)
    kwargs = {
        "repo": repo,
        "session": in_memory_session,
        "catalog": _catalog(in_memory_session),
        "pool_size": 4,
        "seed": 7,
    }
    first, _ = build_pool([_query(text="apoptosis")], **kwargs)
    second, _ = build_pool([_query(text="apoptosis")], **kwargs)

    assert [c["id"] for c in first[0]["candidates"]] == [c["id"] for c in second[0]["candidates"]]


def test_probe_only_shapes_the_pool_never_the_baseline_run(in_memory_session: Any) -> None:
    """`probe` 是标注辅助词。若它进了 run，基线就等于偷偷加了同义词表。"""
    _seed(in_memory_session)
    repo = PathwaySearchRepository(in_memory_session)

    pool, run = build_pool(
        [_query(text="细胞凋亡", stratum="zh", probe="Apoptosis")],
        repo=repo,
        session=in_memory_session,
        catalog=_catalog(in_memory_session),
        pool_size=4,
    )

    assert run[0]["ranked"] == [], "纯中文 query 的 BM25 基线必须诚实为空"
    assert pool[0]["candidates"][0]["id"] == "hsa04210", "候选池可以用 probe 找到 Apoptosis"


def test_load_queries_rejects_duplicate_qids(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "queries.jsonl",
        [
            {"qid": "q01", "text": "a", "stratum": "exact", "label_source": "manual"},
            {"qid": "q01", "text": "b", "stratum": "exact", "label_source": "manual"},
        ],
    )
    with pytest.raises(ValueError, match="重复"):
        load_queries(path)


def test_shipped_query_set_covers_every_stratum_once() -> None:
    """出厂 query 集的形态检查：50 条、8 个分层、qid 连续。"""
    path = Path(__file__).resolve().parents[1] / "eval" / "queries.jsonl"
    queries = load_queries(path)

    assert len(queries) == 50
    strata = {q["stratum"] for q in queries}
    assert strata == {
        "exact",
        "alias",
        "functional",
        "zh",
        "gene",
        "ambiguous",
        "noisy",
        "unanswerable",
    }
    assert [q["qid"] for q in queries] == [f"q{i:02d}" for i in range(1, 51)]
    assert sum(1 for q in queries if q["label_source"] == "objective") == 6
