"""eval/metrics.py — 检索离线指标：nDCG@k / Recall@k / MRR@k / MAP@k。

设计上有三处刻意的"不省事"：

1. **未标注 ≠ 不相关，但只能当 0**。池外的文档一律按 0 计，这是 pooling 的
   固有偏差，会让 Recall 偏低。所以指标只用于**同一份 qrels 下的方法对比**，
   不能当绝对质量对外宣称。
2. **不可答 query 不进均值**。`autophagy` 这类查询的理想 DCG 是 0，硬算 nDCG
   会得到 0/0；若当 0 计入均值，就等于用"语料没有的东西"惩罚检索器。它们单独
   统计"是否返回空"和"前 k 条里塞了多少东西"。
3. **无样本时返回 None 而不是 0.0**。`0.0` 会被读成"测了，得了零分"，而
   `None` 是"没有可算的样本"。两者在决策上完全不同 —— 与 `viz/stability.py`
   里 `measure_drift` 在没有交集时返回 None 是同一个理由。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "average_precision_at_k",
    "dcg",
    "evaluate",
    "load_qrels",
    "load_run",
    "mrr_at_k",
    "ndcg_at_k",
    "recall_at_k",
]

#: 等级 >= 该值就算"相关"（用于 Recall / MRR / MAP 这类二值指标）。
#: 1 分是"沾边但不必点开"，2 分是"就是它"；二值口径下两者都算命中。
RELEVANT_GRADE = 1


def dcg(grades: Sequence[int], k: int | None = None) -> float:
    """折损累积增益，增益取 `2^rel - 1`（指数增益，2 分与 1 分的差距大于 1 与 0）。

    折损用 `log2(i + 1)`（i 从 1 起）。为什么是指数增益而不是线性 `rel`：
    相关性等级本来就是序数而不是基数，"把 2 分降到 1 分"造成的损失应该比
    "把 1 分降到 0 分"更大 —— 线性增益无法表达这一点。
    """
    window = grades if k is None else grades[:k]
    return sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(window, 1))


def ndcg_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float | None:
    """归一化折损累积增益；qrels 里没有任何正例时返回 None（不是 0）。"""
    if k < 1:
        raise ValueError("k must be >= 1")
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)
    idcg = dcg(ideal, k)
    if idcg <= 0:
        return None
    actual = [grades.get(docid, 0) for docid in ranked[:k]]
    return round(dcg(actual, k) / idcg, 4)


def recall_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float | None:
    """前 k 条覆盖了多少相关文档；无正例时返回 None。"""
    relevant = {docid for docid, g in grades.items() if g >= RELEVANT_GRADE}
    if not relevant:
        return None
    hit = len(relevant.intersection(ranked[:k]))
    return round(hit / len(relevant), 4)


def mrr_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float | None:
    """第一个相关结果的倒数名次；前 k 条全不相关记 0.0（这是**测过**的 0）。"""
    relevant = {docid for docid, g in grades.items() if g >= RELEVANT_GRADE}
    if not relevant:
        return None
    for i, docid in enumerate(ranked[:k], 1):
        if docid in relevant:
            return round(1.0 / i, 4)
    return 0.0


def average_precision_at_k(
    ranked: Sequence[str], grades: Mapping[str, int], k: int
) -> float | None:
    """前 k 条的平均精度（二值口径）。分母是 min(相关总数, k)，与 TREC 一致。"""
    relevant = {docid for docid, g in grades.items() if g >= RELEVANT_GRADE}
    if not relevant:
        return None
    hits = 0
    total = 0.0
    for i, docid in enumerate(ranked[:k], 1):
        if docid in relevant:
            hits += 1
            total += hits / i
    return round(total / min(len(relevant), k), 4)


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    """读 qrels.jsonl：`{"qid": ..., "docid": ..., "grade": 0|1|2}`。

    同一 (qid, docid) 出现多次时**后者覆盖前者** —— 标注工具支持改判，导出文件
    里会留着历史行，按"最后一次为准"读比报错更符合实际。
    """
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            qid, docid, grade = str(row["qid"]), str(row["docid"]), int(row["grade"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}:{lineno} 不是合法 qrels 行: {exc}") from exc
        if grade < 0:
            raise ValueError(f"{path.name}:{lineno} grade 不能为负")
        qrels[qid][docid] = grade
    return dict(qrels)


def load_run(path: Path) -> dict[str, list[str]]:
    """读 run.jsonl：`{"qid": ..., "ranked": [{"docid": ...}, ...]}` → 有序 docid 列表。

    优先信任 `rank` 字段（允许导出时打乱行序）；缺 `rank` 时按数组顺序。
    """
    run: dict[str, list[str]] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            qid = str(row["qid"])
            ranked = row["ranked"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path.name}:{lineno} 不是合法 run 行: {exc}") from exc
        items: list[tuple[int, str]] = []
        for idx, item in enumerate(ranked):
            if isinstance(item, str):
                items.append((idx, item))
                continue
            rank = int(item.get("rank", idx + 1))
            items.append((rank, str(item["docid"])))
        items.sort(key=lambda pair: pair[0])
        run[qid] = [docid for _rank, docid in items]
    return run


def _mean(values: Iterable[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    if not kept:
        return None
    return round(sum(kept) / len(kept), 4)


def _block(
    qids: Sequence[str],
    qrels: Mapping[str, Mapping[str, int]],
    run: Mapping[str, Sequence[str]],
    ks: Sequence[int],
) -> dict[str, Any]:
    """对一组 qid 算全部指标（只统计 qrels 里有正例的）。"""
    out: dict[str, Any] = {"queries": len(qids)}
    for k in ks:
        pairs = [(qrels.get(q, {}), run.get(q, [])) for q in qids]
        out[f"ndcg@{k}"] = _mean(ndcg_at_k(r, g, k) for g, r in pairs)
        out[f"recall@{k}"] = _mean(recall_at_k(r, g, k) for g, r in pairs)
        out[f"mrr@{k}"] = _mean(mrr_at_k(r, g, k) for g, r in pairs)
        out[f"map@{k}"] = _mean(average_precision_at_k(r, g, k) for g, r in pairs)
    return out


def evaluate(
    qrels: Mapping[str, Mapping[str, int]],
    run: Mapping[str, Sequence[str]],
    *,
    ks: Sequence[int] = (10, 20),
    strata: Mapping[str, str] | None = None,
    unanswerable: Sequence[str] = (),
) -> dict[str, Any]:
    """算总体 + 分层的指标。

    `unanswerable` 里的 qid 不参与 nDCG/Recall 均值（它们的理想 DCG 是 0），
    而是单独统计"是否正确返回空"。这正是标注集对"诚实降级"的量化口径：
    对一个语料里没有的概念，返回 9 条看似相关的结果比返回 0 条更糟。
    """
    unanswerable_set = set(unanswerable)
    scored = [q for q in sorted(set(qrels) | set(run)) if q not in unanswerable_set]
    # 只保留 qrels 里有正例的 query：run 里出现但没标的 query 无从评分
    scored = [q for q in scored if any(g > 0 for g in qrels.get(q, {}).values())]

    result: dict[str, Any] = {
        "overall": _block(scored, qrels, run, ks),
        "by_stratum": {},
    }
    if strata:
        buckets: dict[str, list[str]] = defaultdict(list)
        for q in scored:
            buckets[strata.get(q, "unknown")].append(q)
        result["by_stratum"] = {
            name: _block(qids, qrels, run, ks) for name, qids in sorted(buckets.items())
        }

    if unanswerable_set:
        empty = sum(1 for q in unanswerable_set if not run.get(q))
        result["unanswerable"] = {
            "queries": len(unanswerable_set),
            "empty": empty,
            "empty_rate": round(empty / len(unanswerable_set), 4),
            "returned_something": sorted(q for q in unanswerable_set if run.get(q)),
        }

    result["skipped_no_positive"] = sorted(
        q
        for q in set(qrels) | set(run)
        if q not in unanswerable_set and not any(g > 0 for g in qrels.get(q, {}).values())
    )
    return result


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _print_table(result: Mapping[str, Any], ks: Sequence[int]) -> None:
    header = ["group", "n"] + [f"{m}@{k}" for k in ks for m in ("ndcg", "recall", "mrr")]
    rows: list[list[str]] = [header]
    groups: list[tuple[str, Mapping[str, Any]]] = [("ALL", result["overall"])]
    groups += [(name, block) for name, block in result.get("by_stratum", {}).items()]
    for name, block in groups:
        row = [name, str(block.get("queries", 0))]
        for k in ks:
            row += [
                _fmt(block.get(f"ndcg@{k}")),
                _fmt(block.get(f"recall@{k}")),
                _fmt(block.get(f"mrr@{k}")),
            ]
        rows.append(row)

    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for idx, row in enumerate(rows):
        line = "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        print(line)
        if idx == 0:
            print("  ".join("-" * w for w in widths))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="计算通路检索离线指标")
    parser.add_argument("--qrels", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--queries", type=Path, default=None, help="可选：读 stratum / unanswerable 分层信息"
    )
    parser.add_argument("--k", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = parser.parse_args(argv)

    qrels = load_qrels(args.qrels)
    run = load_run(args.run)

    strata: dict[str, str] | None = None
    unanswerable: list[str] = []
    if args.queries and args.queries.exists():
        strata = {}
        for line in args.queries.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row["qid"])
            strata[qid] = str(row.get("stratum", "unknown"))
            if strata[qid] == "unanswerable":
                unanswerable.append(qid)

    result = evaluate(qrels, run, ks=args.k, strata=strata, unanswerable=unanswerable)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_table(result, args.k)
        un = result.get("unanswerable")
        if un:
            print(f"\n不可答 query: {un['empty']}/{un['queries']} 返回空（{un['empty_rate']:.0%}）")
            if un["returned_something"]:
                print(f"  仍返回结果: {', '.join(un['returned_something'])}")
        if result["skipped_no_positive"]:
            print(f"跳过（无正例）: {', '.join(result['skipped_no_positive'])}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
