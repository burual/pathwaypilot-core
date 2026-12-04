"""eval/sample_gold.py — 从评测集分层抽取 20 条，供独立复核。

⚠️ 本脚本**只抽样，不判定等级**。等级由复核方（人或 AI 第二意见）独立给出，
写入 ``eval/gold.jsonl`` 并配 ``eval/gold_manifest.json`` 记录来源。它不读
``assistant_labels.py`` 的 GOLD，也不读现有 ``qrels.jsonl`` —— 避免把代理标注
的答案泄漏进"独立复核"，那样复核就退化成抄答案。

抽样策略（固定 seed 可复现）：
- functional 8 条**全量**（P2.5 刚改动，重点复核）；
- exact / alias / zh / gene / ambiguous 各 2 条；
- noisy 1 条、unanswerable 1 条；
合计 20 条。候选来自 ``pool.jsonl``（含 GOLD_EXTRAS 补入的金标通路）。
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

__all__ = ["SAMPLE_SEED", "STRATA_QUOTA", "main", "sample"]

#: 固定种子，抽样结果可复现
SAMPLE_SEED = 20261204

#: 各层配额；functional 全量 8，其余按下列配额，合计 20
STRATA_QUOTA: dict[str, int] = {
    "functional": 8,
    "exact": 2,
    "alias": 2,
    "zh": 2,
    "gene": 2,
    "ambiguous": 2,
    "noisy": 1,
    "unanswerable": 1,
}

_EVAL_DIR = Path(__file__).resolve().parent


def sample(queries: list[dict[str, Any]], *, seed: int = SAMPLE_SEED) -> list[str]:
    """返回被抽中的 qid 列表，按原始 query 顺序排列（不按抽样顺序）。"""
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for row in queries:
        by_stratum[str(row.get("stratum", "unknown"))].append(str(row["qid"]))

    rng = random.Random(seed)
    picked: set[str] = set()
    for stratum, quota in STRATA_QUOTA.items():
        pool = by_stratum.get(stratum, [])
        if not pool:
            continue
        take = min(quota, len(pool))
        picked.update(rng.sample(pool, take))

    return [str(row["qid"]) for row in queries if str(row["qid"]) in picked]


def build_sample_rows(
    qids: list[str],
    queries: list[dict[str, Any]],
    pool: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """组装抽样审阅表：query 元信息 + 候选通路名（供独立判定）。"""
    qmap = {str(q["qid"]): q for q in queries}
    pmap = {str(p["qid"]): p for p in pool}
    rows: list[dict[str, Any]] = []
    for qid in qids:
        q = qmap[qid]
        p = pmap.get(qid, {})
        rows.append(
            {
                "qid": qid,
                "text": q["text"],
                "stratum": q.get("stratum"),
                "expect": q.get("expect"),  # 仅作上下文提示，不是等级答案
                "candidates": [
                    {
                        "id": str(c["id"]),
                        "name": str(c.get("name") or c["id"]),
                        "category": str(c.get("category") or ""),
                    }
                    for c in (p.get("candidates") or [])
                ],
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="分层抽取 20 条供独立复核（不判定等级）")
    parser.add_argument("--queries", type=Path, default=_EVAL_DIR / "queries.jsonl")
    parser.add_argument("--pool", type=Path, default=_EVAL_DIR / "pool.jsonl")
    parser.add_argument("--out", type=Path, default=_EVAL_DIR / "gold_sample.json")
    args = parser.parse_args(argv)

    queries = [
        json.loads(line)
        for line in args.queries.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pool = [
        json.loads(line)
        for line in args.pool.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    qids = sample(queries)
    rows = build_sample_rows(qids, queries, pool)

    payload = {
        "meta": {
            "seed": SAMPLE_SEED,
            "sampled_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "quota": STRATA_QUOTA,
            "n": len(rows),
            "note": "审阅表，等级未填；复核结果写入 gold.jsonl + manifest",
        },
        "queries": rows,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    from collections import Counter

    print(f"抽样 {len(rows)} 条 -> {args.out}")
    print("分层:", dict(Counter(r["stratum"] for r in rows)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
