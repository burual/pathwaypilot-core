"""eval/run_search.py — 用**生产检索服务**生成 run，供 eval/metrics.py 评分。

为什么复用 `SearchService` 而不是在评测脚本里另写一套检索：另写的那套迟早会和
生产实现分叉，最后评的是评测脚本自己。这里通过真实仓储 + 真实服务跑，评的就是
用户实际拿到的结果。

与 `build_pool.py` 的分工：
- `build_pool.py` 调 `repo.rank()` 生成**纯 BM25 基线** `runs/bm25.jsonl`，
  并造标注候选池。它必须保持「基线诚实」，所以不吃任何改写。
- 本脚本调 `service.search()` 生成改进后的 run（默认 `runs/hybrid.jsonl`），
  包含中文/别名/拼写改写、基因通道与 RRF 融合。

⚠️ 两者共用同一份 `qrels.jsonl`，所以是同 qrels 对照，可以直接比分层指标。
⚠️ 不传 `--queries` 中的 `probe` 字段：那是标注辅助，不是检索输入。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.db import create_db_engine
from eval.build_pool import _DEFAULT_DB, _EVAL_DIR, _write_jsonl, load_queries
from repositories.pathway_search_repository import PathwaySearchRepository
from search_service import SearchService

__all__ = ["build_run", "main"]

#: 与基线 run 同深度，保证 nDCG@10/20 可比
RUN_DEPTH = 50


def build_run(queries: list[dict[str, Any]], service: SearchService) -> list[dict[str, Any]]:
    """对每条 query 调用 `service.search()`，产出 metrics 可读的 run 行。"""
    rows: list[dict[str, Any]] = []
    for query in queries:
        qid = str(query["qid"])
        hits = service.search(str(query["text"]), limit=RUN_DEPTH)
        rows.append(
            {
                "qid": qid,
                "query": query["text"],
                "backend": "hybrid",
                "ranked": [
                    {
                        "docid": str(hit["id"]),
                        "rank": index,
                        "score": float(hit["score"]),
                    }
                    for index, hit in enumerate(hits, 1)
                ],
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="用生产检索服务生成评测 run")
    parser.add_argument("--db", type=Path, default=_DEFAULT_DB)
    parser.add_argument("--queries", type=Path, default=_EVAL_DIR / "queries.jsonl")
    parser.add_argument("--out", type=Path, default=_EVAL_DIR / "runs" / "hybrid.jsonl")
    args = parser.parse_args(argv)

    if not args.db.exists():
        parser.error(f"数据库不存在：{args.db}")
    queries = load_queries(args.queries)
    engine = create_db_engine(f"sqlite+pysqlite:///{args.db.as_posix()}")
    with Session(engine) as session:
        repo = PathwaySearchRepository(session)
        service = SearchService(repo)
        rows = build_run(queries, service)

    _write_jsonl(args.out, rows)
    empty = [row["qid"] for row in rows if not row["ranked"]]
    print(f"queries      : {len(rows)}")
    print(f"零命中       : {len(empty)} 条 -> {empty}")
    print(f"写入         : {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
