"""eval/build_pool.py — 生成人工标注的候选池与 BM25 基线 run。

为什么要有"池"而不是让标注者看全部 91 条：91 条 × 50 query = 4550 次判断，
人做不完也做不准。TREC 的标准做法是 pooling —— 用待评系统的前 k 结果并集作为
候选，未进池的文档默认判 0。**代价是池偏差**：池外的真阳性会被记成 0，Recall
被系统性低估。这里用两个补偿手段：

1. 池里固定掺入「同分类随机 + 全库随机」直到填满上限，让当前 ranker 完全没想到的
   通路也有机会被标注（纯 BM25 池会让新方法永远赢不了）。
2. 对中文 / 拼写错误 / 缩写这类 **BM25 必然零命中** 的 query，用 `probe` 字段
   给一个"人话检索词"来生成候选 —— 否则这些 query 的池子是空的，等于没标。

`probe` 只参与造池，**不参与评分**。它是标注辅助，不是 ranker 的一部分；把它
当成 ranker 的输入会让基线虚高（等于偷偷给 BM25 加了同义词表）。

输出三个文件（都在 eval/ 下）：

* `pool.jsonl`     —— 标注任务的输入，一条 query 一行，含候选与 BM25 名次
* `label_data.js`  —— 同名数据的 `<script>` 版本，让 label.html 双击即可打开
* `runs/bm25.jsonl` —— 当前 BM25 的完整 top-50，作为"改进前"的对照基线

⚠️ 池子依赖当前 ranker 的输出，属于**生成物**。改了检索实现后要重跑本脚本，
否则池子里的 `bm25_rank` 是旧数据（qrels 仍然有效，只是基线 run 过期）。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.db import create_db_engine
from eval.assistant_labels import GOLD_EXTRAS
from repositories.pathway_search_repository import PathwaySearchRepository

__all__ = ["POOL_SIZE", "build_pool", "load_queries"]

#: 每条 query 的候选上限。14 条 ≈ 15 分钟能标完一轮 50 query；
#: 超过这个数标注疲劳会直接体现在"随手全点 2 分"上。
POOL_SIZE = 14
#: BM25 前 10 条必进池 —— 排序质量主要由头部决定
BM25_SLICE = 10
#: probe 检索取前 6 条补充（中文 / 错字 query 的救命通道）
PROBE_SLICE = 6
#: 基线 run 保留多少条
RUN_DEPTH = 50

_EVAL_DIR = Path(__file__).resolve().parent
_DEFAULT_DB = _EVAL_DIR.parent / "pathwaypilot.db"

Query = dict[str, Any]
Candidate = dict[str, Any]


def load_queries(path: Path) -> list[Query]:
    """读 queries.jsonl；顺手做结构校验，避免半个坏文件跑到标注环节才发现。"""
    rows: list[Query] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:  # pragma: no cover - 手改文件才会触发
            raise ValueError(f"{path.name}:{lineno} 不是合法 JSON: {exc}") from exc
        for field in ("qid", "text", "stratum", "label_source"):
            if not row.get(field):
                raise ValueError(f"{path.name}:{lineno} 缺字段 {field!r}")
        rows.append(row)
    qids = [row["qid"] for row in rows]
    if len(qids) != len(set(qids)):
        raise ValueError(f"{path.name} 的 qid 有重复")
    return rows


def _catalog(session: Any) -> list[dict[str, str]]:
    """全库通路的轻量清单，供候选补充与标注工具里的"手工添加"使用。"""
    rows = session.execute(text("SELECT id, name, category FROM pathways ORDER BY id")).all()
    return [{"id": str(r[0]), "name": str(r[1]), "category": str(r[2] or "")} for r in rows]


def _gene_gold(session: Any, symbol: str) -> list[str]:
    """基因符号 -> 包含该基因节点的通路 id。

    这是**客观标注**：判据是数据库里的节点表，不需要人判断，也不会随时间漂移。
    代价是粒度粗（只要出现就算 2 分，不管它在通路里是核心还是打酱油），
    所以基因类 query 只用来测召回，不用来测排序。
    """
    rows = (
        session.execute(
            text(
                """
            SELECT DISTINCT pathway_id FROM pathway_nodes
            WHERE node_type = 'gene' AND upper(name) = upper(:symbol)
            """
            ),
            {"symbol": symbol},
        )
        .scalars()
        .all()
    )
    return sorted(str(r) for r in rows)


def _take(target: list[str], ids: Any, limit: int) -> None:
    """按顺序往 target 里塞 id，去重且不超过上限（就地修改）。"""
    for raw in ids:
        if len(target) >= limit:
            return
        pid = str(raw)
        if pid not in target:
            target.append(pid)


def build_pool(
    queries: list[Query],
    *,
    repo: PathwaySearchRepository,
    session: Any,
    catalog: list[dict[str, str]],
    pool_size: int = POOL_SIZE,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """返回 `(pool_rows, run_rows)`。

    `run_rows` 是**未经 probe 干预**的纯 BM25 结果 —— 基线必须诚实，不能用
    标注辅助词给自己抬分。
    """
    by_category: dict[str, list[str]] = {}
    for row in catalog:
        by_category.setdefault(row["category"], []).append(row["id"])
    all_ids = [row["id"] for row in catalog]
    name_of = {row["id"]: row["name"] for row in catalog}
    category_of = {row["id"]: row["category"] for row in catalog}

    pool_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []

    for q in queries:
        qid = str(q["qid"])
        query_text = str(q["text"])
        # 每条 query 独立播种：增删其他 query 不会让本条的随机抽样跟着变，
        # 这样池子可以在多轮标注之间保持稳定（否则标到一半池子变了）。
        rng = random.Random(f"{seed}:{qid}")

        bm25 = repo.rank(query_text, limit=RUN_DEPTH)
        rank_of = {pid: i for i, (pid, _) in enumerate(bm25, 1)}
        score_of = dict(bm25)
        run_rows.append(
            {
                "qid": qid,
                "query": query_text,
                "stratum": q["stratum"],
                "backend": "bm25" if bm25 else "empty",
                "ranked": [
                    {"docid": pid, "rank": rank_of[pid], "score": score} for pid, score in bm25
                ],
            }
        )

        picked: list[str] = []
        auto_grades: dict[str, int] = {}

        # 1) 客观标注的 query 先把金标全部放进去 —— 池里漏掉金标会直接制造假阴性
        if q["label_source"] == "objective":
            for pid in _gene_gold(session, query_text):
                if pid in category_of and pid not in picked and len(picked) < pool_size:
                    picked.append(pid)
                    auto_grades[pid] = 2

        # 1b) 人工 query 也有 6 条 expect 写明的金标没被 BM25/probe 召回
        #     （典型是 q23 问 necroptosis、池里全是代谢通路）。不强制入池的话
        #     理想排序恒为 0，无论检索怎么改这条 query 都是 0 分，指标失去意义。
        #     只影响候选池，**不改 run_rows**：基线仍然是纯 BM25。
        for pid in GOLD_EXTRAS.get(qid, {}):
            if pid in category_of and pid not in picked and len(picked) < pool_size:
                picked.append(pid)

        # 2) BM25 头部
        _take(picked, (pid for pid, _ in bm25), pool_size)

        # 3) probe 头部（中文 / 缩写 / 错字的补充通道）
        probe = q.get("probe")
        if probe:
            _take(picked, (pid for pid, _ in repo.rank(str(probe), limit=PROBE_SLICE)), pool_size)

        # 4) 补齐：先同分类、再全库随机，**一直填到上限**。
        #    早期版本这里各抽固定 2 条，于是"只命中 1 条"的精确查询池子只有 5 条
        #    候选 —— 分母太小，NDCG@10 退化成 NDCG@5，评分全靠噪声。
        #    标注池的价值不只在"召回被想到的"，也在"给没被想到的露脸机会"。
        anchor = picked[0] if picked else (all_ids[0] if all_ids else "")
        siblings = [
            pid for pid in by_category.get(category_of.get(anchor, ""), []) if pid not in picked
        ]
        rng.shuffle(siblings)
        _take(picked, siblings, pool_size)

        if len(picked) < pool_size:
            rest = [pid for pid in all_ids if pid not in picked]
            rng.shuffle(rest)
            _take(picked, rest, pool_size)

        candidates: list[Candidate] = []
        for pid in picked:
            candidates.append(
                {
                    "id": pid,
                    "name": name_of.get(pid, ""),
                    "category": category_of.get(pid, ""),
                    "bm25_rank": rank_of.get(pid),
                    "bm25_score": round(float(score_of.get(pid, 0.0)), 4),
                    "auto_grade": auto_grades.get(pid),
                }
            )

        pool_rows.append(
            {
                "qid": qid,
                "query": query_text,
                "stratum": q["stratum"],
                "lang": q.get("lang", "en"),
                "label_source": q["label_source"],
                "probe": probe,
                "expect": q.get("expect", ""),
                "notes": q.get("notes", ""),
                "bm25_hits": len(bm25),
                "candidates": candidates,
            }
        )

    return pool_rows, run_rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_label_data(
    path: Path, pool_rows: list[dict[str, Any]], catalog: list[dict[str, str]]
) -> None:
    """把池子写成 `<script>` 可加载的 JS，绕开 file:// 下的 fetch 限制。

    为什么不用 fetch 读 pool.jsonl：浏览器对 `file://` 的 XHR/fetch 一律按跨域
    拒绝，标注工具就得强制起 http server。双击即用比"多一条启动命令"重要 ——
    标注是低频、长尾、容易被打断的动作，任何一步摩擦都会让它烂尾。
    """
    payload = {
        "generated_from": "eval/build_pool.py",
        "pool_size": POOL_SIZE,
        "queries": pool_rows,
        "catalog": catalog,
    }
    path.write_text(
        "// 由 eval/build_pool.py 生成，勿手改\nwindow.PP_POOL = "
        + json.dumps(payload, ensure_ascii=False, indent=1)
        + ";\n",
        encoding="utf-8",
        newline="\n",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成通路检索标注候选池")
    parser.add_argument("--db", type=Path, default=_DEFAULT_DB, help="SQLite 路径")
    parser.add_argument("--queries", type=Path, default=_EVAL_DIR / "queries.jsonl")
    parser.add_argument("--out-dir", type=Path, default=_EVAL_DIR)
    parser.add_argument("--seed", type=int, default=0, help="随机抽样种子")
    args = parser.parse_args(argv)

    if not args.db.exists():
        parser.error(f"数据库不存在：{args.db}")
    queries = load_queries(args.queries)

    engine: Engine = create_db_engine(f"sqlite+pysqlite:///{args.db.as_posix()}")
    with Session(engine) as session:
        repo = PathwaySearchRepository(session)
        catalog = _catalog(session)
        if not catalog:
            parser.error("pathways 表为空，先导入通路数据")
        pool_rows, run_rows = build_pool(
            queries, repo=repo, session=session, catalog=catalog, seed=args.seed
        )

    _write_jsonl(args.out_dir / "pool.jsonl", pool_rows)
    _write_jsonl(args.out_dir / "runs" / "bm25.jsonl", run_rows)
    _write_label_data(args.out_dir / "label_data.js", pool_rows, catalog)

    zero = sum(1 for row in run_rows if not row["ranked"])
    print(f"queries      : {len(pool_rows)}")
    print(
        f"candidates   : {sum(len(r['candidates']) for r in pool_rows)}"
        f" (avg {sum(len(r['candidates']) for r in pool_rows) / max(len(pool_rows), 1):.1f})"
    )
    print(f"bm25 零命中  : {zero} 条 -> {[r['qid'] for r in run_rows if not r['ranked']]}")
    print(f"写入         : {args.out_dir / 'pool.jsonl'}")
    print(f"             : {args.out_dir / 'label_data.js'}")
    print(f"             : {args.out_dir / 'runs' / 'bm25.jsonl'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
