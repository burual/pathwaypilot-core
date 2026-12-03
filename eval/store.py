"""标注状态的唯一真相源。

为什么要有这一层：上一版把标注只存在浏览器的 ``localStorage`` 里，结果
（1）Edge 拦截 ``file://`` 触发的下载，导出按钮点了却没有任何文件；
（2）浏览器存储无法从外部核对，"标了没有" 只能靠人工回报；
（3）自动标注与人工标注混在同一个 ``grades`` 字典里，页头显示 "已完成
    6/50 条"，看起来像干了不少活，实际人工部分是 0。

这里的约定：

* **自动标注不进 ``grades``**。gene 类 6 条 query 的等级由「通路是否包含该
  基因」推导，写进 ``grades`` 会让进度虚高；它在 :meth:`LabelStore.snapshot`
  里现算现拼。
* **``qrels.jsonl`` 是派生物**。每次写盘整份重写，行序固定为「query 顺序 →
  候选顺序」，这样 git diff 不会因为字典顺序抖动。
* **写盘走 tmp + replace**。标注是持续写入的，Ctrl+C 或断点打断不能留下
  半截文件。
"""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

__all__ = [
    "AUTO_LABEL_SOURCE",
    "GRADES",
    "ConflictError",
    "Counter",
    "LabelError",
    "LabelStore",
    "Progress",
    "load_jsonl",
]

#: 允许的等级。0=不相关 1=沾边 2=就是它
GRADES = frozenset({0, 1, 2})

#: 候选池里 ``label_source`` 取这个值时，等级由客观事实推导，不接受人工输入
AUTO_LABEL_SOURCE = "objective"

#: 备份用的浏览器存储键，仅在服务端模式下作为降级通道
LOCAL_STORAGE_KEY = "pp_qrels_v1"


class LabelError(ValueError):
    """输入不合法，对应 HTTP 400。"""


class ConflictError(LabelError):
    """与既有的客观标注冲突，对应 HTTP 409。"""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise LabelError(f"{path.name} 第 {lineno} 行不是合法 JSON：{exc}") from exc
    return rows


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class Counter:
    done: int
    total: int

    @property
    def complete(self) -> bool:
        return self.total > 0 and self.done >= self.total


@dataclass(frozen=True)
class Progress:
    #: 需要人判的候选（gene 类之外的全部）
    manual: Counter
    #: 由通路基因表推导的候选
    auto: Counter
    #: 人工 query 数（gene 类不计入）
    manual_queries: int
    #: 其中候选已全打完的 query 数
    manual_queries_done: int

    def as_dict(self) -> dict[str, int]:
        return {
            "manual_done": self.manual.done,
            "manual_total": self.manual.total,
            "auto_total": self.auto.total,
            "manual_queries": self.manual_queries,
            "manual_queries_done": self.manual_queries_done,
        }


class LabelStore:
    """内存态 + 落盘。线程安全性由调用方（HTTP 层单锁）保证。"""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.queries_path = self.root / "queries.jsonl"
        self.pool_path = self.root / "pool.jsonl"
        self.labels_path = self.root / "labels.json"
        self.qrels_path = self.root / "qrels.jsonl"

        if not self.queries_path.exists():
            raise LabelError(f"缺 {self.queries_path}，先跑 python -m eval.build_pool")

        self._queries: list[dict[str, Any]] = load_jsonl(self.queries_path)
        self._pool: list[dict[str, Any]] = load_jsonl(self.pool_path)
        if not self._pool:
            raise LabelError("pool.jsonl 为空，先跑 python -m eval.build_pool")

        # qid -> 候选 id 顺序表（池内顺序 + 补充顺序），决定 qrels 的行序
        self._docs: dict[str, list[str]] = {}
        # (qid, docid) -> 客观等级
        self._auto: dict[str, dict[str, int]] = {}
        # qid -> 候选元信息，供补充候选时回显
        self._meta: dict[str, dict[str, str]] = {}

        self._query_order: list[str] = []
        for row in self._pool:
            qid = str(row["qid"])
            self._query_order.append(qid)
            docs: list[str] = []
            auto: dict[str, int] = {}
            objective = row.get("label_source") == AUTO_LABEL_SOURCE
            for cand in row.get("candidates") or []:
                docid = str(cand["id"])
                docs.append(docid)
                self._meta.setdefault(qid, {})[docid] = str(cand.get("name") or docid)
                if objective:
                    # 客观 query 的每个候选都有确定等级：通路含该基因=2，不含=0。
                    # 池里只记了正例，缺失的必须补 0 —— 否则 61 个"必然不相关"
                    # 的候选会被算进人工工作量，进度条永远差一截。
                    auto[docid] = 0 if cand.get("auto_grade") is None else int(cand["auto_grade"])
            self._docs[qid] = docs
            if auto:
                self._auto[qid] = auto

        # 池外但真实存在的通路，允许作为补充候选打分
        self._catalog = self._load_catalog()

        self._grades: dict[str, dict[str, int]] = {}
        self._extra: dict[str, list[str]] = {}
        self._saved_at: str | None = None
        self._load()

    # ---------------------------------------------------------------- 加载

    def _load_catalog(self) -> dict[str, dict[str, str]]:
        """catalog 只用于"补充候选"的名字回显，缺了不致命。"""
        for name in ("catalog.jsonl", "pathways.jsonl"):
            path = self.root / name
            if path.exists():
                return {
                    str(c["id"]): {
                        "name": str(c.get("name") or c["id"]),
                        "category": str(c.get("category") or ""),
                    }
                    for c in load_jsonl(path)
                }
        return {}

    def _load(self) -> None:
        if self.labels_path.exists():
            raw = json.loads(self.labels_path.read_text(encoding="utf-8") or "{}")
            # 顺序不能换：先把补充候选并进 _docs，再校验 grades，
            # 否则补充候选上的等级会被当作"未知 docid"丢掉。
            self._extra = self._coerce_extra(raw.get("extra") or {})
            self._merge_extras_into_docs()
            self._grades = self._coerce_grades(raw.get("grades") or {})
            self._saved_at = raw.get("saved_at")
            return

        # labels.json 不在但 qrels.jsonl 在：从定稿里恢复人工部分。
        # 客观行必须剔除，否则 84 条自动标注会被当成人工劳动。
        if self.qrels_path.exists():
            restored: dict[str, dict[str, int]] = {}
            for row in load_jsonl(self.qrels_path):
                qid, docid = str(row["qid"]), str(row["docid"])
                if docid in self._auto.get(qid, {}):
                    continue
                grade = int(row["grade"])
                if grade not in GRADES:
                    continue
                restored.setdefault(qid, {})[docid] = grade
            self._grades = self._coerce_grades(restored)

    def _coerce_grades(self, raw: Mapping[str, Any]) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        known = set(self._query_order)
        for qid, per in raw.items():
            qid = str(qid)
            if qid not in known or not isinstance(per, Mapping):
                continue
            for docid, grade in per.items():
                docid = str(docid)
                try:
                    value = int(grade)
                except (TypeError, ValueError):
                    continue
                # 只保留池内（或已补进候选的）docid：qrels 里出现池外 id
                # 对指标没有任何贡献，留着只会让人以为标注过。
                if docid not in self._docs.get(qid, ()):
                    continue
                if value in GRADES and docid not in self._auto.get(qid, {}):
                    out.setdefault(qid, {})[docid] = value
        return out

    def _coerce_extra(self, raw: Mapping[str, Any]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        known = set(self._query_order)
        for qid, ids in raw.items():
            qid = str(qid)
            if qid not in known or not isinstance(ids, Iterable) or isinstance(ids, str):
                continue
            seen = set(self._docs.get(qid, ()))
            keep: list[str] = []
            for docid in ids:
                docid = str(docid)
                if docid not in seen and docid not in keep:
                    keep.append(docid)
            if keep:
                out[qid] = keep
        return out

    def _merge_extras_into_docs(self) -> None:
        for qid, ids in self._extra.items():
            for docid in ids:
                if docid not in self._docs.get(qid, []):
                    self._docs.setdefault(qid, []).append(docid)

    # ---------------------------------------------------------------- 读

    def auto_grade(self, qid: str, docid: str) -> int | None:
        return self._auto.get(qid, {}).get(docid)

    def merged(self, qid: str) -> dict[str, int]:
        """客观标注 + 人工标注的合并视图；人工不覆盖客观。"""
        out = dict(self._auto.get(qid, {}))
        out.update(self._grades.get(qid, {}))
        return out

    def progress(self) -> Progress:
        manual_done = manual_total = auto_total = 0
        q_done = 0
        for qid in self._query_order:
            auto = self._auto.get(qid, {})
            manual_ids = [d for d in self._docs.get(qid, []) if d not in auto]
            mine = self._grades.get(qid, {})
            done = sum(1 for d in manual_ids if d in mine)
            manual_total += len(manual_ids)
            manual_done += done
            auto_total += len(auto)
            if manual_ids and done >= len(manual_ids):
                q_done += 1
        manual_queries = sum(1 for qid in self._query_order if qid not in self._auto)
        return Progress(
            manual=Counter(done=manual_done, total=manual_total),
            auto=Counter(done=auto_total, total=auto_total),
            manual_queries=manual_queries,
            manual_queries_done=q_done,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "grades": {qid: self.merged(qid) for qid in self._query_order if self.merged(qid)},
            "extra": dict(self._extra),
            "auto": dict(self._auto),
            "progress": self.progress().as_dict(),
            "saved_at": self._saved_at,
        }

    def qrels_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for qid in self._query_order:
            view = self.merged(qid)
            for docid in self._docs.get(qid, []):
                grade = view.get(docid)
                if grade is not None:
                    rows.append({"qid": qid, "docid": docid, "grade": grade})
        return rows

    def qrels_text(self) -> str:
        rows = self.qrels_rows()
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    # ---------------------------------------------------------------- 写

    def put(self, qid: str, docid: str, grade: int | None) -> int | None:
        """写入一条等级；``grade=None`` 表示撤销。返回原值（未标注为 None）。"""
        qid, docid = str(qid), str(docid)
        if qid not in self._docs:
            raise LabelError(f"未知 query：{qid}")
        if docid in self._auto.get(qid, {}):
            raise ConflictError(f"{qid}/{docid} 是客观标注（通路含该基因），不接受人工改判")
        if docid not in self._docs[qid]:
            raise LabelError(f"{docid} 不在 {qid} 的候选池里，先 POST /api/extra 补进来")
        prev = self._grades.get(qid, {}).get(docid)
        if grade is None:
            if prev is not None:
                del self._grades[qid][docid]
                if not self._grades[qid]:
                    del self._grades[qid]
            self.flush()
            return prev
        value = int(grade)
        if value not in GRADES:
            raise LabelError(f"等级只能是 0/1/2，收到 {grade}")
        self._grades.setdefault(qid, {})[docid] = value
        self.flush()
        return prev

    def add_extra(self, qid: str, docid: str) -> bool:
        """把池外的通路补进某条 query 的候选；已存在返回 False。"""
        qid, docid = str(qid), str(docid)
        if qid not in self._docs:
            raise LabelError(f"未知 query：{qid}")
        if docid in self._docs[qid]:
            return False
        self._docs[qid].append(docid)
        self._extra.setdefault(qid, []).append(docid)
        self.flush()
        return True

    def replace_all(self, grades: Mapping[str, Any]) -> int:
        """整份导入（粘贴历史 qrels 用）。返回被接受的行数。"""
        self._grades = self._coerce_grades(grades)
        self.flush()
        return sum(len(per) for per in self._grades.values())

    def reset(self) -> None:
        self._grades = {}
        self._extra = {}
        self.flush()

    def flush(self) -> None:
        self._saved_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        payload = {
            "version": 1,
            "grades": self._grades,
            "extra": self._extra,
            "saved_at": self._saved_at,
        }
        _atomic_write(self.labels_path, json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
        _atomic_write(self.qrels_path, self.qrels_text())
