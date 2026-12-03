"""标注存储与本地标注服务的测试。

重点不在"能跑"，而在三条一旦破掉就会让标注白做的约定：

1. 客观标注（gene 类）不能进人工进度，否则 6/50 看起来像干了不少活；
2. 客观标注不能被人工改判，否则指标地基被污染；
3. 每次写入必须同时落 ``labels.json`` 与 ``qrels.jsonl``，且能原样读回。
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from eval.serve import make_server
from eval.store import ConflictError, LabelError, LabelStore

QUERIES: list[dict[str, Any]] = [
    {"qid": "q01", "query": "p53 signaling", "stratum": "exact", "label_source": "manual"},
    {"qid": "q35", "query": "BRCA1", "stratum": "gene", "label_source": "objective"},
]

POOL: list[dict[str, Any]] = [
    {
        "qid": "q01",
        "query": "p53 signaling",
        "stratum": "exact",
        "label_source": "manual",
        "candidates": [
            {"id": "hsa04115", "name": "p53 signaling pathway", "auto_grade": None},
            {"id": "hsa04210", "name": "Apoptosis", "auto_grade": None},
            {"id": "hsa04110", "name": "Cell cycle", "auto_grade": None},
        ],
    },
    {
        "qid": "q35",
        "query": "BRCA1",
        "stratum": "gene",
        "label_source": "objective",
        "candidates": [
            {"id": "hsa03440", "name": "Homologous recombination", "auto_grade": 2},
            # 池里只记正例；这个不含 BRCA1，等级应当补 0
            {"id": "hsa04115", "name": "p53 signaling pathway", "auto_grade": None},
        ],
    },
]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    _write_jsonl(tmp_path / "queries.jsonl", QUERIES)
    _write_jsonl(tmp_path / "pool.jsonl", POOL)
    return tmp_path


def _qrels(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


# ------------------------------------------------------------------ 存储


def test_objective_rows_do_not_count_as_manual(root: Path) -> None:
    store = LabelStore(root)
    progress = store.progress()
    assert progress.manual.total == 3  # q01 的 3 条
    assert progress.manual.done == 0
    assert progress.auto.total == 2  # q35 的 2 条，全部由基因表判定
    assert progress.manual_queries == 1


def test_missing_auto_grade_becomes_zero(root: Path) -> None:
    """池里只记正例；不含该基因的候选必须补 0，否则会被算成待人工判断。"""
    store = LabelStore(root)
    assert store.auto_grade("q35", "hsa03440") == 2
    assert store.auto_grade("q35", "hsa04115") == 0
    assert store.progress().manual_queries == 1


def test_put_writes_both_files(root: Path) -> None:
    store = LabelStore(root)
    assert store.put("q01", "hsa04115", 2) is None
    assert store.put("q01", "hsa04210", 1) is None

    assert (root / "labels.json").exists()
    rows = _qrels(root / "qrels.jsonl")
    # 行序固定：query 顺序 → 候选顺序；客观行在前（q35 在 q01 之后）
    assert rows == [
        {"qid": "q01", "docid": "hsa04115", "grade": 2},
        {"qid": "q01", "docid": "hsa04210", "grade": 1},
        {"qid": "q35", "docid": "hsa03440", "grade": 2},
        {"qid": "q35", "docid": "hsa04115", "grade": 0},
    ]
    assert store.progress().manual.done == 2


def test_put_returns_previous_and_supports_undo(root: Path) -> None:
    store = LabelStore(root)
    store.put("q01", "hsa04115", 2)
    assert store.put("q01", "hsa04115", 0) == 2
    assert store.put("q01", "hsa04115", None) == 0
    assert store.progress().manual.done == 0
    assert all(r["qid"] != "q01" for r in _qrels(root / "qrels.jsonl"))


def test_objective_row_rejects_manual_grade(root: Path) -> None:
    store = LabelStore(root)
    with pytest.raises(ConflictError):
        store.put("q35", "hsa03440", 0)


def test_unknown_query_or_doc_rejected(root: Path) -> None:
    store = LabelStore(root)
    with pytest.raises(LabelError):
        store.put("q99", "hsa04115", 2)
    with pytest.raises(LabelError):
        store.put("q01", "hsa99999", 2)
    with pytest.raises(LabelError):
        store.put("q01", "hsa04115", 5)


def test_add_extra_then_grade(root: Path) -> None:
    store = LabelStore(root)
    assert store.add_extra("q01", "hsa04010") is True
    assert store.add_extra("q01", "hsa04010") is False
    store.put("q01", "hsa04010", 1)
    assert {"qid": "q01", "docid": "hsa04010", "grade": 1} in _qrels(root / "qrels.jsonl")
    assert store.progress().manual.total == 4
    assert store.progress().manual.done == 1


def test_reload_roundtrip(root: Path) -> None:
    store = LabelStore(root)
    store.put("q01", "hsa04115", 2)
    store.add_extra("q01", "hsa04010")
    store.put("q01", "hsa04010", 1)

    again = LabelStore(root)
    assert again.merged("q01")["hsa04115"] == 2
    assert again.merged("q01")["hsa04010"] == 1
    assert again.progress().manual.done == 2


def test_qrels_can_rebuild_state_without_labels_file(root: Path) -> None:
    """删掉 labels.json 也不该丢人工劳动；客观行则不能被当成人工。"""
    _write_jsonl(
        root / "qrels.jsonl",
        [
            {"qid": "q01", "docid": "hsa04115", "grade": 2},
            {"qid": "q35", "docid": "hsa03440", "grade": 2},
        ],
    )
    store = LabelStore(root)
    assert store.progress().manual.done == 1
    assert store.merged("q35")["hsa03440"] == 2


def test_reset_clears_manual_but_keeps_objective(root: Path) -> None:
    store = LabelStore(root)
    store.put("q01", "hsa04115", 2)
    store.reset()
    assert store.progress().manual.done == 0
    assert store.merged("q35")["hsa03440"] == 2
    assert _qrels(root / "qrels.jsonl")[0]["qid"] == "q35"


def test_replace_all_ignores_unknown_and_objective(root: Path) -> None:
    store = LabelStore(root)
    accepted = store.replace_all(
        {
            "q01": {"hsa04115": 2, "hsa99999": 1},
            "q35": {"hsa03440": 0},
            "q99": {"hsa04115": 2},
        }
    )
    assert accepted == 1
    assert store.merged("q35")["hsa03440"] == 2


# ------------------------------------------------------------------ HTTP


@pytest.fixture
def server(root: Path) -> Any:
    httpd = make_server(root, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _post(url: str, payload: dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    req = urllib.request.Request(
        url, data=body, method="POST", headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def test_state_endpoint_reports_manual_progress(server: str) -> None:
    status, body = _get(f"{server}/api/state")
    assert status == 200
    payload = json.loads(body)
    assert payload["progress"]["manual_total"] == 3
    assert payload["progress"]["manual_done"] == 0
    assert payload["auto"]["q35"]["hsa04115"] == 0


def test_grade_endpoint_persists_to_disk(server: str, root: Path) -> None:
    status, body = _post(f"{server}/api/grade", {"qid": "q01", "docid": "hsa04115", "grade": 2})
    assert status == 200
    assert body["progress"]["manual_done"] == 1
    assert _qrels(root / "qrels.jsonl")[0] == {"qid": "q01", "docid": "hsa04115", "grade": 2}


def test_grade_endpoint_rejects_objective_and_garbage(server: str) -> None:
    status, body = _post(f"{server}/api/grade", {"qid": "q35", "docid": "hsa03440", "grade": 0})
    assert status == 409 and "客观" in body["error"]

    status, body = _post(
        f"{server}/api/grade", {"qid": "q01", "docid": "hsa04115", "grade": "good"}
    )
    assert status == 400

    status, _ = _post(f"{server}/api/grade", None)
    assert status == 400


def test_static_files_and_traversal(server: str) -> None:
    status, _ = _get(f"{server}/")
    assert status == 404  # tmp 目录没有 label.html，缺文件不该 500
    for bad in ("/labels.json", "/../store.py", "/%2e%2e/store.py"):
        status, _ = _get(server + bad)
        assert status == 404, bad


def test_qrels_download_sorted(server: str) -> None:
    _post(f"{server}/api/grade", {"qid": "q01", "docid": "hsa04210", "grade": 1})
    status, body = _get(f"{server}/qrels.jsonl")
    assert status == 200
    lines = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
    assert lines[0]["qid"] == "q01"
    assert any(row["docid"] == "hsa04115" and row["grade"] == 0 for row in lines)
