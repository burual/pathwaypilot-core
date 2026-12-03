"""标注服务：用 HTTP 提供标注页，并把每一次打分直接写进磁盘。

上一版走的是 ``file://`` + 浏览器下载，被 Edge 静默拦掉，而且标注只存在
``localStorage`` 里、外部无法核对。这里把它拆成两件事：

* **静态页由 HTTP 提供**，``fetch`` 不再跨 ``file://`` 受限，导出/导入都不必
  依赖下载权限；
* **写操作落到磁盘**，每点一次等级就 ``POST /api/grade``，由
  :class:`eval.store.LabelStore` 原子重写 ``eval/labels.json`` 与
  ``eval/qrels.jsonl``。关页面、换浏览器、换设备都不影响进度。

用法::

    python -m eval.serve              # 起服务并打开浏览器
    python -m eval.serve --status     # 只看进度，不起服务
    python -m eval.serve --port 8902 --no-browser

只监听 ``127.0.0.1``：标注数据是半成品，不该出现在局域网上。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import mimetypes
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from eval.store import ConflictError, LabelError, LabelStore

__all__ = ["DEFAULT_PORT", "main", "make_server"]

DEFAULT_PORT = 8901

#: 不出现在静态目录里的文件：前者是机器状态，后者由 /api/qrels 现生成
_HIDDEN = frozenset({"labels.json", "qrels.jsonl"})


class _Handler(BaseHTTPRequestHandler):
    server_version = "PathwayPilotLabel/1.0"
    protocol_version = "HTTP/1.1"

    store: LabelStore
    root: Path
    lock: threading.Lock

    # ------------------------------------------------------------ 工具

    def log_message(self, fmt: str, *args: Any) -> None:
        # 每打一次分就一条 GET /api/state 之类的噪音没有价值，写操作单独打
        if self.command == "POST":
            sys.stderr.write("  %s %s\n" % (self.command, self.path))

    def _send(
        self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        self._send(
            status,
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def _error(self, status: int, message: str) -> None:
        self._json({"ok": False, "error": message}, status)

    def _text(
        self,
        text: str,
        ctype: str = "text/plain; charset=utf-8",
        extra: dict[str, str] | None = None,
    ) -> None:
        self._send(HTTPStatus.OK, text.encode("utf-8"), ctype, extra)

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            raise LabelError("请求体为空")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LabelError(f"请求体不是合法 JSON：{exc}") from exc
        if not isinstance(payload, dict):
            raise LabelError("请求体必须是 JSON 对象")
        return payload

    # ------------------------------------------------------------ GET

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html", "/label.html"):
            return self._file(self.root / "label.html")
        if path == "/api/state":
            with self.lock:
                return self._json({"ok": True, **self.store.snapshot()})
        if path in ("/api/qrels", "/qrels.jsonl"):
            with self.lock:
                text = self.store.qrels_text()
            extra = (
                {"Content-Disposition": 'attachment; filename="qrels.jsonl"'}
                if path.endswith(".jsonl")
                else None
            )
            return self._text(text, "application/x-ndjson; charset=utf-8", extra)
        return self._static(path)

    def _static(self, path: str) -> None:
        name = path.lstrip("/")
        if not name or "/" in name or "\\" in name or name.startswith(".") or name in _HIDDEN:
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        target = self.root / name
        if not target.is_file():
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        return self._file(target)

    def _file(self, target: Path) -> None:
        if not target.is_file():
            return self._error(
                HTTPStatus.NOT_FOUND, f"{target.name} 不存在，先跑 python -m eval.build_pool"
            )
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(HTTPStatus.OK, target.read_bytes(), ctype)

    # ------------------------------------------------------------ POST

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        handlers = {
            "/api/grade": self._post_grade,
            "/api/extra": self._post_extra,
            "/api/import": self._post_import,
            "/api/reset": self._post_reset,
        }
        handler = handlers.get(path)
        if handler is None:
            return self._error(HTTPStatus.NOT_FOUND, f"未知接口 {path}")
        try:
            payload = self._read_json()
        except LabelError as exc:
            return self._error(HTTPStatus.BAD_REQUEST, str(exc))
        with self.lock:
            try:
                handler(payload)
            except ConflictError as exc:
                return self._error(HTTPStatus.CONFLICT, str(exc))
            except LabelError as exc:
                return self._error(HTTPStatus.BAD_REQUEST, str(exc))
        # handler 内部已发响应

    def _ok(self, **fields: Any) -> None:
        progress = self.store.progress().as_dict()
        self._json({"ok": True, "progress": progress, **fields})

    def _post_grade(self, payload: dict[str, Any]) -> None:
        qid = payload.get("qid")
        docid = payload.get("docid")
        if not qid or not docid:
            raise LabelError("qid 与 docid 必填")
        raw = payload.get("grade")
        if raw is not None and not isinstance(raw, int):
            raise LabelError(f"grade 必须是整数或 null，收到 {type(raw).__name__}")
        prev = self.store.put(str(qid), str(docid), raw)
        self._ok(qid=qid, docid=docid, prev=prev, grade=raw)

    def _post_extra(self, payload: dict[str, Any]) -> None:
        qid = payload.get("qid")
        docid = payload.get("docid")
        if not qid or not docid:
            raise LabelError("qid 与 docid 必填")
        added = self.store.add_extra(str(qid), str(docid))
        self._ok(qid=qid, docid=docid, added=added)

    def _post_import(self, payload: dict[str, Any]) -> None:
        grades = payload.get("grades")
        if not isinstance(grades, dict):
            raise LabelError("grades 必须是 {qid: {docid: grade}}")
        accepted = self.store.replace_all(grades)
        self._ok(accepted=accepted)

    def _post_reset(self, payload: dict[str, Any]) -> None:
        self.store.reset()
        self._ok()


def make_server(root: Path, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    store = LabelStore(root)
    handler = type(
        "BoundHandler",
        (_Handler,),
        {"store": store, "root": Path(root), "lock": threading.Lock()},
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    httpd.daemon_threads = True
    return httpd


def _print_status(store: LabelStore) -> None:
    p = store.progress()
    print(
        "人工标注　%d / %d 候选　（query %d / %d 条已全打）"
        % (p.manual.done, p.manual.total, p.manual_queries_done, p.manual_queries)
    )
    print("客观标注　%d 条（由通路基因表推导，不需要人工）" % p.auto.total)
    print("落盘文件　%s" % store.qrels_path)
    if p.manual.done == 0:
        print("\n注意：人工部分还是 0。gene 类那 6 条 query 是自动标注，不算工作量。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.serve", description="标注服务")
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent, help="eval 目录"
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--status", action="store_true", help="只打印进度，不起服务")
    parser.add_argument("--no-browser", action="store_true", help="不要自动打开浏览器")
    args = parser.parse_args(argv)

    try:
        store = LabelStore(args.root)
    except LabelError as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        return 2

    if args.status:
        _print_status(store)
        return 0

    try:
        httpd = make_server(args.root, args.port)
    except OSError as exc:
        print(f"端口 {args.port} 起不来：{exc}", file=sys.stderr)
        print(f"换一个：python -m eval.serve --port {args.port + 1}", file=sys.stderr)
        return 2

    url = f"http://127.0.0.1:{args.port}/"
    print(f"标注服务已启动　{url}")
    print("每次打分自动写入 eval/qrels.jsonl；Ctrl+C 结束。")
    _print_status(store)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    with contextlib.suppress(BrokenPipeError):
        raise SystemExit(main())
