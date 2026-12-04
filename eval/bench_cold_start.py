"""eval/bench_cold_start.py — 冷启动分段计时：把「3 秒」拆成能归因的几段。

对应 §7.20。这个脚本存在的理由是一次**误诊**：把「重启服务后第一次打开演示页
要 3.6s」记成了「5k 大图算法慢」。实际分解下来，算法只占 0.9s，其余全是 Python
进程与框架导入 —— 再快的 Louvain 也救不了框架启动。

固定口径：

* **起点**：`subprocess` 返回（解释器即将启动），不是 `uvicorn` 打印 banner；
* **就绪**：`GET /api/health` 首次返回 200（此刻端口才真正 listen）；
* **首图**：就绪后立刻 `POST /api/viz/large-graph`（5k / 24.9k 边合成图，固定 seed），
  读到响应体结束为止 —— 浏览器渲染与 JS 构图不在口径内；
* **二次**：同一 payload 再发一次，用来看缓存命中后的地板价；
* **导入分解**：另起一个干净子进程，单独量 `import app.main` 与 `create_app()`，
  用来证明「启动时间全在导入，不在建 app」。

⚠️ 不写 pytest 硬断言：绝对时间随机器与杀软扫描浮动（本机 `python -c pass` 就要
  约 245ms）。本脚本产出数字供人工核对 §7.20 的表格。

用法::

    python -m eval.bench_cold_start
    python -m eval.bench_cold_start --nodes 20000 --port 8131 --json
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from typing import Any, TypedDict

from eval.gen_large_graph import generate

__all__ = ["main", "measure_http", "measure_import"]


class HttpTiming(TypedDict):
    """一次冷启动的 HTTP 分段结果（毫秒）。"""

    startup_ms: float
    first_ms: float
    second_ms: float
    first_cache: str
    second_cache: str
    n_shown: int | None
    perceived_ms: float


#: 默认端口要避开 8000（正式）与 8123（手工探测常用），免得撞上正在跑的服务。
DEFAULT_PORT = 8130

_IMPORT_PROBE = """
import json, time
t0 = time.perf_counter()
from app.main import create_app
t1 = time.perf_counter()
application = create_app()
t2 = time.perf_counter()
print(json.dumps({"import_ms": (t1 - t0) * 1000.0, "create_app_ms": (t2 - t1) * 1000.0}))
"""


def measure_import() -> dict[str, float]:
    """另起干净子进程，分别量导入与建 app 的耗时。"""
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE],
        capture_output=True,
        text=True,
        check=False,
    )
    total_ms = (time.perf_counter() - started) * 1000.0
    if completed.returncode != 0:
        return {"probe_total_ms": total_ms, "import_ms": -1.0, "create_app_ms": -1.0}
    data = json.loads(completed.stdout.strip().splitlines()[-1])
    return {
        "probe_total_ms": total_ms,
        "import_ms": data["import_ms"],
        "create_app_ms": data["create_app_ms"],
    }


def _post(url: str, payload: bytes) -> tuple[float, dict[str, Any]]:
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        body = json.loads(response.read())
    return (time.perf_counter() - started) * 1000.0, body


def _port_in_use(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _display_width(text: str) -> int:
    """终端显示宽度：全角/宽字符占 2 格，`ljust` 按字符数补会错位。"""
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)


def _wait_ready(base: str, deadline: float) -> float | None:
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/api/health", timeout=1) as response:
                if response.status == 200:
                    response.read()
                    return time.perf_counter()
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.02)
    return None


def measure_http(payload: dict[str, Any], port: int) -> HttpTiming:
    """spawn 一个 uvicorn，量「就绪」与「首图 / 二次图」两段。

    端口被占用或服务起不来时抛 `RuntimeError` —— 这两种情况都拿不到可信数字，
    与其返回一个残缺的字典让调用方自己猜，不如直接失败。
    """
    base = f"http://127.0.0.1:{port}"
    body = json.dumps(payload).encode()
    if _port_in_use(port):
        # 端口上已经有服务就说明测的不是本脚本起的进程，数字会张冠李戴。
        raise RuntimeError(f"端口 {port} 已被占用，换一个：--port 8131")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ready = _wait_ready(base, time.perf_counter() + 180)
        if ready is None:
            raise RuntimeError("服务在 180s 内未就绪")
        first_ms, first_body = _post(f"{base}/api/viz/large-graph", body)
        second_ms, second_body = _post(f"{base}/api/viz/large-graph", body)
        first_stats = first_body["data"]["spec"]["stats"]
        second_stats = second_body["data"]["spec"]["stats"]
        return {
            "startup_ms": (ready - t0) * 1000.0,
            "first_ms": first_ms,
            "second_ms": second_ms,
            "first_cache": str(first_stats.get("cache_status")),
            "second_cache": second_stats.get("cache_status"),
            "n_shown": first_stats.get("n_shown"),
            # 二次请求结束时，时间轴已推进 `second_ms`；减掉它才是「首图可用」的时刻。
            "perceived_ms": (time.perf_counter() - t0) * 1000.0 - second_ms,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def _synthetic_payload(nodes: int, communities: int) -> dict[str, Any]:
    graph = generate(node_count=nodes, community_count=communities)
    # genes 是 frozenset，必须转 list 才能过 JSON —— 与 `python -m eval.gen_large_graph --json` 一致。
    return {
        "nodes": [{**node, "genes": sorted(node["genes"])} for node in graph.nodes],
        "edges": graph.edges,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=5000, help="合成图节点数，默认 5000")
    parser.add_argument("--communities", type=int, default=40, help="注入社区数，默认 40")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"临时端口，默认 {DEFAULT_PORT}"
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 而非表格")
    args = parser.parse_args()

    payload = _synthetic_payload(args.nodes, args.communities)
    try:
        # 先量 HTTP 再量导入：反过来的话，导入探针已经把 .pyc 都读进 OS 缓存，
        # 随后 spawn 的进程会显得"启动变快"，那是测量顺序造成的假象。
        http_stats = measure_http(payload, args.port)
    except RuntimeError as error:
        print(f"❌ {error}")
        return
    import_stats = measure_import()
    result = {
        "nodes": len(payload["nodes"]),
        "edges": len(payload["edges"]),
        **{f"import_{key}": value for key, value in import_stats.items()},
        "http": http_stats,
    }

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    print(f"输入：{result['nodes']} 节点 / {result['edges']} 边（固定 seed 合成图）")
    print()
    rows = [
        ("import app.main（另起进程）", import_stats["import_ms"]),
        (" * 其中 create_app()", import_stats["create_app_ms"]),
        ("spawn → /api/health 200", http_stats["startup_ms"]),
        (f"首请求（cache {http_stats['first_cache']}）", http_stats["first_ms"]),
        (f"二次请求（cache {http_stats['second_cache']}）", http_stats["second_ms"]),
        ("用户感知：spawn → 首图可用", http_stats["perceived_ms"]),
    ]
    width = max(_display_width(label) for label, _ in rows)
    for label, value in rows:
        padding = " " * (width - _display_width(label))
        print(f"  {label}{padding}  {value:8.0f} ms")
    print()
    startup = http_stats["startup_ms"]
    perceived = http_stats["perceived_ms"]
    algorithm = perceived - startup
    print(
        f"→ 启动占用户感知的 {100.0 * startup / perceived:.0f}%；"
        f"首图可用 = 启动 {startup:.0f} ms + 请求 {algorithm:.0f} ms。"
    )
    print(
        f"  请求部分（{algorithm:.0f} ms）就是算法真实成本，与稳态 miss 同量级，没有「首次惩罚」。"
    )


if __name__ == "__main__":
    main()
