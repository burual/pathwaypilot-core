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
* **热 miss**：再发 N 张**同规模、不同 seed** 的图（指纹不同 → 必然 miss）。首次 miss
  与热 miss 的差才是「首次惩罚」本身：首次请求可能额外背懒加载、pydantic 请求模型
  首次建模、数值库首次热路径。**没有这个基准，就不能说「没有首次惩罚」** —— 那只
  是猜。差值为负、或落在热 miss 自身抖动内，才算没有。
  ⚠️ 两份噪声决定了它的分辨力：单次热 miss 抖 ±50ms（同一张图连测的实测跨度），
  不同 seed 的图还有约 60ms 的稳定成本差（A/B 交替实测 589 vs 651ms）。所以 N=3 时
  中位数挡不住这两个噪声，同一判定会在 +17~+125ms 之间摆；默认取 5，且**只判 100ms
  量级的差异**，判不了 20–30ms。
* **导入分解**：另起一个干净子进程，单独量 `import app.main` 与 `create_app()`，
  用来证明「启动时间全在导入，不在建 app」。

⚠️ 不写 pytest 硬断言：绝对时间随机器与杀软扫描浮动（本机 `python -c pass` 就要
  约 245ms）。本脚本产出数字供人工核对 §7.20 的表格。

用法::

    python -m eval.bench_cold_start
    python -m eval.bench_cold_start --nodes 20000 --port 8131 --json
    python -m eval.bench_cold_start --warm-misses 5
    python -m eval.bench_cold_start --warm-misses 0   # 只要分段，不判首次惩罚
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any, TypedDict

from eval.gen_large_graph import generate

__all__ = ["compare_first_vs_warm", "main", "measure_http", "measure_import"]


class HttpTiming(TypedDict):
    """一次冷启动的 HTTP 分段结果（毫秒）。"""

    startup_ms: float
    first_ms: float
    second_ms: float
    first_cache: str
    second_cache: str
    warm_ms: list[float]
    warm_cache: list[str]
    n_shown: int | None
    perceived_ms: float


#: 默认端口要避开 8000（正式）与 8123（手工探测常用），免得撞上正在跑的服务。
DEFAULT_PORT = 8130

#: 「首次惩罚」的判定下限（毫秒）。热 miss 自身就有抖动，差值小于它只能算噪声。
#: 本机实测热 miss 跨度 66–100 ms，取 50 是**更严格**的一侧：宁可多报一次假警报，
#: 也不要把真实的一次性开销说成噪声。
PENALTY_TOLERANCE_MS = 50.0

#: 热 miss 用的 seed 起点，必须与 `generate()` 的默认 seed（20261204）不同，
#: 否则第一张热图与首次那张指纹相同，会命中缓存 —— 那样量到的就不是计算成本。
WARM_SEED_BASE = 20261205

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


def compare_first_vs_warm(first_ms: float, warm_ms: Sequence[float]) -> dict[str, Any]:
    """首次 miss 与热 miss 对照：判「首次惩罚」到底存不存在。

    为什么不能只比"首次 miss 落在 1 秒内"：1 秒的预算里本来就包含真实计算，只是
    第一次请求可能**额外**背了懒加载与 pydantic 首次建模。只有拿热进程里的 miss 当
    基准，多出来的那部分才能被指认为"惩罚"。

    容差取 `max(热 miss 跨度, PENALTY_TOLERANCE_MS)`：热 miss 自己就在抖，差值小于
    抖动幅度时，任何方向都可能出现，不能当结论。
    """
    if not warm_ms:
        raise ValueError("至少需要一次热 miss 才能做对照")
    ordered = sorted(warm_ms)
    median = statistics.median(ordered)
    spread = ordered[-1] - ordered[0]
    tolerance = max(spread, PENALTY_TOLERANCE_MS)
    delta = first_ms - median
    return {
        "warm_median_ms": median,
        "warm_spread_ms": spread,
        "tolerance_ms": tolerance,
        "delta_ms": delta,
        "delta_pct": 100.0 * delta / median if median > 0 else 0.0,
        # 只有"首次明显更慢"才算惩罚；更快或差在抖动内都不算。
        "penalty": delta > tolerance,
    }


def measure_http(
    payload: dict[str, Any],
    port: int,
    *,
    warm_payloads: Sequence[dict[str, Any]] = (),
) -> HttpTiming:
    """spawn 一个 uvicorn，量「就绪」「首图 / 二次图」与可选的「热 miss」。

    端口被占用或服务起不来时抛 `RuntimeError` —— 这两种情况都拿不到可信数字，
    与其返回一个残缺的字典让调用方自己猜，不如直接失败。

    `warm_payloads` 必须是**规模相同但内容不同**的图：内容相同会命中缓存，量到的
    就不是计算成本。若真的命中了，这里直接报错而不是把 hit 时间混进 miss 样本里。
    """
    base = f"http://127.0.0.1:{port}"
    body = json.dumps(payload).encode()
    warm_bodies = [json.dumps(item).encode() for item in warm_payloads]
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
        # 「首图可用」必须在热 miss **之前**取：二次请求结束时时间轴已推进 `second_ms`，
        # 减掉它才是用户看到首图的时刻。放到热 miss 之后再算，会把 N 次热请求一起算进
        # 用户感知 —— 那是自造的慢，不是用户遇到的慢。
        perceived_ms = (time.perf_counter() - t0) * 1000.0 - second_ms
        warm_ms: list[float] = []
        warm_cache: list[str] = []
        for index, warm_body in enumerate(warm_bodies, start=1):
            elapsed_ms, warm_result = _post(f"{base}/api/viz/large-graph", warm_body)
            status = str(warm_result["data"]["spec"]["stats"].get("cache_status"))
            if status != "miss":
                raise RuntimeError(
                    f"第 {index} 张热图的 cache_status 是 {status}，不是 miss："
                    "热 miss 的 payload 必须与首次那张指纹不同"
                )
            warm_ms.append(elapsed_ms)
            warm_cache.append(status)
        return {
            "startup_ms": (ready - t0) * 1000.0,
            "first_ms": first_ms,
            "second_ms": second_ms,
            "first_cache": str(first_stats.get("cache_status")),
            "second_cache": second_stats.get("cache_status"),
            "warm_ms": warm_ms,
            "warm_cache": warm_cache,
            "n_shown": first_stats.get("n_shown"),
            "perceived_ms": perceived_ms,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def _synthetic_payload(nodes: int, communities: int, *, seed: int = 20261204) -> dict[str, Any]:
    graph = generate(node_count=nodes, community_count=communities, seed=seed)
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
    parser.add_argument(
        "--warm-misses",
        type=int,
        default=5,
        help=(
            "额外造几张不同指纹的图来量热 miss，默认 5；0 = 只量首次 miss（不判首次惩罚）。"
            "少于 5 张时中位数抗噪不够 —— 实测 N=3 的差值在 +17~+125 ms 之间摆动"
        ),
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 而非表格")
    args = parser.parse_args()
    if args.warm_misses < 0:
        parser.error("--warm-misses 不能为负")

    payload = _synthetic_payload(args.nodes, args.communities)
    warm_payloads = [
        _synthetic_payload(args.nodes, args.communities, seed=WARM_SEED_BASE + offset)
        for offset in range(args.warm_misses)
    ]
    try:
        # 先量 HTTP 再量导入：反过来的话，导入探针已经把 .pyc 都读进 OS 缓存，
        # 随后 spawn 的进程会显得"启动变快"，那是测量顺序造成的假象。
        http_stats = measure_http(payload, args.port, warm_payloads=warm_payloads)
    except RuntimeError as error:
        print(f"❌ {error}")
        return
    import_stats = measure_import()
    comparison = (
        compare_first_vs_warm(http_stats["first_ms"], http_stats["warm_ms"])
        if http_stats["warm_ms"]
        else None
    )
    result = {
        "nodes": len(payload["nodes"]),
        "edges": len(payload["edges"]),
        **{f"import_{key}": value for key, value in import_stats.items()},
        "http": http_stats,
        "first_vs_warm": comparison,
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
    ]
    if comparison is not None:
        rows.append(
            (
                f"热 miss（{len(http_stats['warm_ms'])} 次，中位）",
                comparison["warm_median_ms"],
            )
        )
        rows.append(("首次 − 热", comparison["delta_ms"]))
    rows.append(("用户感知：spawn → 首图可用", http_stats["perceived_ms"]))
    width = max(_display_width(label) for label, _ in rows)
    for label, value in rows:
        padding = " " * (width - _display_width(label))
        print(f"  {label}{padding}  {value:8.0f} ms")
    if comparison is not None:
        # 样本原样打出来：只报中位数时，事后无法判断基准是不是被单个低值拉低的。
        # 2026-12-06 就吃过这个亏 —— 3 个样本里 2 个偏低，中位被压到 742，
        # 于是差值凭空多出 40 ms，看着像「首次惩罚」。
        samples = " / ".join(f"{value:.0f}" for value in http_stats["warm_ms"])
        print(f"  热样本（执行顺序）：{samples} ms，跨度 {comparison['warm_spread_ms']:.0f} ms")
        if len(http_stats["warm_ms"]) < 5:
            print(
                "  ⚠️ 热样本少于 5 个：中位数抗噪不足，本次差值只作参照"
                "（实测 N=3 时同一判定在 +17~+125 ms 之间摆动）。"
            )
    print()
    startup = http_stats["startup_ms"]
    perceived = http_stats["perceived_ms"]
    request_ms = http_stats["first_ms"]
    print(
        f"→ 启动占用户感知的 {100.0 * startup / perceived:.0f}%；"
        f"首图可用 = 启动 {startup:.0f} ms + 首请求 {request_ms:.0f} ms。"
    )

    if comparison is None:
        # 没量热 miss 就不说"没有首次惩罚" —— 那是猜，不是测。
        print("  未量热 miss（--warm-misses 0）：不对「首次惩罚」下结论。")
        return

    spread = comparison["warm_spread_ms"]
    delta = comparison["delta_ms"]
    tolerance = comparison["tolerance_ms"]
    if comparison["penalty"]:
        print(
            f"  ⚠️ 首次 miss 比热 miss 慢 {delta:.0f} ms（+{comparison['delta_pct']:.0f}%），"
            f"超出热 miss 抖动 {spread:.0f} ms → **存在首次惩罚**，值得再拆一层。"
        )
    else:
        # 「没超出容差」只能界定上限，不能说成「没有」：多轮实测的中位是 +40 ms 上下，
        # 单轮还出现过 −21 ms 与 +125 ms —— 一次性开销确实存在，只是远小于噪声。
        print(
            f"  ✅ 首次 − 热 = {delta:+.0f} ms（{comparison['delta_pct']:+.0f}%），"
            f"未超出容差 {tolerance:.0f} ms（热 miss 自身抖动 {spread:.0f} ms）"
            f" → 一次性开销 ≤ {tolerance:.0f} ms，不构成可感知惩罚。"
        )
        print(
            f"  首请求 {request_ms:.0f} ms 的主体是算法成本（γ 扫描 + 聚合 + 布局）；"
            f"那点一次性初始化预热也预支不了 —— 预热要先付它。"
        )


if __name__ == "__main__":
    main()
