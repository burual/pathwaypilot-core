"""viz/stability.py — 布局稳定性：漂移度量、增量种子、进程内快照缓存。

**要解决的问题不是"力导向有随机性"**。实测（91 条语料）在完全相同输入上重跑两次，
位移中位数是 **0.0** —— 力导向用黄金角螺旋初始化、``default_rng(0)`` 抖动，本身
确定性。真正的漂移来自两处：

1. **输入顺序**。节点数组顺序一变（BM25 并列、SQLite 执行计划、MMR 的 tie-break
   跨过分界），螺旋初始化的起点全变，力导向收敛到另一个局部最优。实测把 12 个
   节点**倒序**再画：位移中位数 0.32–0.46（画布对角线归一），整张图完全认不出。
   这是最常见的"我刷了一下，图变了"。
2. **节点集合变化**。``limit`` 从 12 改到 13，只多一个节点，但 ``n`` 变了 → 理想
   边长变了 → 整张图重新收敛。实测 `pathway` 的漂移 0.32。

对策与这里的 API 一一对应：

* 顺序问题 → 布局内部**按 id 规范化节点顺序**（在 `viz.network` 里做，见
  `_canonical_order`），与输入顺序无关；
* 集合变化 → 用上一次的坐标做**增量种子**（:class:`LayoutSnapshot`），只做少量
  低温柔化；新增节点用**邻居质心**插值，不参与全局重排；
* 度量 → :func:`measure_drift`，验收线 :data:`DEFAULT_DRIFT_BUDGET` = 0.15
  （节点位移中位数 / 画布对角线）。

**为什么不存"像素坐标"了事**：布局内部在归一化空间里跑（``_fit_canvas`` 之前），
像素坐标是"归一化 × 等比缩放 + 平移 + y 翻转"的结果，缩放系数依赖本次节点集的
包围盒。种子必须在归一化空间里给，否则换一次画布尺寸就整体错位。快照同时存两份：
``unit`` 用于下次做种子，``pixels`` 用于度量漂移（用户看到的是像素）。
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_DRIFT_BUDGET",
    "DriftReport",
    "LayoutCache",
    "LayoutSnapshot",
    "drift_stats",
    "measure_drift",
]

#: 漂移预算：节点位移中位数 / 画布对角线。0.15 是"还能认出是同一张图"的经验上限，
#: 来自 mental-map 实验的常规取值；定得更严（0.05）会让"加一个节点"必然失败，
#: 因为仅包围盒变化带来的等比缩放就超过它。
DEFAULT_DRIFT_BUDGET = 0.15

#: 归一化坐标 = 像素坐标反解用的锚点。与 `viz.network` 的画布默认值保持一致。
DEFAULT_CANVAS: tuple[float, float] = (960.0, 640.0)


@dataclass(frozen=True, slots=True)
class DriftReport:
    """两次布局之间的位移统计。

    ``cost`` 用中位数而不是均值：新增/删除节点附近的位移是重排的正常代价，均值会被
    少数离群点主导，而"大多数节点有没有乱跑"才是用户感知到的稳定性。
    ``worst``（p90）用来看尾部：中位数 0.05 但 p90 是 0.8，说明图被撕成了两半。
    """

    cost: float
    worst: float
    matched: int
    added: int
    removed: int

    @property
    def within_budget(self) -> bool:
        return self.cost <= DEFAULT_DRIFT_BUDGET

    def as_dict(self) -> dict[str, float | int | bool | None]:
        return {
            "drift_cost": round(self.cost, 4),
            "drift_worst": round(self.worst, 4),
            "drift_matched": self.matched,
            "drift_added": self.added,
            "drift_removed": self.removed,
            "drift_within_budget": self.within_budget,
        }


def measure_drift(
    previous: Mapping[str, tuple[float, float]],
    current: Mapping[str, tuple[float, float]],
    *,
    width: float = DEFAULT_CANVAS[0],
    height: float = DEFAULT_CANVAS[1],
) -> DriftReport | None:
    """比较两次布局里**同名节点**的位移，按画布对角线归一。

    只对两次都存在的节点计分；新增/消失的节点单独计数 —— 它们"位移无穷大"，
    混进中位数会让"加了一个节点"看起来像"整张图崩了"。

    没有交集时返回 ``None``：这不是"漂移为 0"，而是"无从比较"。返回 0.0 会让
    调用方以为稳如磐石。
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"画布尺寸必须为正，当前为 {width}×{height}")

    shared = sorted(set(previous) & set(current))
    added = len(set(current) - set(previous))
    removed = len(set(previous) - set(current))
    if not shared:
        return None

    diagonal = math.hypot(width, height)
    distances = sorted(math.dist(previous[key], current[key]) for key in shared)
    median = statistics.median(distances)
    # p90 用最近秩取上界：n=3 时也不至于退化成 max（那样尾部就失去意义了）。
    rank = min(len(distances) - 1, int(round(0.9 * (len(distances) - 1))))
    return DriftReport(
        cost=median / diagonal,
        worst=distances[rank] / diagonal,
        matched=len(shared),
        added=added,
        removed=removed,
    )


def drift_stats(drift: DriftReport | None) -> dict[str, float | int | bool | None]:
    """把漂移压成 ``stats`` 里的一组字段，**键集合恒定**。

    没有可比对象时每个键都返回 ``None``，而不是把键省掉：调用方（前端 / LLM）
    不该为了读一个指标先判断字段在不在。
    """
    if drift is None:
        return {
            "drift_cost": None,
            "drift_worst": None,
            "drift_matched": 0,
            "drift_added": 0,
            "drift_removed": 0,
            "drift_within_budget": None,
        }
    return drift.as_dict()


@dataclass(frozen=True, slots=True)
class LayoutSnapshot:
    """一次布局的可复用成果：归一化坐标（做种子）+ 像素坐标（度量漂移）。"""

    unit: Mapping[str, tuple[float, float]]
    pixels: Mapping[str, tuple[float, float]]
    canvas: tuple[float, float] = DEFAULT_CANVAS
    #: 生成时刻（``time.monotonic()``），缓存用来判过期。
    created_at: float = field(default_factory=time.monotonic)

    @property
    def size(self) -> int:
        return len(self.unit)

    def coverage(self, ids: Sequence[str]) -> float:
        """这批节点里有多少比例能从上一次布局拿到位置（0–1）。

        低于一半就不值得做增量了：一半新一半旧，等于让力导向用残缺的初始条件
        再收敛一次，结果既不稳也不准。
        """
        if not ids:
            return 0.0
        known = sum(1 for item in ids if item in self.unit)
        return known / len(ids)


class LayoutCache:
    """按调用方给的 key 保存最近一次布局（进程内、TTL + 容量上限）。

    **key 由调用方决定，因为"什么算同一次请求"是业务判断**：检索图的 key 是查询词
    与几何参数，但**不含 `limit`** —— 含了就永远命中不了，而"改 limit 后画面别乱跳"
    恰恰是这里最想要的效果。节点集合变化由 :meth:`LayoutSnapshot.coverage` 兜底。

    ⚠️ 进程内缓存不跨 worker。多进程部署时每个 worker 各有一份，用户可能轮询到
    不同 worker 而看到不同布局 —— 那种情况下应该换成 Redis（与 `utils.cache` 同构）。
    单进程 uvicorn 是当前部署形态，所以先用内存。
    """

    def __init__(self, *, ttl: float = 900.0, max_entries: int = 64) -> None:
        if ttl <= 0:
            raise ValueError("ttl 必须为正")
        if max_entries <= 0:
            raise ValueError("max_entries 必须为正")
        self._ttl = ttl
        self._max_entries = max_entries
        self._items: dict[str, LayoutSnapshot] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str, *, now: float | None = None) -> LayoutSnapshot | None:
        moment = time.monotonic() if now is None else now
        snapshot = self._items.get(key)
        if snapshot is None:
            self.misses += 1
            return None
        if moment - snapshot.created_at > self._ttl:
            # 过期就删：留着既占内存，又会在 key 复用时给出"陈旧但看起来有效"的种子。
            del self._items[key]
            self.misses += 1
            return None
        # 命中后挪到末尾，实现 LRU 淘汰顺序（dict 保序）。
        self._items.pop(key)
        self._items[key] = snapshot
        self.hits += 1
        return snapshot

    def put(self, key: str, snapshot: LayoutSnapshot) -> None:
        self._items.pop(key, None)
        self._items[key] = snapshot
        while len(self._items) > self._max_entries:
            oldest = next(iter(self._items))
            del self._items[oldest]

    def clear(self) -> None:
        self._items.clear()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._items)
