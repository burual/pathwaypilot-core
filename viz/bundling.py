"""viz/bundling.py — 边捆绑（edge bundling）的几何层。

## 为什么需要边捆绑

通路网络图的边不是"关系"，而是"共享基因数的证据"。当 150 个节点有 450 条边时，
大量连线在同一片区域交叉重叠，读者看到的是灰雾，不是结构。边捆绑把**同一对
分组之间**的连线拉成互相靠拢的曲线，让"这两簇之间联系很多"变成一个可见的
粗束，而不是 40 根各自为政的细线。

## 这里用什么几何

分组锚点 + 三次 Bézier：

```text
anchor = (centroid(组 A) + centroid(组 B)) / 2      # 两个分组质点的中点
C1     = lerp(P_u, anchor, strength)               # 起点侧控制点
C2     = lerp(P_v, anchor, strength)               # 终点侧控制点
曲线   = Bézier(P_u, C1, C2, P_v)                   # 端点严格不动
```

选 Bézier 而不是"折线穿过锚点"，是因为折线在中点必然是个尖角，密集时会形成
一片锯齿；三次曲线在端点处切线连续，读起来是"弯出去再弯回来"。

**同组内部的边保持直线**：它们的两个端点本来就挨着，硬拉向本组质点会变成
以质点为心的星形，反而制造假结构。这也是 `strength` 只在跨组边上生效的原因。

## 诚实性契约

捆绑改的是**画出来的坐标**，不改数据里的 `edges`（source/target 仍是真实端点），
也不改布局。因此：

* `stats["edge_bundle"]` 必须回传是否启用、强度、分组数、被捆绑的边数；
* 质量指标（stress / crossings）算的是**直线骨架**，不是曲线 —— 调用方不能
  拿它宣称"捆绑后交叉更少"（捆绑可能增加局部交叉，这是为可读性付的代价）。

## 零依赖

只用标准库。分组可以由调用方给（社区检测结果），也可以在没给时按**枢纽**
（度数最高的若干个节点）退让 —— 这样单独调用 `build_network_spec(bundle=0.4)`
也能工作，不需要先跑一遍 Louvain。
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

__all__ = [
    "DEFAULT_BUNDLE_SEGMENTS",
    "DEFAULT_HUB_COUNT",
    "BundledEdges",
    "bundle_edges",
    "hub_groups",
]

#: 每条边采样成多少段（段数 + 1 = 折线点数）
DEFAULT_BUNDLE_SEGMENTS = 12
#: 未给分组时用多少个枢纽做锚点
DEFAULT_HUB_COUNT = 8
#: 浮点比较容差
_EPS = 1e-12

Point = tuple[float, float]


@dataclass(frozen=True)
class BundledEdges:
    """一次捆绑的结果：逐边折线 + 过程统计。

    `polylines` 与输入的 `links` **一一对应且同序**，每条折线至少两个点，
    首尾点与输入坐标逐位相同（端点不允许被"捆"到别处）。
    """

    polylines: list[tuple[Point, ...]]
    groups: dict[str, int]
    bundled: int
    straight: int
    group_count: int


def _centroid(points: Sequence[Point]) -> Point:
    count = len(points)
    return (
        math.fsum(point[0] for point in points) / count,
        math.fsum(point[1] for point in points) / count,
    )


def _lerp(start: Point, end: Point, weight: float) -> Point:
    return (
        start[0] + (end[0] - start[0]) * weight,
        start[1] + (end[1] - start[1]) * weight,
    )


def _bezier(p0: Point, c1: Point, c2: Point, p3: Point, t: float) -> Point:
    """三次 Bézier 在参数 t 处的点（de Casteljau 展开式）。"""
    mt = 1.0 - t
    a = mt * mt * mt
    b = 3.0 * mt * mt * t
    c = 3.0 * mt * t * t
    d = t * t * t
    return (
        a * p0[0] + b * c1[0] + c * c2[0] + d * p3[0],
        a * p0[1] + b * c1[1] + c * c2[1] + d * p3[1],
    )


def hub_groups(
    positions: Mapping[str, Point],
    links: Sequence[tuple[str, str]],
    *,
    hub_count: int = DEFAULT_HUB_COUNT,
) -> dict[str, int]:
    """没有分组信息时，按"最近枢纽"分组。

    枢纽 = 度数最高的 `hub_count` 个节点；其余节点归到欧氏距离最近的枢纽。
    这套分组只为给捆绑提供锚点，**不宣称任何语义**（不是社区，不要拿去解释）。

    确定性的三道保证：度数并列按 id 排序、枢纽列表按 (-度数, id) 排序、
    等距时取 id 较小的枢纽。
    """
    if hub_count < 1:
        raise ValueError(f"hub_count 必须 ≥ 1，当前为 {hub_count}")

    degree: Counter[str] = Counter()
    for source, target in links:
        degree[source] += 1
        degree[target] += 1
    known = [node for node in degree if node in positions]
    if not known:
        return {}

    hubs = sorted(known, key=lambda node: (-degree[node], node))[:hub_count]
    # 枢纽编号取排序后的下标：与"哪个枢纽度数最高"解耦，社区号只是标签
    ordered_hubs = sorted(hubs)
    hub_index = {hub: index for index, hub in enumerate(ordered_hubs)}
    groups: dict[str, int] = dict(hub_index)
    for node in sorted(known):
        if node in hub_index:
            continue
        point = positions[node]
        best = min(
            ordered_hubs,
            key=lambda hub: (
                (positions[hub][0] - point[0]) ** 2 + (positions[hub][1] - point[1]) ** 2,
                hub,
            ),
        )
        groups[node] = hub_index[best]
    return groups


def bundle_edges(
    positions: Mapping[str, Point],
    links: Sequence[tuple[str, str]],
    *,
    strength: float = 0.5,
    segments: int = DEFAULT_BUNDLE_SEGMENTS,
    groups: Mapping[str, int] | None = None,
    hub_count: int = DEFAULT_HUB_COUNT,
) -> BundledEdges:
    """把每条边展开成折线；跨组边弯向两组的公共锚点。

    参数
    ----
    strength:
        0 → 全部直线（与捆绑前逐位一致，用于开关）；1 → 曲线在中点完全贴到锚点
        （极端值会让边挤成一束，通常 0.3–0.6 可读）。
    segments:
        曲线采样段数，越大越平滑、点数越多。
    groups:
        节点 → 分组号。缺省时用 :func:`hub_groups` 退让。

    返回的折线首尾点与 `positions` 中对应坐标**逐位相同**：捆绑不允许移动端点，
    否则"这条线连到谁"就说不清了。
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength 必须在 [0, 1] 内，当前为 {strength}")
    if segments < 1:
        raise ValueError(f"segments 必须 ≥ 1，当前为 {segments}")

    missing = sorted({node for link in links for node in link if node not in positions})
    if missing:
        raise KeyError(f"边引用了没有坐标的节点：{missing[:5]}")

    resolved = (
        dict(groups) if groups is not None else hub_groups(positions, links, hub_count=hub_count)
    )

    # 锚点 = 分组的空间质心，用**该分组里所有有坐标的节点**算，而不是只看
    # "这一条边连了谁"。后者会让只有一条边的组退化成"锚点落在弦上"（等于不弯），
    # 并且加一条边就会挪动锚点 —— 同一批节点画两次不一样。
    members: dict[int, dict[str, None]] = defaultdict(dict)
    for node, group in resolved.items():
        if node in positions:
            members[group][node] = None
    centroids = {
        group: _centroid([positions[node] for node in nodes]) for group, nodes in members.items()
    }

    polylines: list[tuple[Point, ...]] = []
    bundled = 0
    straight = 0
    for source, target in links:
        start = positions[source]
        end = positions[target]
        group_start = resolved.get(source, -1)
        group_end = resolved.get(target, -1)
        if strength <= 0.0 or group_start == group_end:
            polylines.append((start, end))
            straight += 1
            continue

        anchor = _lerp(centroids[group_start], centroids[group_end], 0.5)
        control_start = _lerp(start, anchor, strength)
        control_end = _lerp(end, anchor, strength)
        curve = [
            _bezier(start, control_start, control_end, end, index / segments)
            for index in range(segments + 1)
        ]
        # 端点强制回填：Bézier 在 t=0/1 处数学上就等于端点，但少一次
        # "浮点是否严格相等"的争论 —— 端点必须是**输入的那个值**。
        curve[0] = start
        curve[-1] = end
        polylines.append(tuple(curve))
        bundled += 1

    return BundledEdges(
        polylines=polylines,
        groups=resolved,
        bundled=bundled,
        straight=straight,
        group_count=len(set(resolved.values())),
    )
