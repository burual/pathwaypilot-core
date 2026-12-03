"""viz/salience.py — 相关性守恒映射（P1.1）。

## 这个模块解决什么

力导向布局是"几何公平"的：它只关心谁离谁近，完全不知道哪个节点更相关。
于是会出现典型的视觉误导 —— 被挤在画布中心的低相关节点，看起来比角落里
的高相关节点更重要。用户读错，接进来的大模型也会读错（它比人更信"图上看着
显眼"这件事）。

本模块建立一条**单调映射链**，把检索分数 ``r(p)`` 一路送到视觉通道上：

```
r(p) ──单调增──> size(p)      ∝ sqrt(r)   （面积正比于 r，视觉上最接近"量感"）
     ──单调增──> opacity(p)   ∈ [0.35, 1]
     ──单调减──> z_order(p)                 （低相关先画，高相关压在上面）
     ──单调增──> label_priority(p)          （标签名额优先给高相关节点）
```

四个通道必须**同向**。任何一个反向（比如透明度用了 ``1 - t``），都会让两个
通道互相抵消，"显著性"退化成噪声 —— 这比不做映射更糟。

## 为什么必须可测

「图好看」和「图诚实」是两件事，而且经常冲突。所以这里不自己拍脑袋定义
"显著性"，而是显式给出：

    visual_salience = w_size·size + w_opacity·opacity + w_label·label_shown

然后对 ``rank(r)`` 与 ``rank(visual_salience)`` 求 Spearman 相关系数：

    Spearman ≥ 0.80   ← 验收线（见 docs/RETRIEVAL_VIZ_JOINT_OPTIMIZATION.md §5.1）

（``w_label`` 默认为 0：标签是离散且有名额上限的通道，并列分数下必然要在
并列组内拆分，把它计入加权标量会让指标被这种任意拆分主导，详见
:class:`SaliencePolicy`。标签通道的守恒交给下面的硬门禁。）

用**秩相关**而不是 Pearson 有两个原因：① 映射本身是非线性的（sqrt），Pearson
会被形状惩罚，测的其实是"像不像直线"；② 我们只承诺"顺序不变"，不承诺
"比例不变"。

## 软指标之外还有硬门禁

加权标量天生会**稀释单通道故障**：尺寸权重 0.9、透明度 0.1 时，把透明度整体
反向，Spearman 依然达标，而"越不重要越显眼"已经成立。所以真正的一票否决是
:func:`broken_channels` —— 按分数排序后逐对检查四个通道有没有反向。两者分工：

* 硬门禁：方向错 → 立刻 ``violated``；
* Spearman：方向都对但权重失衡、顺序局部错乱 → 才会跌破 0.80。

## 退化情形要诚实说明

* 所有节点同分（单条通路的内部节点就是这种）→ 没有任何顺序可守恒。
  Spearman 无定义（分母为 0），此时**不能**报 1.0 冒充"通过"，应报
  ``status="degenerate"`` 让调用方去解释原因。
* 部分节点没有分数 → 缺失值按**最低分**处理（不是平均值：平均会把未知节点
  抬到中位，凭空制造"中等重要"的假象），并由调用方补一条 warning。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Sequence

__all__ = [
    "SPEARMAN_MIN",
    "Conservation",
    "Salience",
    "SaliencePolicy",
    "assign_salience",
    "broken_channels",
    "conservation",
    "normalize_scores",
    "spearman_rank",
    "visual_salience",
]

#: 验收线。低于它说明映射链被破坏了（某处反向、被度数覆盖、或权重失衡）。
SPEARMAN_MIN = 0.8


@dataclass(frozen=True, slots=True)
class SaliencePolicy:
    """各视觉通道的取值范围与权重。

    默认值不是随便调的：

    * ``size`` 6–22 px —— 6px 是仍能看出"这是个点"的下限，22px 在 960×640 的
      画布上正好不糊成一片；
    * ``opacity`` 下限 0.35 —— 再低就会出现"看得到边、看不到点"的断裂感，
      而且低相关节点也需要**可读**（用户恰恰要靠它判断"这个不重要"）；
    * 权重 size 0.5 / opacity 0.35 —— 尺寸是最强的"量感"线索，透明度次之。

    ⚠️ ``weight_label`` 默认为 **0**，不是 0.15。理由是一次真实数据打出来的：
    BM25 常把一批文档归一化成同一个分数（实测 ``signaling`` 的 6 条命中里 5 条
    并列 0.9842），而标签名额只有 N 个，必须在并列组内拆开才读得懂图。一旦把这
    种"并列组内的任意取舍"计入加权显著性，秩相关就会被它主导（6 个节点、5 个
    并列时为 0.71），于是一张映射完全正确的图被判成"守恒被破坏" —— 假警报比
    没有警报更糟，它会训练使用者忽略 warning。

    标签通道并非不受约束：它的守恒由 :func:`broken_channels` 的**逐对硬门禁**
    精确保证（低相关节点不得比高相关节点先拿到标签），不需要再进软指标。
    """

    size_min: float = 6.0
    size_max: float = 22.0
    opacity_min: float = 0.35
    opacity_max: float = 1.0
    weight_size: float = 0.5
    weight_opacity: float = 0.35
    weight_label: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.opacity_min <= self.opacity_max <= 1.0:
            raise ValueError(
                f"opacity 区间必须满足 0 ≤ min ≤ max ≤ 1，当前为 "
                f"[{self.opacity_min}, {self.opacity_max}]"
            )
        if self.size_min <= 0 or self.size_max < self.size_min:
            raise ValueError(
                f"size 区间必须满足 0 < min ≤ max，当前为 [{self.size_min}, {self.size_max}]"
            )
        weights = (self.weight_size, self.weight_opacity, self.weight_label)
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError(f"权重必须非负且总和大于 0，当前为 {weights}")


DEFAULT_POLICY = SaliencePolicy()


@dataclass(frozen=True, slots=True)
class Salience:
    """单个节点的视觉编码结果（四个通道同向）。"""

    size: float
    opacity: float
    z_order: int
    label_shown: bool


@dataclass(frozen=True, slots=True)
class Conservation:
    """守恒性体检报告。"""

    spearman: float | None
    samples: int
    distinct_scores: int
    threshold: float = SPEARMAN_MIN
    #: ``ok`` / ``degenerate``（无顺序可守恒）/ ``violated``（映射被破坏）
    status: str = "ok"
    reason: str = ""
    #: 方向被反转的通道名（size / opacity / z_order / label）。
    broken_channels: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        """只有 ``ok`` 才算通过；``degenerate`` 是"测不出"，不是"通过"。"""
        return self.status == "ok"


# --------------------------------------------------------------------------- #
# 归一化与秩
# --------------------------------------------------------------------------- #
def normalize_scores(scores: Sequence[float]) -> list[float]:
    """把任意实数分数压到 ``[0, 1]``。

    用 min–max 而不是除以最大值：BM25 的分数是**相对**的（同一次检索内可比，
    跨检索不可比），减掉最小值能消掉"本批次整体偏高"的偏移。

    全部分数相同 → 统一返回 **0.5**（不用 0 也不用 1）：这样尺寸落在区间中点，
    既不会让一屏节点都变成小点，也不会都撑到最大。
    """
    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    if math.isclose(high, low):
        return [0.5] * len(scores)
    span = high - low
    return [(float(value) - low) / span for value in scores]


def _average_ranks(values: Sequence[float]) -> list[float]:
    """平均秩（1 起），并列值取平均 —— 这是 Spearman 处理同分的标准做法。

    直接 ``sorted().index()`` 会让同分节点的秩取决于排序稳定性，凭空造出
    一个并不存在的顺序。
    """
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
            end += 1
        # 位置 position..end（0 起）共享同一个平均秩（1 起）
        averaged = (position + end) / 2.0 + 1.0
        for slot in range(position, end + 1):
            ranks[order[slot]] = averaged
        position = end + 1
    return ranks


def _pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    count = len(left)
    if count < 3 or count != len(right):
        return None
    mean_left = sum(left) / count
    mean_right = sum(right) / count
    cov = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right, strict=True))
    var_left = sum((a - mean_left) ** 2 for a in left)
    var_right = sum((b - mean_right) ** 2 for b in right)
    if var_left <= 0 or var_right <= 0:
        return None
    return cov / math.sqrt(var_left * var_right)


def spearman_rank(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Spearman 秩相关。样本不足 3 个或任一侧无差异时返回 ``None``。

    ``None`` 的语义是"测不出来"，调用方必须显式区分它与"测出来是 0"。
    """
    if len(left) != len(right):
        raise ValueError(f"spearman 两侧长度不一致：{len(left)} vs {len(right)}")
    return _pearson(_average_ranks(left), _average_ranks(right))


# --------------------------------------------------------------------------- #
# 映射
# --------------------------------------------------------------------------- #
def assign_salience(
    scores: Sequence[float],
    *,
    label_top_n: int,
    policy: SaliencePolicy = DEFAULT_POLICY,
    tie_breaker: Sequence[float] | None = None,
) -> list[Salience]:
    """把相关性分数映射成四个视觉通道。

    ``label_top_n`` 是**标签名额**，按相关性取前 N 个。

    ``tie_breaker``（可选，与 ``scores`` 等长，越大越优先）只用于**分数相同**时
    决定谁先拿到标签名额。默认按输入顺序，但输入顺序通常没有语义 —— 网络图传入
    节点度数，这样"并列相关时先标注更连通的那个"是一个可解释、可复现的规则。
    """
    if label_top_n < 0:
        raise ValueError("label_top_n 不能为负")
    count = len(scores)
    if count == 0:
        return []
    if tie_breaker is not None and len(tie_breaker) != count:
        raise ValueError(f"tie_breaker 与 scores 长度不一致：{len(tie_breaker)} vs {count}")

    normalized = normalize_scores(scores)
    # 尺寸用 sqrt：面积才是人眼感知"量"的通道，而半径 ∝ sqrt(面积)。
    size = [
        policy.size_min + (policy.size_max - policy.size_min) * math.sqrt(value)
        for value in normalized
    ]
    opacity = [
        policy.opacity_min + (policy.opacity_max - policy.opacity_min) * value
        for value in normalized
    ]

    # z 序：低相关先画（垫在下面），高相关后画（压在上面）。
    # 用秩而不是分数是为了让同分节点共享同一层，不制造假的"压盖关系"。
    ranks = _average_ranks(scores)
    z_order = [0] * count
    for slot, index in enumerate(sorted(range(count), key=lambda i: (ranks[i], i))):
        z_order[index] = slot

    labelled: set[int] = set()
    if label_top_n > 0:
        # 相关性降序；同分用 tie_breaker（大的优先）；再同则按输入顺序（可复现）
        breakers = [0.0] * count if tie_breaker is None else [float(v) for v in tie_breaker]
        priority = sorted(range(count), key=lambda i: (-scores[i], -breakers[i], i))
        labelled = set(priority[:label_top_n])

    return [
        Salience(
            size=round(size[i], 3),
            opacity=round(opacity[i], 3),
            z_order=z_order[i],
            label_shown=i in labelled,
        )
        for i in range(count)
    ]


def visual_salience(
    saliences: Sequence[Salience], policy: SaliencePolicy = DEFAULT_POLICY
) -> list[float]:
    """把四个通道合成一个标量"视觉显著性"，用于和相关性做秩相关。

    各通道先做 min–max 归一，否则 ``size ∈ [6,22]`` 与 ``opacity ∈ [0.35,1]``
    的量纲差会把权重表变成摆设（size 的绝对数值天然大一个量级）。
    """
    if not saliences:
        return []
    sizes = [item.size for item in saliences]
    opacities = [item.opacity for item in saliences]
    labels = [1.0 if item.label_shown else 0.0 for item in saliences]

    def _scale(values: list[float]) -> list[float]:
        low = min(values)
        high = max(values)
        if math.isclose(high, low):
            return [0.0] * len(values)
        return [(value - low) / (high - low) for value in values]

    scaled_size = _scale(sizes)
    scaled_opacity = _scale(opacities)
    return [
        policy.weight_size * scaled_size[i]
        + policy.weight_opacity * scaled_opacity[i]
        + policy.weight_label * labels[i]
        for i in range(len(saliences))
    ]


def broken_channels(scores: Sequence[float], saliences: Sequence[Salience]) -> tuple[str, ...]:
    """逐对检查四个通道是否都与相关性同向，返回方向错误的通道名。

    为什么不只用 Spearman：加权求和会**掩盖单通道反转**。实测把 opacity 反向
    （权重 0.35）后，整体 Spearman 仍有 0.82 —— 刚好压线通过，但图里的透明度
    含义已经反了，读图的人会看到"越不重要越显眼"。加权指标天生会稀释单点故障，
    所以硬门禁必须逐通道、逐对检查。

    单调性可传递，因此只需检查**按分数排序后的相邻对**，O(n log n)。
    同分节点之间不要求顺序（没有顺序可要求）。
    """
    count = len(saliences)
    if count < 2 or len(scores) != count:
        return ()
    order = sorted(range(count), key=lambda index: scores[index])
    broken: set[str] = set()
    for low, high in pairwise(order):
        if scores[high] <= scores[low]:
            continue  # 同分：不制造不存在的顺序
        # low 的分数更小，它的每个通道都不应该比 high "更显眼"
        if saliences[low].size > saliences[high].size + 1e-9:
            broken.add("size")
        if saliences[low].opacity > saliences[high].opacity + 1e-9:
            broken.add("opacity")
        if saliences[low].z_order > saliences[high].z_order:
            broken.add("z_order")
        if saliences[low].label_shown and not saliences[high].label_shown:
            broken.add("label")
    return tuple(sorted(broken))


def conservation(
    scores: Sequence[float],
    saliences: Sequence[Salience],
    policy: SaliencePolicy = DEFAULT_POLICY,
) -> Conservation:
    """体检：``rank(scores)`` 与 ``rank(visual_salience)`` 是否同序。

    两层判定，缺一不可：

    1. **硬门禁**：逐通道、逐对单调性（:func:`broken_channels`）—— 方向错就是错；
    2. **软指标**：Spearman ≥ 0.80（文档 §5.1 的验收线）—— 用来挡住"方向都对
       但权重失衡导致顺序部分错乱"这类更隐蔽的退化。
    """
    if len(scores) != len(saliences):
        raise ValueError(f"scores 与 saliences 长度不一致：{len(scores)} vs {len(saliences)}")
    distinct = len(set(scores))
    if len(scores) < 3 or distinct < 2:
        # 两种"测不出"必须区分：分数全同时映射真的退化了（尺寸/透明度全一致），
        # 而节点太少时映射仍然正常单调，只是算不出相关系数。混为一谈会让上层
        # 写出"尺寸已退化为统一值"这种假警告。
        if distinct < 2:
            reason = (
                f"相关性全部相同（n={len(scores)}），没有顺序可守恒；尺寸与透明度会退化为统一值"
            )
        else:
            reason = (
                f"只有 {len(scores)} 个节点，样本不足以计算秩相关"
                "（映射仍按相关性单调生效，只是不给分数）"
            )
        return Conservation(
            spearman=None,
            samples=len(scores),
            distinct_scores=distinct,
            status="degenerate",
            reason=reason,
        )

    broken = broken_channels(scores, saliences)
    value = spearman_rank(list(scores), visual_salience(saliences, policy))
    if broken:
        names = "、".join(broken)
        return Conservation(
            spearman=None if value is None else round(value, 4),
            samples=len(scores),
            distinct_scores=distinct,
            status="violated",
            reason=f"通道 {names} 的方向与相关性相反（加权 Spearman 仍可能达标，故单独判定）",
            broken_channels=broken,
        )
    if value is None:  # pragma: no cover - distinct≥2 且有标签区分，理论上不会走到
        return Conservation(
            spearman=None,
            samples=len(scores),
            distinct_scores=distinct,
            status="degenerate",
            reason="视觉显著性无差异，无法计算秩相关",
        )
    status = "ok" if value >= SPEARMAN_MIN else "violated"
    return Conservation(
        spearman=round(value, 4),
        samples=len(scores),
        distinct_scores=distinct,
        status=status,
        reason="" if status == "ok" else f"Spearman {value:.3f} 低于验收线 {SPEARMAN_MIN}",
    )
