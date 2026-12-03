"""viz/mmr.py — MMR 子图选择（P1.2）。

## top-k 为什么不够

检索天然会**聚集**：一个 query 打到 ``apoptosis``，前 8 条可能全是
``Apoptosis - multiple species`` / ``- fly`` / ``- worm`` 这种同族条目。
按分数截断 top-k，画出来是一坨几乎同名的点 —— 人读不出差异，接进来的大模型
也只会把名字复述一遍。

图的容量（``K_vis`` 个节点）是稀缺资源，所以"选哪些"和"怎么画"同等重要。

## MMR

Maximal Marginal Relevance，检索界成熟算法（Carbonell & Goldstein, 1998），
把"相关性 × 新颖度"写成一个贪心目标：

    MMR(p) = argmax_{p ∈ R\\S} [ λ·r(p) − (1−λ)·max_{s∈S} sim(p, s) ]

* ``r(p)``：相关性，直接取检索分数（本仓的 ``rank()`` 已把本批最高归一为 1.0，
  天然落在 ``[0,1]``，与 Jaccard 同量纲）。**不在这里再做 min–max**，原因见下面第 4 条；
* ``sim(p, s)``：基因集合的 Jaccard（复用 :func:`viz.retrieval_graph.gene_jaccard`），
  零模型成本、可解释、可复现；进目标函数前先扣掉**重复下限** ``floor``，
  见下面第 5 条；
* ``λ``：默认 0.6（偏相关性）。``λ=1`` 退化为 top-k，``λ=0`` 退化为纯多样性，
  两个极端都有测试覆盖 —— 退化行为必须可预测，否则调参就是赌博。

## 三个只有跑真实数据才会暴露的问题

**1. BM25 会并列。** 一批文档常被归一化成同一个分数（实测 ``signaling`` 的
6 条命中里 5 条并列 0.9842）。此时 ``r`` 无法区分，MMR 实际由 ``sim`` 主导。
这不是故障 —— 分数分不出高下时用多样性区分**仍然**带来信息增益；但它必须被
说出来，否则使用者会以为自己在看"最相关的 12 条"。见 ``distinct_scores``。

**2. 第一个节点必须无条件入选。** τ 是"边际收益不足"的判据，前提是已有集合
做基准；对空集它没有任何意义。所以 τ 只在 ``chosen`` 非空后才检查，同时把
上界卡在 ``λ``（``τ > λ`` 直接 ``ValueError``）—— 否则 τ 稍大就会一条都选不出来，
图直接变空。

**3. 多样性会换掉连通性。** 边由 ``sim`` 定义，而 MMR 专门挑 ``sim`` 低的节点。
实测 ``query="pathway"``（K_vis=12）：top-k 12 条边 / 6 个孤点；λ=0.6 + 默认
``floor=0.2`` 时 5 条边 / 5 个孤点；``floor=0``（教科书版）时 2 条边 / 9 个孤点。
这是 P1.2 的真实代价，不靠调参掩盖：路由层把 ``diversity_before/after`` 与建边
结果一起暴露，让调用方自己判断"要结构还是要信息"。

**4. r 千万不能做 min–max。** 这条是实测打出来的，不是理论推导：给候选再加一层
min–max（把本批最低分压成 0）会让「本批最不相关」被读成「完全不相关」。而 MMR
的判据是 ``sim > λ/(1−λ)·r``，λ=0.6 时即 ``sim > 1.5r``；``r=0`` 时任何非零
重叠都会把候选判成"纯冗余"。

    实测事故（query="dna repair"，池里 4 条全是 DNA 修复家族，平均 Jaccard 0.238）：
    top-k 取 4 个、6 条边；加了 min–max 后**只剩 1 个节点、0 条边** —— 一条
    「4 条通路都相关」的正常结果被吃成了空图。

检索分数本身就是"本批最高 = 1.0"的相对量，量纲问题已经解决；再加 min–max 只是
在移动零点，而 τ 需要一个**有语义**的零点（0 = 真的没有相关性证据）。

**5. 必须把「结构关联」和「信息重复」分开度量。** 这是 P1.2 最贵的一课。

标准 MMR 用原始 ``sim`` 做惩罚，于是它惩罚的是"任何相似"。但我们的边就是用
``sim ≥ 0.08`` 定义的 —— **MMR 的目标与建边的条件直接对立**：把子集内的
``max_sim`` 压到 0.08 以下，边就一条都不剩。实测（91 条语料，K_vis=12）确实如此：

    query="pathway"    对照组 top-k → 12 边 / 6 孤点   floor=0 → 2 边 / 9 孤点
    query="metabolism" 对照组 top-k →  6 边 / 4 孤点   floor=0 → 1 边 / 10 孤点

12 个节点里 9~10 个孤立点，这张图作为"关系图"已经失败了。而扫 λ 会发现它不是
连续旋钮而是**双稳态**：λ 稍降一点，边数就从"还看得清"直接塌到"一屏孤点"，
而 0.6~0.8 之间几乎没有区别 —— 调 λ 只是把崩塌点挪个位置，治不了病。

病根在概念混淆：Jaccard 0.08 的通路（共享十几个基因）在**结构上相关**，但在
**信息上不重复**（它们是不同的通路）；真正重复的是 ``Apoptosis - fly`` 对
``Apoptosis - human`` 这种同族条目，Jaccard 通常在 0.3 以上。所以惩罚项改成

    penalty(p) = max(0, max_sim(p) − floor) / (1 − floor)

``floor=0`` 时严格退化为标准 MMR（有测试锁定）；``floor=0.2`` 意味着"只惩罚
真正近重复的那部分，结构性关联不扣分"。于是两个目标不再对立：**图的边由 0.08
决定，去重由 0.2 决定。**

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable, Sequence

from viz.retrieval_graph import RetrievalHit, gene_jaccard

__all__ = [
    "DEFAULT_FLOOR",
    "DEFAULT_LAMBDA",
    "DEFAULT_THRESHOLD",
    "MMRSelection",
    "MMRStep",
    "RejectedHit",
    "relevance_order",
    "select_diverse",
    "topk_summary",
]

#: 相关性权重。文档建议区间 [0.5, 0.7]，取中点：再低会让"最相关的那条"被
#: 多样性挤掉，再高则同族条目重新占满画面。
DEFAULT_LAMBDA = 0.6

#: 提前停阈值 τ。0 的语义是明确的：**拒绝边际收益非正的候选**。
#: λ=0.6 时 MMR ∈ [-0.4, 0.6]，只有"相关性偏低且高度冗余"的候选才会落到 0 以下。
#: 不取更正值的原因：τ 越大，用户要 12 个节点却拿到 4 个的概率越高，
#: 而我们没有证据说明"少"一定比"多但略冗余"更有用。
DEFAULT_THRESHOLD = 0.0

#: 重复下限：低于它的相似度不计入冗余惩罚。
#: 必须显著高于建边阈值（``retrieval_graph`` 的 0.08），否则"去重"会把"连边"
#: 一起消掉。取 0.2 是实测的折中点 —— 见模块文档第 5 条。
DEFAULT_FLOOR = 0.2

#: 浮点比较容差。τ 恰好等于某轮 MMR 时不应因 1e-16 的误差提前停。
_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class MMRStep:
    """一轮贪心选择的账目：为什么选了它。

    三项数值都归一化到同一量纲，可以直接相减理解 —— 这对排查"为什么这条
    高相关通路没进图"远比只看结论有用。
    """

    step: int
    pathway_id: str
    relevance: float
    #: **扣减 ``floor`` 之后**的冗余度 ∈ [0,1]（不是原始 Jaccard）。
    #: 原始值见 :attr:`MMRSelection.rejected` 之外的矩阵，或直接用
    #: ``diversity_before`` 判断整体相似水平。
    redundancy: float
    mmr: float


@dataclass(frozen=True, slots=True)
class RejectedHit:
    """落选者。``redundancy`` 是对**最终**选中集合的最大冗余度（已扣 ``floor``）。"""

    pathway_id: str
    relevance: float
    redundancy: float
    #: ``k_full``（容量满了）或 ``below_threshold``（边际收益不足）。
    reason: str


@dataclass(frozen=True, slots=True)
class MMRSelection:
    """子图选择结果 + 可解释账目。"""

    #: 选中节点，**按 MMR 选择顺序**（第一条必是相关性最高者）。
    hits: tuple[RetrievalHit, ...]
    steps: tuple[MMRStep, ...]
    rejected: tuple[RejectedHit, ...]
    #: ``k_reached`` / ``below_threshold`` / ``exhausted`` / ``empty``。
    stop_reason: str
    pool_size: int
    distinct_scores: int
    #: 全池 / 子集的平均两两 Jaccard。``None`` 表示不足 2 个节点，无对可比
    #: （不能写 0.0 —— 那会被读成"完全多样"，与"测不出"是两件事）。
    diversity_before: float | None
    diversity_after: float | None
    lambda_: float
    threshold: float
    #: 冗余惩罚的起点（原始 Jaccard 尺度）。0 表示标准 MMR。
    redundancy_floor: float
    #: MMR 是否真的改变了输出。判据只有一条：选中的集合**不同于**按分数降序的
    #: 前 k 个。池子不够大、相似度恒为 0、或分数阶梯太陡时，MMR 会与 top-k 完全
    #: 重合 —— 此时**不能**宣称"做了多样性选择"（实测 ``signaling``/``cell`` 的
    #: λ=0.6 与 λ=1.0 结果逐节点相同）。
    effective: bool
    #: 选中集合与 top-k 的交集大小。``overlap == len(hits)`` 即"MMR 没起作用"。
    topk_overlap: int

    def summary(self) -> dict[str, Any]:
        """转成可直接并入 ``VizSpec.stats`` 的字段。

        字段名是 MMR 域的私有知识（``effective`` 与 ``diversity_*`` 的语义
        很容易被外部拼错），所以由本模块自己产出，而不是让路由层硬编码。
        """
        return {
            "selection": "mmr",
            "pool_size": self.pool_size,
            "selected": len(self.hits),
            "mmr_lambda": self.lambda_,
            "mmr_threshold": self.threshold,
            "mmr_redundancy_floor": self.redundancy_floor,
            "mmr_stop_reason": self.stop_reason,
            "mmr_effective": self.effective,
            "mmr_topk_overlap": self.topk_overlap,
            "mmr_dropped": len(self.rejected),
            "diversity_before": (
                None if self.diversity_before is None else round(self.diversity_before, 4)
            ),
            "diversity_after": (
                None if self.diversity_after is None else round(self.diversity_after, 4)
            ),
            "distinct_scores": self.distinct_scores,
        }


def select_diverse(
    hits: Sequence[RetrievalHit],
    *,
    k: int,
    lambda_: float = DEFAULT_LAMBDA,
    threshold: float = DEFAULT_THRESHOLD,
    redundancy_floor: float = DEFAULT_FLOOR,
    similarity: Callable[[RetrievalHit, RetrievalHit], float] | None = None,
) -> MMRSelection:
    """从候选池里挑 ``k`` 个"既相关又互不重复"的命中。

    ``redundancy_floor`` 是"多相似才算重复"的分界线：低于它不扣分。设 0 得到
    教科书版 MMR；默认 0.2 是为了不与建边阈值（0.08）打架，见模块文档第 5 条。

    ``similarity`` 默认用基因 Jaccard；将来接 embedding 时换成余弦即可，
    本函数其余部分不变（这也是把相似度做成参数而不是写死的唯一理由）。
    """
    if k < 0:
        raise ValueError(f"k 不能为负，当前为 {k}")
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError(f"lambda 必须在 [0, 1] 区间，当前为 {lambda_}")
    if math.isnan(threshold):
        raise ValueError("threshold 不能是 NaN")
    if threshold < 0 or threshold > lambda_ + _EPS:
        # 上界卡在 λ：首轮 MMR 的上限是 λ（r ≤ 1，sim 恒 0），τ > λ 意味着
        # 连"最相关的那条"都要被拒 —— 那不是减少冗余，是产出空图。
        raise ValueError(
            f"threshold 必须在 [0, lambda] 区间（当前 threshold={threshold}, "
            f"lambda={lambda_}）；τ > λ 会把第一个节点也拒掉，产出空图"
        )
    if not 0.0 <= redundancy_floor < 1.0:
        # floor=1 会让分母为 0；floor>1 则任何相似度都扣不到分，等价于关闭去重
        # 却不承认 —— 两种情况都该在入口挡住，而不是静默给个奇怪的结果。
        raise ValueError(f"redundancy_floor 必须在 [0, 1) 区间，当前为 {redundancy_floor}")

    pool = list(hits)
    count = len(pool)
    if count == 0 or k == 0:
        return MMRSelection(
            hits=(),
            steps=(),
            rejected=(),
            stop_reason="empty" if k == 0 else "exhausted",
            pool_size=count,
            distinct_scores=0,
            diversity_before=None,
            diversity_after=None,
            lambda_=lambda_,
            threshold=threshold,
            redundancy_floor=redundancy_floor,
            effective=False,
            topk_overlap=0,
        )

    raw = _similarity_matrix(pool, similarity)
    # 惩罚矩阵：把 floor 以下的部分折成 0，其余线性拉伸到 [0,1]。
    # 两份矩阵各司其职 —— 目标函数用 penalty，diversity 报告用原始 Jaccard
    # （"平均两两相似度"如果用了折过的值就不再是它字面的意思）。
    penalty = [
        [
            (
                0.0
                if value <= redundancy_floor
                else (value - redundancy_floor) / (1.0 - redundancy_floor)
            )
            for value in row
        ]
        for row in raw
    ]
    # ⚠️ 直接用检索分数，**不做 min–max**（模块文档第 4 条有实测事故）。
    relevance = [_relevance(hit.score) for hit in pool]
    # 枢纽度（行和）只做**并列时**的 tie-break：分数并列时优先选"与更多
    # 候选相似"的节点，它能把后续布局的连通性兜住一点。纯 tie-break，
    # 不进入目标函数，所以不会污染 MMR 的语义。用原始相似度，不是折过的。
    #
    # ⚠️ λ=1 时必须关掉。那时用户要的是纯相关性排序，而 hub 是**结构**信息；
    # 不关就会出现"`lambda=1` 与 `mmr=false` 选出不同节点"的自相矛盾
    # （实测 19 条候选、12 个名额时差 1 个，因为并列组跨越了名额边界）。
    hub = [sum(row) for row in raw] if lambda_ < 1.0 else [0.0] * count

    best_sim = [0.0] * count  # 每个候选到已选集合的最大**惩罚后**冗余度
    available = set(range(count))
    chosen: list[int] = []
    steps: list[MMRStep] = []
    stopped_early = False

    while len(chosen) < k and available:
        best_index = -1
        best_value = 0.0
        # key 全部由**内容**决定：分数、冗余、枢纽度、通路 id。最后一位 index
        # 只在 id 也重复（同一批输入里出现两次同一通路）时兜底。
        # ⚠️ 这里曾写成 `-index` 做 tie-break，结果输入数组顺序能改变输出顺序 ——
        # 而数组顺序通常是 SQL 返回顺序，没有任何语义。
        best_key: tuple[float, float, float, str, int] | None = None
        for index in available:
            value = lambda_ * relevance[index] - (1.0 - lambda_) * best_sim[index]
            # 取负号后越小越优先：value 最大 → id 字典序最小。
            key = (-value, -relevance[index], -hub[index], pool[index].pathway_id, index)
            if best_key is None or key < best_key:
                best_key, best_index, best_value = key, index, value

        assert best_key is not None  # available 非空
        value = best_value
        # ⚠️ `chosen` 非空才检查 τ。τ ≤ λ 的校验已经保证首轮 MMR（≤ λ）不会
        # 被拒，这里再显式排除首轮是为了让"至少有一个节点"成为结构性保证 ——
        # 图不能为空，而 τ 的语义（边际收益不足）对空集本来就不成立。
        if chosen and value < threshold - _EPS:
            stopped_early = True
            break

        chosen.append(best_index)
        available.discard(best_index)
        steps.append(
            MMRStep(
                step=len(steps),
                pathway_id=pool[best_index].pathway_id,
                relevance=round(relevance[best_index], 4),
                # 首轮必然为 0（没有已选集合），这是定义而不是巧合
                redundancy=round(best_sim[best_index], 4),
                mmr=round(value, 4),
            )
        )
        # 增量更新：只对仍未选中的候选刷新"到已选集合的最大冗余度"。
        # O(n) 每轮，总计 O(n·k)；每次重算整张表是 O(n²·k)。
        for index in available:
            candidate = penalty[best_index][index]
            if candidate > best_sim[index]:
                best_sim[index] = candidate

    if stopped_early:
        stop_reason = "below_threshold"
    elif len(chosen) >= k:
        stop_reason = "k_reached"
    else:
        stop_reason = "exhausted"

    rejected: list[RejectedHit] = []
    for index in range(count):
        if index in chosen:
            continue
        peak = max((penalty[index][selected] for selected in chosen), default=0.0)
        rejected.append(
            RejectedHit(
                pathway_id=pool[index].pathway_id,
                relevance=round(relevance[index], 4),
                redundancy=round(peak, 4),
                reason="below_threshold" if stopped_early else "k_full",
            )
        )

    # 提前停时，剩余候选的 MMR 只会更低（redundancy 单调不减、relevance 不变），
    # 所以它们全部属于"被 τ 拒掉"，而不是"被容量挤掉" —— reason 无需逐轮判定。

    # 对照组：纯 top-k（分数降序，同分按 id，与检索接口的排序口径一致）。
    # `effective` 只认这一件事 —— 选中集合是否真的与对照组不同。池子不够大、
    # 相似度恒为 0、分数阶梯太陡，三种情况都会让 MMR 与 top-k 完全重合，
    # 而那时报 effective=True 就是冒领功劳。
    top_k_count = min(k, count)
    topk_ids = {pool[index].pathway_id for index in relevance_order(pool)[:top_k_count]}
    selected_ids = {pool[index].pathway_id for index in chosen}
    overlap = len(topk_ids & selected_ids)
    return MMRSelection(
        hits=tuple(pool[index] for index in chosen),
        steps=tuple(steps),
        rejected=tuple(rejected),
        stop_reason=stop_reason,
        pool_size=count,
        distinct_scores=len({hit.score for hit in pool}),
        diversity_before=_mean_pairwise(raw, list(range(count))),
        diversity_after=_mean_pairwise(raw, chosen),
        lambda_=lambda_,
        threshold=threshold,
        redundancy_floor=redundancy_floor,
        effective=overlap < len(topk_ids),
        topk_overlap=overlap,
    )


def topk_summary(
    pool: Sequence[RetrievalHit],
    *,
    k: int,
    lambda_: float = DEFAULT_LAMBDA,
    threshold: float = DEFAULT_THRESHOLD,
    redundancy_floor: float = DEFAULT_FLOOR,
) -> dict[str, Any]:
    """关闭 MMR 时的摘要，**字段与** :meth:`MMRSelection.summary` **完全一致**。

    为什么要专门做这件事：``stats`` 的字段集不稳定，调用方（前端 / LLM）就得
    先判断 ``selection == "mmr"`` 再决定读哪些键 —— 而漏判的代价是一个
    ``KeyError`` 级别的 500，实测在 ``mmr=false`` 上就出现过一次。

    差异只在语义上：``mmr_stop_reason="disabled"``、``mmr_effective=False``、
    ``mmr_topk_overlap`` 等于选中数（"和 top-k 完全一致"是字面事实）。
    ``diversity_before/after`` 会照常计算 —— 这正是不开 MMR 时最该对照的数字。
    """
    count = len(pool)
    topk = relevance_order(pool)[: min(k, count)]
    matrix = _similarity_matrix(pool, None) if count > 1 else [[0.0] * count]
    before = _mean_pairwise(matrix, list(range(count)))
    after = _mean_pairwise(matrix, topk)
    return {
        "selection": "top_k",
        "pool_size": count,
        "selected": len(topk),
        "mmr_lambda": lambda_,
        "mmr_threshold": threshold,
        "mmr_redundancy_floor": redundancy_floor,
        "mmr_stop_reason": "disabled",
        "mmr_effective": False,
        "mmr_topk_overlap": len(topk),
        "mmr_dropped": count - len(topk),
        "diversity_before": None if before is None else round(before, 4),
        "diversity_after": None if after is None else round(after, 4),
        "distinct_scores": len({hit.score for hit in pool}),
    }


# --------------------------------------------------------------------------- #
# 内部工具
# --------------------------------------------------------------------------- #
def relevance_order(pool: Sequence[RetrievalHit]) -> list[int]:
    """纯相关性的名次：分数降序，**同分按通路 id**。

    这是 MMR 的对照组（``effective`` 全靠它判定），也是 ``lambda=1`` 与
    ``mmr=false`` 必须给出同一结果的依据。

    ⚠️ 不要用「检索返回的列表切片」代替它。BM25 的 ``ORDER BY`` 在分数并列时
    返回顺序由 SQLite 的执行计划决定（不保证 id 序），于是同一份数据可能前后
    两次拿到不同节点。实测就因此让 ``lambda=1`` 与 ``mmr=false`` 差了 1 个通路。
    """
    return sorted(range(len(pool)), key=lambda index: (-pool[index].score, pool[index].pathway_id))


def _relevance(score: float) -> float:
    """把检索分数钳到 ``[0, 1]``，NaN 直接拒绝。

    只钳不缩放：本仓的 ``rank()`` 已把本批最高归一为 1.0，再套一层 min–max 会在
    小池子里造出**假零点**（模块文档第 4 条的实测事故）。钳位只防上游把分数写成
    1.2 或负数，属于契约兜底。
    """
    value = float(score)
    if math.isnan(value):
        raise ValueError("相关性分数不能是 NaN")
    return min(1.0, max(0.0, value))


def _similarity_matrix(
    pool: Sequence[RetrievalHit],
    similarity: Callable[[RetrievalHit, RetrievalHit], float] | None,
) -> list[list[float]]:
    """对称矩阵。只算上三角，n ≤ 50 时是 1225 次集合交集，可忽略。"""
    count = len(pool)
    matrix = [[0.0] * count for _ in range(count)]
    for first in range(count):
        for second in range(first + 1, count):
            if similarity is None:
                value = gene_jaccard(pool[first].genes, pool[second].genes)
            else:
                value = float(similarity(pool[first], pool[second]))
            matrix[first][second] = value
            matrix[second][first] = value
    return matrix


def _mean_pairwise(matrix: Sequence[Sequence[float]], indices: Sequence[int]) -> float | None:
    """平均两两相似度。不足 2 个节点返回 ``None``（无对可比 ≠ 完全不相似）。

    传入的必须是**原始** Jaccard 矩阵，不能是折过 floor 的 penalty —— 否则
    "平均两两相似度"这个字段就不再是它字面的意思了。
    """
    size = len(indices)
    if size < 2:
        return None
    total = sum(matrix[first][second] for first, second in combinations(indices, 2))
    return total / (size * (size - 1) / 2.0)
