"""viz/retrieval_graph.py — 检索结果图（P1.1 的多样本输入源）。

## 为什么需要这一层

"相关性守恒"要有意义，前提是**同一张图里存在多个不同的相关性分数**。
单条通路的拓扑图里所有节点属于同一条通路 —— 分数全相同，没有顺序可守恒
（``conservation()`` 会如实报 ``degenerate``）。所以 P1.1 必须有一个真正的
"多分数"图型，否则映射逻辑只是没被调用过的死代码。

这里给出的就是那种图：

* **节点** = 检索命中的通路，``score`` 直接取 BM25 的相关性分数；
* **边** = 通路间的**基因重叠度**（Jaccard）。用结构量近似语义邻近，
  零模型成本、可解释、可复现（见联合优化报告 §4）；
* **布局** = 无坐标 → 力导向。相邻通路意味着"共享基因多"，与边的语义一致。

于是图本身就承载了检索语义：越相关的通路越大越不透明，越相似的拢在一起。

## 边为什么要有上限

K 个节点两两比较是 K(K-1)/2 条潜在边。即便只有 20 条结果，阈值稍松就会
变成 190 条边的毛球 —— 而"毛球"恰恰是可视化里最难读的东西。这里按
``3·K`` 截断，只保留最强的那些边：**少而准的边比全而糊的边有信息量**。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

__all__ = [
    "DEFAULT_MIN_SIMILARITY",
    "RetrievalHit",
    "build_retrieval_graph",
    "gene_jaccard",
]

#: 每条通路平均保留的最大边数（超过则按相似度截断）。
_MAX_EDGES_PER_NODE = 3
#: 标签最大长度（与 `PathwayNode.name` 的 String(255) 对齐，同时避免撑爆画布）。
_LABEL_LIMIT = 48


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    """检索结果 → 图节点所需的全部信息。"""

    pathway_id: str
    name: str
    score: float
    genes: frozenset[str] = frozenset()


def gene_jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    """两个基因集合的 Jaccard 相似度。任一为空时返回 0。

    用 Jaccard 而不是"重叠个数"：通路规模差一个数量级（hsa04110 有 124 个基因，
    hsa04215 只有 30 个），按个数算会把大通路变成无差别枢纽。
    """
    left_set = left if isinstance(left, (set, frozenset)) else set(left)
    right_set = right if isinstance(right, (set, frozenset)) else set(right)
    if not left_set or not right_set:
        return 0.0
    intersection = len(left_set & right_set)
    if intersection == 0:
        return 0.0
    return intersection / len(left_set | right_set)


#: 连边阈值默认值。单独成常量是因为它有两个用途：构图，以及**归因** ——
#: 0 边时判断"该怪 MMR 还是该怪用户把阈值调高了"要用到它（见 `app/routes/viz.py`）。
DEFAULT_MIN_SIMILARITY = 0.08


def build_retrieval_graph(
    hits: Sequence[RetrievalHit],
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把检索结果转成 ``(nodes, edges)``，可直接交给 ``build_network_spec``。

    默认阈值 0.08 是实测出来的，不是拍的：同一批 20 条命中上

    * ``0.15``：cell 只剩 2 条边、14 个连通分量 —— 一屏孤点，等于没画；
    * ``0.05``：开始出现"只共享一两个基因"的跨家族噪声边（代谢 vs 信号）；
    * ``0.08``：cell 19 边/3 分量、signaling 22 边/6 分量，连通且稀疏。
    """
    if not 0.0 <= min_similarity <= 1.0:
        raise ValueError(f"min_similarity 必须在 [0, 1] 区间，当前为 {min_similarity}")
    if not hits:
        return [], []

    nodes: list[dict[str, Any]] = [
        {
            "id": hit.pathway_id,
            "label": _short(hit.name or hit.pathway_id),
            "kind": "pathway",
            "score": float(hit.score),
            "gene_count": len(hit.genes),
        }
        for hit in hits
    ]

    scored: list[tuple[float, str, str]] = []
    for first in range(len(hits)):
        for second in range(first + 1, len(hits)):
            similarity = gene_jaccard(hits[first].genes, hits[second].genes)
            if similarity >= min_similarity and similarity > 0:
                scored.append((similarity, hits[first].pathway_id, hits[second].pathway_id))

    # 最强边优先；同分按 id 排序，保证同一批输入永远得到同一张图（可复现）。
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    limit = _MAX_EDGES_PER_NODE * len(hits)
    edges: list[dict[str, Any]] = [
        {
            "source": source,
            "target": target,
            "relation": "gene_overlap",
            "subtype": f"Jaccard {similarity:.2f}",
        }
        for similarity, source, target in scored[:limit]
    ]
    return nodes, edges


def _short(text: str) -> str:
    cleaned = " ".join(str(text).split())
    return cleaned if len(cleaned) <= _LABEL_LIMIT else cleaned[: _LABEL_LIMIT - 1] + "…"
