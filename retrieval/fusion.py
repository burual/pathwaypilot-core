"""retrieval/fusion.py — Reciprocal Rank Fusion（RRF）与查询变体展开。

为什么用 RRF 而不是加权求和：各通道的分数量纲不同（BM25 归一化分、基因命中
计数、改写通道分），线性加权要先调权重，且换了语料权重就失效。RRF 只用**名次**
`1/(k+rank)`，免调参；k=60 是原论文与工程实践共同推荐的默认值。

关键约定：
- `k` 只对**有结果**的通道生效；空通道不贡献分，也不惩罚文档。
- 名次从 1 开始；同一通道内多个变体命中同一文档时取最好名次（不重复累加），
  否则「同一批词改写出 4 个变体」会让该通道实际权重变成 4 倍。
- 输出分数归一到本批最高 = 1.0，保持 `search()` 既有契约（测试断言 top=1.0）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from retrieval.lexicon import correct_typos, expand_functional, expand_query

__all__ = ["DEFAULT_RRF_K", "expand_with_variants", "rrf_fuse"]

#: RRF 常数。60 让 top-1 与 top-10 的差距约 6 倍，既有区分度又不至于让单通道
#: 独裁；调小会让头部通道权重爆炸。
DEFAULT_RRF_K = 60


def expand_with_variants(query: str, *, vocabulary: Sequence[str] | None = None) -> list[str]:
    """中文 / 别名 / 功能短语 / 拼写四个通道的查询变体，去重且保序。

    功能短语通道针对 functional 层的整句自然语言（如 `programmed necrosis`
    → `Necroptosis`），与别名通道同用 `\b` 词边界替换，只作补充召回。
    拼写通道单独加在最后：它必须基于原文纠正，若对已改写过的英文串再纠一次，
    `TGF-beta` 里的 `beta` 可能被误判（词表里有 `tgf`、`beta`，安全，但没必要）。
    """
    variants = list(expand_query(query))
    functional = expand_functional(query)
    if functional and functional not in variants:
        variants.append(functional)
    typo = correct_typos(query, vocabulary)
    if typo and typo not in variants:
        variants.append(typo)
    return variants


def rrf_fuse(
    rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    k: int = DEFAULT_RRF_K,
    limit: int | None = None,
) -> list[tuple[str, float]]:
    """融合多路 `(docid, score)` 名次表，返回按 RRF 分降序的 `(docid, 归一分数)`。

    `rankings` 里每个序列**已经按相关性排好序**；函数只取位置，不用元素里的
    score（各通道量纲不同，用它就退化成加权求和）。同通道内重复 docid 只按
    首次出现计一次分，避免改写出多个变体时的权重膨胀。

    `limit=None` 返回全部；传值时截断。分数最高者归一为 1.0，其余按比例缩放，
    保持 `PathwaySearchHit.score` 的既有语义（本批相对分，不是绝对相关性）。
    """
    if k <= 0:
        raise ValueError("k must be positive")
    fused: dict[str, float] = {}
    seen_per_channel: list[set[str]] = []
    for ranked in rankings:
        seen: set[str] = set()
        for rank, item in enumerate(ranked, start=1):
            docid = str(item[0])
            if docid in seen:
                continue
            seen.add(docid)
            fused[docid] = fused.get(docid, 0.0) + 1.0 / (k + rank)
        seen_per_channel.append(seen)

    # ⚠️ 排序键只放分数，不能带 docid：RRF 分数由 1/(k+rank) 累加，跨通道
    # 平局极常见（实测 118/355 个相邻名次同分）。带上 docid 会让「改写通道
    # 命中的 a」挤掉「原文通道命中的 z」，与「原文优先」的约定冲突。Python
    # sorted 是稳定排序，fused 的插入顺序即通道出现顺序，天然满足原文优先。
    ordered = sorted(fused.items(), key=lambda pair: -pair[1])
    if limit is not None:
        ordered = ordered[: max(0, limit)]
    if not ordered:
        return []
    best = ordered[0][1]
    return [(docid, round(score / best, 4)) for docid, score in ordered]


def fuse_mappings(
    rankings: Sequence[Mapping[str, float]],
    *,
    k: int = DEFAULT_RRF_K,
    limit: int | None = None,
) -> list[tuple[str, float]]:
    """`dict` 形状的便捷入口：`{docid: score}` 按 value 降序视作一个名次表。

    给不保留显式 rank 的通道（例如基因命中计数）用，避免调用方自己排序。
    """
    sequences = [
        sorted(
            ((str(docid), float(score)) for docid, score in mapping.items()),
            key=lambda pair: (-pair[1], pair[0]),
        )
        for mapping in rankings
    ]
    return rrf_fuse(sequences, k=k, limit=limit)
