"""retrieval/lexicon.py — 查询改写词典（中文 / 别名 / 拼写错误）。

设计立场：这些词典是**通用生物医学术语资源**，不是从 `eval/queries.jsonl` 的
`probe` 字段抄来的。评测集的 `probe` 是人工标注辅助，只用于造池；若把它当检索
输入，等于把测试答案塞进检索器，基线虚高且不可复现。这里的词条来自通路名本身
（`pathways.name`）与常见学术缩写，任何用户查询都能用。

三个通道各解决一类失效（对应基线体检的四层）：

| 通道 | 修的问题 | 基线 |
|---|---|---|
| 中文 → 英文 | `unicode61` 不切中文，`build_match_query` 提不出 ASCII token | zh 0.0122 |
| 别名 → 学名 | `TGFb` 不是 `TGF-beta` 的前缀；`NER` 无全称 | alias 0.63、noisy 0.22 |
| 拼写纠正 | `apoptpsis` 差一个字母就是零命中 | noisy 0.22 |

一致性约定：所有函数都是纯函数，输入任意字符串返回字符串/列表，不抛异常。
"""

from __future__ import annotations

import re
from typing import Iterable, Mapping

__all__ = [
    "ALIASES",
    "FUNCTIONAL_PHRASES",
    "ZH_TERMS",
    "correct_typos",
    "expand_functional",
    "expand_query",
    "is_gene_symbol",
    "to_english_terms",
]

#: 基因符号形态：BRCA1 / PTEN / EGFR / CDK1 / STAT3 / GPX4。
#: 要求「首字符大写 + 全字母数字 + 无空格 + 长度 3–12」，避免把整句查询
#: （`p53 signaling`）或普通英文单词（`Apoptosis`）送进基因通道。
_GENE_SYMBOL_RE = re.compile(r"[A-Z][A-Z0-9]{2,11}\Z")


def is_gene_symbol(query: str) -> bool:
    """是否为应当尝试基因符号通道的形态（只判形态，不保证库里存在）。"""
    return bool(_GENE_SYMBOL_RE.fullmatch((query or "").strip()))


#: 别名 → 英文全称。键一律小写；值用 FTS 能切出的 ASCII 词。
#: 只收「通路名里确实有对应词」的映射，避免把查询引向语料里不存在的概念。
ALIASES: dict[str, str] = {
    "nf-kb": "NF-kappa B",
    "nfkb": "NF-kappa B",
    "nf kappa b": "NF-kappa B",
    "tgfb": "TGF-beta",
    "tgf-b": "TGF-beta",
    "jak/stat": "JAK-STAT",
    "jak stat": "JAK-STAT",
    "jakstat": "JAK-STAT",
    "ner": "nucleotide excision repair",
    "ber": "base excision repair",
    "mmr": "mismatch repair",
    "hr repair": "homologous recombination",
    "hr": "homologous recombination",
    "nhej": "non-homologous end-joining",
    "isr": "integrated stress response",
    "ecm-integrin adhesion": "focal adhesion",
    "ecm-integrin": "focal adhesion",
    "ecm": "focal adhesion",
    "erbb": "ErbB",
    "egfr": "ErbB",
    "tnf": "NF-kappa B",
    "ros": "oxidative stress",
}

#: 中文术语 → 英文。覆盖 91 条通路名涉及的主要概念；多字词优先由
#: `_replace_longest()` 保证，避免「细胞凋亡」被「细胞」切成两段后误译。
ZH_TERMS: dict[str, str] = {
    "细胞凋亡": "apoptosis",
    "凋亡": "apoptosis",
    "程序性死亡": "apoptosis",
    "铁死亡": "ferroptosis",
    "坏死性凋亡": "necroptosis",
    "细胞焦亡": "pyroptosis",
    "细胞周期": "cell cycle",
    "细胞衰老": "cellular senescence",
    "衰老": "senescence",
    "自噬": "autophagy",
    "糖酵解": "glycolysis",
    "糖异生": "gluconeogenesis",
    "氧化磷酸化": "oxidative phosphorylation",
    "磷酸化": "phosphorylation",
    "脂肪酸氧化": "fatty acid degradation",
    "脂肪酸降解": "fatty acid degradation",
    "脂肪酸合成": "fatty acid biosynthesis",
    "脂肪酸": "fatty acid",
    "不饱和脂肪酸": "unsaturated fatty acids",
    "胆固醇": "cholesterol",
    "类固醇": "steroid",
    "核苷酸": "nucleotide",
    "氨基酸": "amino acid",
    "丙酮酸": "pyruvate",
    "谷氨酸": "glutamate",
    "紧密连接": "tight junction",
    "缝隙连接": "gap junction",
    "黏着连接": "adherens junction",
    "黏着斑": "focal adhesion",
    "细胞外基质": "focal adhesion",
    "囊泡": "vesicular",
    "膜融合": "fusion",
    "泛素化": "ubiquitin",
    "蛋白酶体": "proteasome",
    "DNA损伤修复": "DNA repair",
    "DNA修复": "DNA repair",
    "损伤修复": "repair",
    "同源重组": "homologous recombination",
    "非同源末端连接": "non-homologous end-joining",
    "碱基切除修复": "base excision repair",
    "核苷酸切除修复": "nucleotide excision repair",
    "错配修复": "mismatch repair",
    "复制": "replication",
    "修复": "repair",
    "损伤": "damage",
    "整合应激": "integrated stress response",
    "应激": "stress",
    "低氧": "VEGF",
    "缺氧": "VEGF",
    "信号通路": "signaling pathway",
    "信号转导": "signaling",
    "信号": "signaling",
    "受体酪氨酸激酶": "ErbB",
    "激酶": "kinase",
    "病毒": "virus",
    "病毒粒子": "Virion",
    "生命周期": "life cycle",
    "肌动蛋白": "actin",
    "细胞骨架": "cytoskeleton",
    "干细胞": "stem cells",
    "多能性": "pluripotency",
    "代谢": "metabolism",
    "生物合成": "biosynthesis",
    "降解": "degradation",
    "转运": "transport",
    "调控": "regulation",
}

#: 功能描述短语 → 通路术语。functional 层查询是整句自然语言，不含任何通路名，
#: 单独靠别名表无能为力。这里是**通用生物医学常识**（如「程序性坏死=necroptosis」、
#: 「低氧应答=VEGF 通路」），不是从评测集 probe 抄来的 —— functional 层的 probe
#: 全是 null（`queries.jsonl`），词典完全独立于标注。
#: 值用 FTS 能切出的通路名原文片段，词边界匹配（与 ALIASES 同机制），只作补充通道。
FUNCTIONAL_PHRASES: dict[str, str] = {
    "programmed necrosis": "Necroptosis",
    "inflammatory necrosis": "Necroptosis",
    "double strand breaks": "Homologous recombination Non-homologous end-joining",
    "double strand break": "Homologous recombination Non-homologous end-joining",
    "dna double strand": "Homologous recombination",
    "low oxygen": "VEGF signaling pathway",
    "oxygen deprivation": "VEGF signaling pathway",
    "hypoxic condition": "VEGF signaling pathway",
    "vesicle fusion": "SNARE interactions in vesicular transport",
    "membrane fusion": "SNARE interactions in vesicular transport",
    "ubiquitin tagging": "Ubiquitin mediated proteolysis",
    "protein ubiquitination": "Ubiquitin mediated proteolysis",
    "decide to die": "Apoptosis p53 signaling",
    "programmed cell death": "Apoptosis",
    "cell death after dna damage": "Apoptosis p53 signaling",
    "receptor tyrosine kinase": "ErbB Ras",
    "rtk signaling": "ErbB",
    "checkpoint arrest": "Cell cycle",
}


def expand_functional(query: str) -> str | None:
    """功能描述短语改写；无命中返回 None（不制造空变体）。

    基于**原文**替换一次（不叠加到别名变体上，避免二次改写产生
    `Necroptosis ...` 被别名表再改的链式噪声）。词边界由调用方保证：
    这里显式传 `word_boundary=True`，与别名通道同机制。
    """
    if not query or not re.search(r"[A-Za-z]", query):
        return None
    rewritten = _replace_longest(query, FUNCTIONAL_PHRASES, word_boundary=True)
    return rewritten if rewritten != query else None


_WORD_RE = re.compile(r"[0-9A-Za-z_]+|[\u4e00-\u9fff]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_BOUNDARY_RE = re.compile(r"(?<![0-9A-Za-z])([0-9A-Za-z_-]+)(?![0-9A-Za-z])")

#: 拼写纠正的词表：直接取通路名切出的词，外加少量高频学术词。
#: 不设成全局常量的理由：语料可能换（Reactome / WikiPathways），
#: 调用方可以传入自己的 vocabulary 覆盖。
_COMMON_WORDS: frozenset[str] = frozenset(
    {
        "pathway",
        "signaling",
        "signal",
        "metabolism",
        "replication",
        "repair",
        "recombination",
        "homologous",
        "nucleotide",
        "excision",
        "mismatch",
        "base",
        "glycolysis",
        "gluconeogenesis",
        "oxidative",
        "phosphorylation",
        "fatty",
        "acid",
        "biosynthesis",
        "degradation",
        "elongation",
        "cycle",
        "cell",
        "cellular",
        "apoptosis",
        "ferroptosis",
        "necroptosis",
        "senescence",
        "autophagy",
        "junction",
        "tight",
        "gap",
        "adherens",
        "focal",
        "adhesion",
        "proteasome",
        "ubiquitin",
        "proteolysis",
        "vesicular",
        "transport",
        "integrated",
        "stress",
        "response",
        "wnt",
        "notch",
        "hedgehog",
        "tgf",
        "beta",
        "kappa",
        "jak",
        "stat",
        "mapk",
        "ras",
        "rap1",
        "erbb",
        "vegf",
        "hippo",
        "virus",
        "virion",
        "life",
        "hiv",
        "actin",
        "cytoskeleton",
        "motor",
        "muscle",
        "stem",
        "cells",
        "pluripotency",
        "non",
        "end",
        "joining",
        "fanconi",
        "anemia",
    }
)

_MAX_TYPOS_PER_QUERY = 4
#: 编辑距离 1 才纠正。距离 2 会把 `hr`→`er` 之类无关词改掉，误伤远大于收益。
_MAX_EDIT_DISTANCE = 1
_MIN_WORD_LEN_FOR_TYPO = 4


def _replace_longest(text: str, mapping: Mapping[str, str], *, word_boundary: bool = False) -> str:
    """按 key 长度降序做**大小写无关**替换。

    长键优先保证「细胞凋亡」先于「凋亡」、「HR repair」先于「HR」命中。
    大小写无关是必须的：词典键统一小写，而用户写的是 `NF-kB` / `TGFb`。

    `word_boundary=True` 时给 key 包 `\\b`，用于**英文别名**：否则
    `HR` 会命中 `thro*ugh*`、`ROS` 会命中 `c*ros*s`，把普通单词改成
    `thomologous recombinationough` / `coxidative stresss`。中文术语必须
    保持 False —— 中文没有 `\\b` 边界，且「细胞凋亡」要能在「细胞凋亡通路」里命中。
    """
    out = text
    for key in sorted(mapping, key=len, reverse=True):
        if not key:
            continue
        # \b 在 key 首尾是补字字符时无效（`nf-kb` 以 b 结尾、`jak/stat` 以 t
        # 结尾，都可用）；别名表里的 key 均为字母/数字/连字符/斜杠，安全。
        pattern_src = rf"\b{re.escape(key)}\b" if word_boundary else re.escape(key)
        pattern = re.compile(pattern_src, re.IGNORECASE)
        replacement = mapping[key]
        # ruff B023 会拦「lambda 捕获循环变量」。用 re.sub 的字符串模板形式
        # 最干净：把反斜杠转义掉，避免替换值里的 `\1` 被当成分组引用。
        out = pattern.sub(replacement.replace("\\", "\\\\"), out)
    return out


def to_english_terms(query: str) -> str:
    """把中文查询改写为英文检索词；纯英文输入原样返回。

    不知道的词保留中文（不会凭空造词），由下游 `build_match_query` 按 ASCII
    token 提取；若整句仍无 token，会走 LIKE 兜底而不是直接返回空。
    """
    if not query or not _CJK_RE.search(query):
        return query
    return _replace_longest(query, ZH_TERMS).strip()


def expand_query(query: str) -> list[str]:
    """生成查询变体，供多路召回后 RRF 融合。

    返回顺序即优先级：原文、中文改写、别名改写、中文+别名。去重且去掉空串。
    **原文永远保留** —— 改写只能补充召回，不能顶掉本来正确的检索。
    """
    q = (query or "").strip()
    if not q:
        return []
    variants = [q]
    zh = to_english_terms(q)
    if zh != q:
        variants.append(zh)
    for base in list(variants):
        alias = _replace_longest(base, ALIASES, word_boundary=True)
        if alias and alias != base and alias not in variants:
            variants.append(alias)
    return variants


def _edit_distance_within_one(a: str, b: str) -> int | None:
    """判断两个词的编辑距离是否 ≤1；是则返回距离，否则 None。

    只实现 ≤1 的快速判定（不做通用 DP）：长度差 >1 直接否定；相等时数错位；
    差 1 时用双指针找一次插入/删除机会。零依赖且比完整 Levenshtein 快。
    """
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 1:
        return None
    if len(a) == len(b):
        diff = sum(1 for x, y in zip(a, b, strict=True) if x != y)
        return 1 if diff == 1 else None
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    i = j = 0
    skipped = False
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        elif skipped:
            return None
        else:
            skipped = True
            j += 1
    return 1


def correct_typos(query: str, vocabulary: Iterable[str] | None = None) -> str:
    """纠正长度 ≥4 的英文单词拼写（仅编辑距离 1）。

    只在候选**唯一**时改：若两个词表词都在距离 1（如 `hr`→`or`/`er`），
    不做猜测，保持原文。短词不纠 —— `hr`、`nf` 这类缩写改动风险极高。
    """
    if not query or not _WORD_RE.search(query):
        return query
    vocab = {w.lower() for w in (vocabulary if vocabulary is not None else _COMMON_WORDS)}
    tokens = _BOUNDARY_RE.findall(query)
    replacements: dict[str, str] = {}
    for token in tokens:
        low = token.lower()
        if len(low) < _MIN_WORD_LEN_FOR_TYPO or low in vocab:
            continue
        if len(replacements) >= _MAX_TYPOS_PER_QUERY:
            break
        candidates = [
            word
            for word in vocab
            if len(word) >= _MIN_WORD_LEN_FOR_TYPO and _edit_distance_within_one(low, word) == 1
        ]
        if len(candidates) == 1:
            replacements[token] = candidates[0]
    if not replacements:
        return query
    return _BOUNDARY_RE.sub(lambda m: replacements.get(m.group(0), m.group(0)), query)
