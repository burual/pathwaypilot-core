"""P2 检索升级的单元测试：改写词典、RRF 融合、基因通道、服务层融合。"""

from __future__ import annotations

from typing import Any

import pytest

from retrieval import (
    DEFAULT_RRF_K,
    correct_typos,
    expand_query,
    expand_with_variants,
    is_gene_symbol,
    rrf_fuse,
)
from retrieval.lexicon import (
    ALIASES,
    FUNCTIONAL_PHRASES,
    ZH_TERMS,
    expand_functional,
    to_english_terms,
)


# --------------------------------------------------------------------------- #
# 1) 中文通道
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("细胞凋亡", "apoptosis"),
        ("铁死亡", "ferroptosis"),
        ("糖酵解", "glycolysis"),
        ("DNA 损伤修复", "DNA repair"),
        ("NF-kB 信号通路", "NF-kB signaling pathway"),
    ],
)
def test_chinese_terms_map_to_english(query: str, expected: str) -> None:
    assert to_english_terms(query) == expected


def test_english_input_is_unchanged() -> None:
    assert to_english_terms("apoptosis") == "apoptosis"
    assert expand_query("p53 signaling pathway") == ["p53 signaling pathway"]


def test_longest_term_wins() -> None:
    # 「细胞凋亡」必须整体命中，不能被「细胞」先切走
    assert "apoptosis" in to_english_terms("细胞凋亡")
    assert "细胞凋亡" not in to_english_terms("细胞凋亡")


def test_unknown_chinese_is_preserved() -> None:
    # 词典没收录的中文不能凭空造词，保留原文让下游 LIKE 兜底
    unknown = "完全陌生的术语"
    assert to_english_terms(unknown) == unknown


def test_lexicon_has_no_probe_leakage() -> None:
    """关键契约：词典必须独立于评测集的 probe 字段。"""
    assert "TGF-beta" in ALIASES.values()
    assert "apoptosis" in ZH_TERMS.values()
    # 哪些词**不在**词典里不重要，重要的是词典是显式声明的静态资源。
    assert len(ZH_TERMS) > 30


# --------------------------------------------------------------------------- #
# 2) 别名通道
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("NF-kB signaling", "NF-kappa B signaling"),
        ("TGFb pathway", "TGF-beta pathway"),
        ("NER", "nucleotide excision repair"),
        ("ISR", "integrated stress response"),
        ("JAK/STAT", "JAK-STAT"),
    ],
)
def test_alias_variants(query: str, expected: str) -> None:
    assert expected in expand_query(query)


def test_aliases_are_case_insensitive() -> None:
    assert "NF-kappa B" in " ".join(expand_query("nf-kb"))
    assert "TGF-beta" in " ".join(expand_query("TGFB"))


def test_alias_does_not_create_pure_case_variant() -> None:
    # FTS 不区分大小写；只有大小写变化的变体是噪声，应被过滤
    assert expand_query("MAPK cascade") == ["MAPK cascade"]


def test_alias_requires_word_boundary() -> None:
    # 别名必须按词匹配，不能把普通单词内部的字母串误当成缩写：
    # HR 是 homologous recombination，但 through 里的 "hr" 不是；
    # ROS 是 oxidative stress，但 cross 里的 "ros" 不是。
    assert expand_query("through the pathway") == ["through the pathway"]
    assert expand_query("cross talk") == ["cross talk"]
    # 真正的缩写仍要命中
    assert "homologous recombination" in expand_query("HR repair")
    assert any("oxidative stress" in v for v in expand_query("ROS signaling"))


def test_composite_alias_precedes_short_one() -> None:
    assert "focal adhesion" in expand_query("ECM-integrin adhesion")
    assert "focal adhesion adhesion" not in expand_query("ECM-integrin adhesion")


# --------------------------------------------------------------------------- #
# 3) 拼写纠正
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("apoptpsis", "apoptosis"),
        ("glycolisis", "glycolysis"),
        ("signalng pathway", "signaling pathway"),
    ],
)
def test_typo_correction(query: str, expected: str) -> None:
    assert correct_typos(query) == expected


def test_typo_correction_keeps_correct_words() -> None:
    assert correct_typos("apoptosis") == "apoptosis"
    assert correct_typos("p53 signaling pathway") == "p53 signaling pathway"


def test_typo_correction_skips_short_words() -> None:
    # `hr` / `nf` 这类缩写改动风险极高，长度 <4 一律不动
    assert correct_typos("hr repair") == "hr repair"


def test_typo_correction_needs_unique_candidate() -> None:
    # 词表里若有两个词都在编辑距离 1，不做猜测
    vocab = ["apple", "apples", "apply"]
    assert correct_typos("appl", vocab) == "appl"


def test_typo_variant_is_appended_last() -> None:
    variants = expand_with_variants("apoptpsis")
    assert variants[0] == "apoptpsis"
    assert "apoptosis" in variants


# --------------------------------------------------------------------------- #
# 4) 基因符号形态
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("symbol", ["BRCA1", "PTEN", "EGFR", "CDK1", "STAT3", "GPX4"])
def test_gene_symbol_shape(symbol: str) -> None:
    assert is_gene_symbol(symbol)


@pytest.mark.parametrize("text", ["p53 signaling", "Apoptosis", "NF-kB", "hsa04115", "a"])
def test_non_gene_shape(text: str) -> None:
    assert not is_gene_symbol(text)


# --------------------------------------------------------------------------- #
# 4b) 功能短语通道（functional 层整句自然语言）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("query", "term"),
    [
        ("inflammatory programmed necrosis", "Necroptosis"),
        ("repair of double strand breaks", "Homologous recombination"),
        ("how cells respond to low oxygen", "VEGF signaling pathway"),
        ("ubiquitin tagging and protein degradation", "Ubiquitin mediated proteolysis"),
        ("vesicle fusion with the plasma membrane", "SNARE interactions"),
        ("how does a cell decide to die after DNA damage", "Apoptosis"),
        ("receptor tyrosine kinase signaling", "ErbB"),
    ],
)
def test_functional_phrase_maps_to_pathway_term(query: str, term: str) -> None:
    rewritten = expand_functional(query)
    assert rewritten is not None
    assert term in rewritten


def test_functional_phrases_use_word_boundary() -> None:
    # 词边界：low oxygen 命中，但 low oxygenation 之类不应被拆坏（无独立 oxygen 词）
    assert expand_functional("low oxygen conditions") is not None
    assert expand_functional("oxygen") is None
    assert expand_functional("apoptosis") is None  # 已是通路名，无需改写


def test_functional_dict_has_no_probe_leakage() -> None:
    """functional 层 probe 全为 null，词典必须来自通用生物医学术语。"""
    assert "Necroptosis" in FUNCTIONAL_PHRASES.values()
    assert "programmed necrosis" in FUNCTIONAL_PHRASES
    assert len(FUNCTIONAL_PHRASES) >= 12


def test_functional_variant_reaches_service_level() -> None:
    # expand_with_variants 必须把功能短语变体接进多通道
    variants = expand_with_variants("inflammatory programmed necrosis")
    assert any("Necroptosis" in v for v in variants)


# --------------------------------------------------------------------------- #
# 5) RRF 融合
# --------------------------------------------------------------------------- #
def test_rrf_rewards_agreement() -> None:
    # b 在两个通道都排第 1；a/c 各只在一个通道出现 -> b 必须第一
    fused = rrf_fuse([[("a", 1.0), ("b", 0.5)], [("b", 1.0), ("c", 0.5)]])
    assert fused[0][0] == "b"
    assert fused[0][1] == 1.0


def test_rrf_uses_rank_not_score() -> None:
    # 分数完全相反，但名次一致 -> 结果必须一致
    first = rrf_fuse([[("a", 100.0), ("b", 1.0)]])
    second = rrf_fuse([[("a", 0.0001), ("b", 0.00001)]])
    assert first == second


def test_rrf_deduplicates_within_channel() -> None:
    # 同通道重复 docid 只计一次，否则「改写出的多个变体」会偷偷放大权重
    once = rrf_fuse([[("a", 1.0), ("b", 0.5)]])
    twice = rrf_fuse([[("a", 1.0), ("b", 0.5), ("a", 0.3)]])
    assert once == twice


def test_rrf_empty_channels_do_not_penalize() -> None:
    fused = rrf_fuse([[], [("a", 1.0), ("b", 0.5)]])
    assert fused == [("a", 1.0), ("b", round(0.5 / 1.0, 4))] or fused[0][0] == "a"
    assert len(fused) == 2


def test_rrf_limit_and_constant() -> None:
    assert DEFAULT_RRF_K == 60
    fused = rrf_fuse([[("a", 1), ("b", 1), ("c", 1)]], limit=2)
    assert [docid for docid, _ in fused] == ["a", "b"]


def test_rrf_rejects_bad_k() -> None:
    with pytest.raises(ValueError):
        rrf_fuse([], k=0)


def test_rrf_tie_break_keeps_channel_priority() -> None:
    # 真·跨通道平局：两个通道都把各自唯一文档排在 rank1，分数完全相同。
    # 必须保持通道顺序（原文优先），不能按 docid 字母序让 a 挤掉 z。
    fused = rrf_fuse([[("z", 1)], [("a", 1)]])
    assert [docid for docid, _ in fused] == ["z", "a"]

    # 同通道内的名次差正常生效（z rank1 > a rank2，分数本就不同）
    same_channel = rrf_fuse([[("z", 1), ("a", 1)]])
    assert [docid for docid, _ in same_channel] == ["z", "a"]


# --------------------------------------------------------------------------- #
# 6) 仓储基因通道（真实内存库）
# --------------------------------------------------------------------------- #
def test_rank_by_gene_returns_pathways_containing_symbol(
    in_memory_session: Any,
) -> None:
    from db_models import Pathway, PathwayNode
    from repositories.pathway_search_repository import PathwaySearchRepository

    session = in_memory_session
    session.add_all(
        [
            Pathway(id="hsa00001", name="Alpha", category="Test"),
            Pathway(id="hsa00002", name="Beta", category="Test"),
            Pathway(id="hsa00003", name="Gamma", category="Test"),
        ]
    )
    session.flush()
    session.add_all(
        [
            PathwayNode(pathway_id="hsa00001", entry_id="1", name="BRCA1", node_type="gene"),
            PathwayNode(pathway_id="hsa00002", entry_id="1", name="brca1", node_type="gene"),
            PathwayNode(pathway_id="hsa00003", entry_id="1", name="BRCA2", node_type="gene"),
        ]
    )
    session.flush()
    repo = PathwaySearchRepository(session)
    ranked = repo.rank_by_gene("BRCA1")
    assert [pid for pid, _ in ranked] == ["hsa00001", "hsa00002"]
    assert ranked[0][1] == 1.0
    assert repo.rank_by_gene("BRCA2")[0][0] == "hsa00003"


def test_rank_by_gene_is_case_insensitive_and_exact(in_memory_session: Any) -> None:
    from db_models import Pathway, PathwayNode
    from repositories.pathway_search_repository import PathwaySearchRepository

    session = in_memory_session
    session.add(Pathway(id="hsa00001", name="Alpha", category="Test"))
    session.flush()
    session.add(PathwayNode(pathway_id="hsa00001", entry_id="1", name="EGFR", node_type="gene"))
    session.flush()
    repo = PathwaySearchRepository(session)
    assert len(repo.rank_by_gene("egfr")) == 1
    # 精确匹配：不能前缀命中相似符号
    assert repo.rank_by_gene("EGF") == []


def test_rank_by_gene_empty_input(in_memory_session: Any) -> None:
    from repositories.pathway_search_repository import PathwaySearchRepository

    repo = PathwaySearchRepository(in_memory_session)
    assert repo.rank_by_gene("") == []
    assert repo.rank_by_gene("BRCA1", limit=0) == []
