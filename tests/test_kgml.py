"""tests/test_kgml.py — KGML 解析器测试（纯离线，不发网络请求）。

关键约束：解析与抓取**分离**，所以本文件全部用内联 XML 字符串，
任何一条用例失败都不该是「网络问题」。
"""

from __future__ import annotations

import pytest

from sources.kegg import KgmlError, parse_kgml, to_schemas

# 与真实 KGML 同形的最小样本：带 DOCTYPE、多基因 entry、group entry、
# 一条带两个 subtype 的 relation、一条单 subtype 的 relation。
_MINIMAL_KGML = """<?xml version="1.0"?>
<!DOCTYPE pathway SYSTEM "https://www.kegg.jp/kegg/xml/KGML_v0.7.2_.dtd">
<pathway name="path:hsa04115" org="hsa" number="04115" title="p53 signaling pathway">
    <entry id="3" name="hsa:6477" type="gene"
        link="https://www.kegg.jp/dbget-bin/www_bget?hsa:6477">
        <graphics name="SIAH1, BURHAS, SIAH1A" fgcolor="#000000" bgcolor="#BFFFBF"
             type="rectangle" x="774" y="710" width="46" height="17"/>
    </entry>
    <entry id="5" name="hsa:10912 hsa:1647 hsa:4616" type="gene">
        <graphics name="GADD45G, CR6, DDIT2" x="100" y="200" width="46" height="17"/>
    </entry>
    <entry id="162" name="undefined" type="group">
        <graphics fgcolor="#000000" bgcolor="#FFFFFF" type="rectangle"
             x="693" y="87" width="46" height="34"/>
        <component id="54"/>
        <component id="55"/>
    </entry>
    <relation entry1="3" entry2="5" type="PPrel">
        <subtype name="activation" value="--&gt;"/>
        <subtype name="phosphorylation" value="+p"/>
    </relation>
    <relation entry1="5" entry2="162" type="GErel">
        <subtype name="inhibition" value="--|"/>
    </relation>
</pathway>
"""


# --------------------------------------------------------------------------- #
# 1) 基本结构
# --------------------------------------------------------------------------- #
def test_parse_kgml_reads_header_and_counts() -> None:
    # Act
    pathway = parse_kgml(_MINIMAL_KGML)

    # Assert：pathway_id 从 name="path:hsa04115" 推断
    assert pathway.pathway_id == "hsa04115"
    assert pathway.title == "p53 signaling pathway"
    assert pathway.organism == "hsa"
    assert len(pathway.nodes) == 3
    assert len(pathway.edges) == 2


def test_parse_kgml_keeps_all_ids_of_multi_gene_entry() -> None:
    # Act：KGML 允许一个 entry 聚合多个基因
    pathway = parse_kgml(_MINIMAL_KGML)
    entry = next(n for n in pathway.nodes if n.entry_id == "5")

    # Assert：三个标识都要保留，不能只取第一个
    assert entry.kegg_ids == ("hsa:10912", "hsa:1647", "hsa:4616")
    assert entry.node_type == "gene"


def test_group_entry_has_no_kegg_ids_and_falls_back_to_entry_name() -> None:
    # Act：group entry 的 name 固定是 "undefined"，不能当 KEGG 标识
    pathway = parse_kgml(_MINIMAL_KGML)
    group = next(n for n in pathway.nodes if n.entry_id == "162")

    # Assert
    assert group.kegg_ids == ()
    assert group.node_type == "group"
    assert group.name == "entry 162"


def test_display_name_takes_first_alias() -> None:
    # Assert：graphics/@name 是 "别名1, 别名2, ..."，只取第一个
    pathway = parse_kgml(_MINIMAL_KGML)
    entry = next(n for n in pathway.nodes if n.entry_id == "3")
    assert entry.name == "SIAH1"


def test_display_name_strips_trailing_ellipsis() -> None:
    # Arrange：单别名带省略号（KEGG 对超长别名会截断加 ...）
    xml = _MINIMAL_KGML.replace("SIAH1, BURHAS, SIAH1A", "VERYLONGGENE...")

    # Act
    pathway = parse_kgml(xml)
    entry = next(n for n in pathway.nodes if n.entry_id == "3")

    # Assert
    assert entry.name == "VERYLONGGENE"


# --------------------------------------------------------------------------- #
# 2) 坐标与边语义
# --------------------------------------------------------------------------- #
def test_parse_kgml_converts_graphics_coordinates_to_float() -> None:
    # Act
    pathway = parse_kgml(_MINIMAL_KGML)
    entry = next(n for n in pathway.nodes if n.entry_id == "3")

    # Assert：坐标必须转成 float，否则 Pydantic 校验会失败
    assert entry.x == 774.0
    assert entry.y == 710.0
    assert entry.width == 46.0
    assert entry.height == 17.0


def test_parse_relation_keeps_primary_subtype_and_full_list() -> None:
    # Act
    pathway = parse_kgml(_MINIMAL_KGML)
    first = pathway.edges[0]

    # Assert：主语义取第一个（决定箭头样式），完整列表另存
    assert first.src_entry == "3"
    assert first.dst_entry == "5"
    assert first.rel_type == "PPrel"
    assert first.subtype == "activation"
    assert first.subtypes == ("activation", "phosphorylation")


def test_parse_relation_without_subtype_yields_none() -> None:
    # Arrange
    xml = """<?xml version="1.0"?>
    <pathway name="path:hsa00010" title="Glycolysis">
        <entry id="1" name="hsa:1" type="gene"><graphics x="1" y="2"/></entry>
        <entry id="2" name="hsa:2" type="gene"><graphics x="3" y="4"/></entry>
        <relation entry1="1" entry2="2" type="PPrel"/>
    </pathway>"""

    # Act
    pathway = parse_kgml(xml)

    # Assert
    assert pathway.edges[0].subtype is None
    assert pathway.edges[0].subtypes == ()


# --------------------------------------------------------------------------- #
# 3) 失败路径
# --------------------------------------------------------------------------- #
def test_parse_kgml_rejects_empty_text() -> None:
    with pytest.raises(KgmlError, match="为空"):
        parse_kgml("   ")


def test_parse_kgml_rejects_malformed_xml() -> None:
    with pytest.raises(KgmlError, match="不是合法 XML"):
        parse_kgml("<pathway><entry></pathway>")


def test_parse_kgml_rejects_wrong_root_element() -> None:
    with pytest.raises(KgmlError, match="根元素"):
        parse_kgml("<notpathway/>")


def test_parse_kgml_raises_when_id_not_inferable() -> None:
    # Arrange：既无 name="path:xxx"，也无 org + number
    xml = '<pathway title="anonymous"><entry id="1" name="hsa:1" type="gene"/></pathway>'

    # Act / Assert
    with pytest.raises(KgmlError, match="无法从 KGML 推断"):
        parse_kgml(xml)


def test_parse_kgml_accepts_explicit_pathway_id() -> None:
    # Act：显式传入时优先于推断
    pathway = parse_kgml(_MINIMAL_KGML, pathway_id="custom-id")
    assert pathway.pathway_id == "custom-id"


def test_parse_kgml_rejects_entry_without_id() -> None:
    xml = '<pathway name="path:hsa00010"><entry name="hsa:1" type="gene"/></pathway>'
    with pytest.raises(KgmlError, match="缺少 id"):
        parse_kgml(xml)


# --------------------------------------------------------------------------- #
# 4) 契约转换
# --------------------------------------------------------------------------- #
def test_to_schemas_produces_pydantic_contracts() -> None:
    # Act
    pathway = parse_kgml(_MINIMAL_KGML)
    nodes, edges = to_schemas(pathway)

    # Assert：数据源层只产出 schemas 契约，不碰 ORM
    assert len(nodes) == 3
    assert len(edges) == 2
    assert nodes[0].pathway_id == "hsa04115"
    assert nodes[0].id is None  # 未落库
    assert nodes[1].kegg_ids == "hsa:10912 hsa:1647 hsa:4616"
    assert nodes[2].kegg_ids is None  # group entry 无标识
    assert edges[0].subtype == "activation"


def test_to_schemas_roundtrips_through_json() -> None:
    # Act：契约必须可 JSON 序列化（前端/HTTP 层直接消费）
    nodes, _edges = to_schemas(parse_kgml(_MINIMAL_KGML))
    payload = nodes[0].model_dump(mode="json")

    # Assert
    assert payload["entry_id"] == "3"
    assert payload["x"] == 774.0


# --------------------------------------------------------------------------- #
# 5) CLI：导入拓扑时必须同时建通路行
# --------------------------------------------------------------------------- #
def test_cli_import_creates_pathway_row(tmp_path, monkeypatch) -> None:
    """拓扑表没有外键，但 `/api/viz/network/{id}` 先查 pathways 判存在性。

    只写拓扑不建通路行会让"刚导入就 404"——这条用例把该行为钉住。
    """
    # Arrange：不发网络请求，直接替换抓取函数
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from db_models import Pathway
    from sources import kegg

    monkeypatch.setattr(kegg, "fetch_kgml", lambda pid, timeout=10, **_: _MINIMAL_KGML)
    url = f"sqlite+pysqlite:///{(tmp_path / 'cli.db').as_posix()}"

    # Act
    exit_code = kegg.main(["hsa04115", "--db-url", url])

    # Assert
    assert exit_code == 0
    engine = create_engine(url)
    with Session(engine) as session:
        row = session.get(Pathway, "hsa04115")
        assert row is not None
        assert row.name == "p53 signaling pathway"
        assert row.organism == "hsa"
        assert row.gene_count == 4  # 1 + 3（多基因 entry）+ 0（group）
