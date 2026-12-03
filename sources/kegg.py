"""sources/kegg.py — KEGG KGML 抓取与解析（P0-a：补通路拓扑数据）。

为什么要 KGML：`db_models` 里只有 `Gene.pathway_id` 这条多对一引用，画不出
真实的通路网络。KEGG 的 KGML 提供官方拓扑——节点是 `<entry>`、边是
`<relation>`（带 activation / inhibition 等语义），并且自带坐标。

依赖：**仅标准库**（`urllib` 抓取 + `xml.etree` 解析），无需 API key。

⚠️ 使用条款：KEGG 数据受其学术使用条款约束，公开部署前请确认许可；
   商用或公网场景建议改用 Reactome / WikiPathways（同样提供拓扑）。

⚠️ 覆盖范围：本模块解析 `<entry>` 与 `<relation>`。代谢通路里的 `<reaction>`
   （底物/产物关系）暂未接入，因此**代谢类通路导入后是 0 边**（只能画孤立节点）。
   这不是解析 bug，网络图端点会给出显式 warning 说明原因。

批量导入用法：

    python -m sources.kegg hsa04115                 # 单条
    python -m sources.kegg --list-organism hsa --limit 40 --skip-existing
    python -m sources.kegg --refresh-categories     # 只刷新分类（官方 CLASS 字段）
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Callable, Sequence, TypeVar

from schemas import PathwayEdgeSchema, PathwayNodeSchema

__all__ = [
    "KGML_URL_TEMPLATE",
    "LIST_URL_TEMPLATE",
    "KgmlEdge",
    "KgmlError",
    "KgmlNode",
    "KgmlPathway",
    "category_from_pathway_id",
    "fetch_categories",
    "fetch_kgml",
    "list_pathways",
    "main",
    "parse_categories",
    "parse_kgml",
    "to_schemas",
]

#: KEGG REST 端点。返回 KGML（XML），无需鉴权。
KGML_URL_TEMPLATE = "https://rest.kegg.jp/get/{pathway_id}/kgml"

#: KEGG 通路清单端点（`{organism}` 为物种码，如 hsa / mmu）。
LIST_URL_TEMPLATE = "https://rest.kegg.jp/list/pathway/{organism}"

#: KEGG flat file 端点，支持一次查多个（`+` 连接，官方上限 10 条/请求）。
FLAT_URL_TEMPLATE = "https://rest.kegg.jp/get/{ids}"

#: 单个显示名的最大长度（与 `PathwayNode.name` 的 String(255) 对齐）。
_MAX_NAME_LEN = 255

#: KEGG 通路编号前两位 → 一级分类，**仅用于没有 BRITE 数据时的兜底**。
#:
#: ⚠️ 这张表只保留**高置信**的段。KEGG 编号并不严格对应大类：
#: `04115`（p53）与 `04010`（MAPK）同为 04 开头，前者是 Cellular processes、
#: 后者是 Environmental information processing；`00` 与 `01` 才是纯代谢段。
#: 早期版本按 02/03/04 硬猜，结果 41 条导入里 34 条标错或为空。
#: 要准确分类请用 `fetch_brite_categories()`（BRITE 层级是官方口径）。
_KEGG_CATEGORY_BY_PREFIX: dict[str, str] = {
    "00": "Metabolism",
    "01": "Metabolism",
}


_T = TypeVar("_T")


class KgmlError(ValueError):
    """KGML 抓取或解析失败（非法 XML / 根元素不符 / 缺关键属性）。"""


@dataclass(frozen=True)
class KgmlNode:
    """KGML `<entry>` 的解析结果。粒度是 entry，不是一个基因。"""

    entry_id: str
    kegg_ids: tuple[str, ...]
    name: str
    node_type: str
    x: float | None = None
    y: float | None = None
    width: float | None = None
    height: float | None = None


@dataclass(frozen=True)
class KgmlEdge:
    """KGML `<relation>` 的解析结果。

    `subtype` 是主语义（决定箭头样式），`subtypes` 保留完整列表
    （KGML 允许多个，如 activation + phosphorylation）。
    """

    src_entry: str
    dst_entry: str
    rel_type: str
    subtype: str | None = None
    subtypes: tuple[str, ...] = ()


@dataclass(frozen=True)
class KgmlPathway:
    """一张通路的完整拓扑。"""

    pathway_id: str
    title: str
    organism: str | None
    nodes: tuple[KgmlNode, ...]
    edges: tuple[KgmlEdge, ...]


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
def parse_kgml(xml_text: str, *, pathway_id: str | None = None) -> KgmlPathway:
    """把 KGML 文本解析成 `KgmlPathway`（纯函数，不发网络请求）。

    `pathway_id` 省略时从根元素推断：优先 `name="path:hsa04115"` 的后半段，
    其次 `org + number`，都推不出则抛 `KgmlError`。
    """
    if not xml_text or not xml_text.strip():
        raise KgmlError("KGML 内容为空")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise KgmlError(f"KGML 不是合法 XML：{exc}") from exc

    if _local(root.tag) != "pathway":
        raise KgmlError(f"KGML 根元素应为 <pathway>，实际为 <{_local(root.tag)}>")

    pid = pathway_id or _infer_pathway_id(root)
    nodes = tuple(_parse_entry(el) for el in root.findall("entry"))
    edges = tuple(_parse_relation(el) for el in root.findall("relation"))

    return KgmlPathway(
        pathway_id=pid,
        title=(root.get("title") or "").strip(),
        organism=root.get("org"),
        nodes=nodes,
        edges=edges,
    )


def _parse_entry(el: ET.Element) -> KgmlNode:
    entry_id = (el.get("id") or "").strip()
    if not entry_id:
        raise KgmlError("KGML entry 缺少 id 属性")

    node_type = (el.get("type") or "gene").strip()
    raw_names = (el.get("name") or "").split()
    # group entry 的 name 固定是 "undefined"，不是 KEGG 标识
    kegg_ids: tuple[str, ...] = () if raw_names[:1] == ["undefined"] else tuple(raw_names)

    graphics = el.find("graphics")
    graphic_name = graphics.get("name") if graphics is not None else None

    return KgmlNode(
        entry_id=entry_id,
        kegg_ids=kegg_ids,
        name=_display_name(graphic_name, kegg_ids, entry_id),
        node_type=node_type,
        x=_to_float(graphics.get("x") if graphics is not None else None),
        y=_to_float(graphics.get("y") if graphics is not None else None),
        width=_to_float(graphics.get("width") if graphics is not None else None),
        height=_to_float(graphics.get("height") if graphics is not None else None),
    )


def _parse_relation(el: ET.Element) -> KgmlEdge:
    src = (el.get("entry1") or "").strip()
    dst = (el.get("entry2") or "").strip()
    if not src or not dst:
        raise KgmlError("KGML relation 缺少 entry1 / entry2 属性")

    subtypes = tuple(
        name for sub in el.findall("subtype") if (name := (sub.get("name") or "").strip())
    )
    return KgmlEdge(
        src_entry=src,
        dst_entry=dst,
        rel_type=(el.get("type") or "PPrel").strip(),
        subtype=subtypes[0] if subtypes else None,
        subtypes=subtypes,
    )


def _infer_pathway_id(root: ET.Element) -> str:
    name = root.get("name") or ""
    if ":" in name:
        tail = name.split(":", 1)[1].strip()
        if tail:
            return tail

    org = (root.get("org") or "").strip()
    number = (root.get("number") or "").strip()
    if org and number:
        return f"{org}{number}"

    raise KgmlError("无法从 KGML 推断 pathway_id，请显式传入 pathway_id")


def _display_name(graphic_name: str | None, kegg_ids: tuple[str, ...], entry_id: str) -> str:
    """KGML 的 `graphics/@name` 形如 `"SIAH1, BURHAS, SIAH1A"`，取首个别名。"""
    if graphic_name:
        first = graphic_name.split(",", 1)[0].strip()
        if first.endswith("..."):
            first = first[:-3].strip()
        if first:
            return first[:_MAX_NAME_LEN]

    if kegg_ids:
        return kegg_ids[0][:_MAX_NAME_LEN]

    return f"entry {entry_id}"


def _to_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _local(tag: str) -> str:
    """去掉 `{namespace}` 前缀（KGML 一般无命名空间，防御性处理）。"""
    return tag.rsplit("}", 1)[-1]


# --------------------------------------------------------------------------- #
# 抓取
# --------------------------------------------------------------------------- #
def _request_text(
    url: str,
    *,
    timeout: float,
    use_proxy: bool,
    label: str,
) -> str:
    """抓 URL 并解码为文本；网络异常统一翻成 `KgmlError`。

    ⚠️ `use_proxy=False` 走空 `ProxyHandler`，用于**代理拦截了 KEGG 的环境**：
    实测某些 corporate / 沙箱代理会对 `rest.kegg.jp` 返 502（Tunnel connection
    failed），而 curl 直连正常。默认仍尊重 `HTTPS_PROXY` —— 不能替用户决定绕过
    公司代理，但必须给出这个开关，否则该环境下整条导入链路无解。
    """
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "PathwayPilot/0.1 (academic use; topology import)"},
    )
    try:
        if use_proxy:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=timeout) as response:
            return response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise KgmlError(f"{label}失败：HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise KgmlError(f"{label}失败：{exc.reason}") from exc
    except TimeoutError as exc:
        raise KgmlError(f"{label}超时（{timeout}s）") from exc


def fetch_kgml(pathway_id: str, *, timeout: float = 15.0, use_proxy: bool = True) -> str:
    """抓取一张通路的 KGML 文本。

    ⚠️ 这是本模块**唯一**发网络请求的函数；解析与落库都可在离线测试里单独验证。
    """
    pid = (pathway_id or "").strip()
    if not pid:
        raise KgmlError("pathway_id 不能为空")

    return _request_text(
        KGML_URL_TEMPLATE.format(pathway_id=pid),
        timeout=timeout,
        use_proxy=use_proxy,
        label=f"抓取 {pid} ",
    )


def list_pathways(
    organism: str, *, timeout: float = 15.0, use_proxy: bool = True
) -> list[tuple[str, str]]:
    """列出某物种的全部通路，返回 `[(id, name), ...]`。

    KEGG 返回的是制表符分隔的纯文本（`hsa04115\\tp53 signaling pathway`），
    不是 JSON —— 解析按行 split 一次即可，千万别上正则。
    """
    org = (organism or "").strip().lower()
    if not org:
        raise KgmlError("organism 不能为空")

    raw = _request_text(
        LIST_URL_TEMPLATE.format(organism=org),
        timeout=timeout,
        use_proxy=use_proxy,
        label=f"列出 {org} 通路",
    )

    entries: list[tuple[str, str]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t", 1)
        pid = fields[0].strip()
        name = fields[1].strip() if len(fields) > 1 else pid
        if pid:
            entries.append((pid, name))
    return entries


def category_from_pathway_id(pathway_id: str) -> str | None:
    """按 KEGG 编号前两位推一级分类（`hsa04115` → `Cellular processes`）。

    编号不是 5 位数字（如 `map01100` 之外的异常 id）时返回 None —— 宁可留空，
    也不要猜一个错分类把着色搞乱。

    ⚠️ 只对代谢段可靠（`00`/`01`）。信号转导、疾病段的编号与大类不一一对应，
    这些请用 `fetch_categories()` 拿官方 `CLASS` 字段。
    """
    match = re.search(r"(\d{5})$", pathway_id or "")
    if match is None:
        return None
    return _KEGG_CATEGORY_BY_PREFIX.get(match.group(1)[:2])


def parse_categories(flat_text: str) -> dict[str, str]:
    """从 KEGG flat file 文本里解析 `{pathway_id: 一级分类}`。

    flat file 是多条记录以 `///` 分隔的文本，每条有：

    ```
    ENTRY       hsa04115            Pathway
    CLASS       Cellular Processes; Cell growth and death
    ```

    只取 `CLASS` 的第一段（一级分类）—— 二级分类太细，不适合当"着色分组"。
    """
    categories: dict[str, str] = {}
    for block in flat_text.split("///"):
        pid: str | None = None
        klass: str | None = None
        for line in block.splitlines():
            if line.startswith("ENTRY"):
                fields = line.split()
                if len(fields) >= 2:
                    pid = fields[1].strip()
            elif line.startswith("CLASS"):
                raw = line[len("CLASS") :].strip()
                first = raw.split(";", 1)[0].strip()
                if first:
                    klass = first
        if pid and klass:
            categories[pid] = klass
    return categories


def fetch_categories(
    pathway_ids: Sequence[str],
    *,
    timeout: float = 20.0,
    use_proxy: bool = True,
    batch_size: int = 10,
) -> dict[str, str]:
    """批量取通路的一级分类（KEGG 官方 `CLASS` 字段）。

    一次请求最多带 10 个 id（KEGG 官方限制，超了会被截断或报错），所以按
    `batch_size` 切块。返回 `{id: 分类}`；抓不到的 id 不在结果里 —— 调用方
    应保留原值而不是清空。
    """
    ids = [pid for pid in pathway_ids if pid]
    categories: dict[str, str] = {}
    for start in range(0, len(ids), batch_size):
        chunk = ids[start : start + batch_size]
        text = _request_text(
            FLAT_URL_TEMPLATE.format(ids="+".join(chunk)),
            timeout=timeout,
            use_proxy=use_proxy,
            label=f"查询 {len(chunk)} 条通路的分类",
        )
        categories.update(parse_categories(text))
    return categories


# --------------------------------------------------------------------------- #
# 契约转换
# --------------------------------------------------------------------------- #
def to_schemas(pathway: KgmlPathway) -> tuple[list[PathwayNodeSchema], list[PathwayEdgeSchema]]:
    """`KgmlPathway` → (节点契约列表, 边契约列表)。

    数据源层只产出 `schemas.py` 的模型，不直接构造 ORM —— 与
    「repositories/ 之上不 import db_models」的约定保持一致。
    """
    nodes = [
        PathwayNodeSchema(
            pathway_id=pathway.pathway_id,
            entry_id=node.entry_id,
            kegg_ids=" ".join(node.kegg_ids) if node.kegg_ids else None,
            name=node.name,
            node_type=node.node_type,
            x=node.x,
            y=node.y,
            width=node.width,
            height=node.height,
        )
        for node in pathway.nodes
    ]
    edges = [
        PathwayEdgeSchema(
            pathway_id=pathway.pathway_id,
            src_entry=edge.src_entry,
            dst_entry=edge.dst_entry,
            rel_type=edge.rel_type,
            subtype=edge.subtype,
        )
        for edge in pathway.edges
    ]
    return nodes, edges


def _with_retry(fn: Callable[[], _T], *, attempts: int = 3, delay: float = 2.0) -> _T:
    """跑 `fn()`，失败按 2s/4s 退避重试。

    KEGG 的限流表现是直接 reset 连接（`WinError 10054`），不是 429，所以
    没有任何响应头可以读；只能靠退避重试。清单请求只发一次却决定整批是否
    能跑，值得重试；单条 KGML 的失败由主循环自己处理（跳过并记账）。
    """
    last: KgmlError | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except KgmlError as exc:
            last = exc
            if attempt + 1 < attempts:
                time.sleep(delay * (attempt + 1))
    assert last is not None
    raise last


# --------------------------------------------------------------------------- #
# CLI
#   python -m sources.kegg hsa04115 [hsa04210 ...]
#   python -m sources.kegg --list-organism hsa --limit 40 --skip-existing
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sources.kegg",
        description="抓取 KEGG KGML 并写入通路拓扑表（pathway_nodes / pathway_edges）。",
    )
    parser.add_argument(
        "pathway_ids",
        nargs="*",
        help="通路 id，如 hsa04115。与 --list-organism 二选一（也可同时给，先导显式 id）。",
    )
    parser.add_argument(
        "--list-organism",
        default=None,
        metavar="ORG",
        help="从 KEGG 拉取该物种的全部通路清单再批量导入，如 hsa。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="最多**成功导入** N 条（不是尝试 N 条；超大通路会被跳过并继续）。",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=200,
        metavar="N",
        help="批量模式下的最大尝试条数，防止清单异常时无限抓取（默认 200）。",
    )
    parser.add_argument(
        "--from-id",
        default=None,
        metavar="PATHWAY_ID",
        help="批量模式下从清单里的这个 id 开始（如 hsa04000 跳到细胞过程段）。",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=400,
        metavar="N",
        help="单条通路的节点上限，超过则跳过（默认 400；hsa01100 这类全局图有数千节点）。",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="已有拓扑的通路直接跳过（增量导入用；不加则覆盖重建，本身也是幂等的）。",
    )
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="导入完成后不重建 FTS 检索索引（默认会重建，否则搜不到新数据）。",
    )
    parser.add_argument(
        "--refresh-categories",
        action="store_true",
        help="把已入库通路的 category 按 KEGG 官方 CLASS 刷新一遍（10 条/请求），不抓 KGML。",
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="SQLAlchemy URL；缺省读 PATHWAYPILOT_DATABASE_URL，再退回本地 SQLite。",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="忽略 HTTPS_PROXY 直连 KEGG。代理拦截 rest.kegg.jp（报 502 Tunnel failed）时用。",
    )
    parser.add_argument("--timeout", type=float, default=20.0, help="单条抓取超时（秒）")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.4,
        metavar="SEC",
        help="批量模式下每条之间的间隔（默认 0.4s；KEGG 会限流，连续请求易被 reset）。",
    )
    args = parser.parse_args(argv)

    if not args.pathway_ids and not args.list_organism and not args.refresh_categories:
        parser.error("请给出通路 id、--list-organism 或 --refresh-categories")

    use_proxy = not args.no_proxy

    # 延迟导入：让解析函数在无数据库依赖的场景（如纯解析测试）也能用
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from app.db import DEFAULT_DATABASE_URL, create_db_engine, init_db
    from db_models import Pathway
    from repositories.pathway_search_repository import PathwaySearchRepository
    from repositories.topology_repository import PathwayTopologyRepository

    url = args.db_url or os.environ.get("PATHWAYPILOT_DATABASE_URL", DEFAULT_DATABASE_URL)
    engine = create_db_engine(url)
    init_db(engine)

    # ------------------------------------------------------------------ #
    # 分类刷新：只更新已有通路的 category，不碰拓扑
    # ------------------------------------------------------------------ #
    if args.refresh_categories:
        with Session(engine) as session:
            rows = list(session.scalars(select(Pathway)))
            ids = [row.id for row in rows]
            if not ids:
                print("库里没有通路，先导入拓扑再刷新分类", file=sys.stderr)
                return 1
            try:
                categories = _with_retry(
                    lambda: fetch_categories(ids, timeout=args.timeout, use_proxy=use_proxy)
                )
            except KgmlError as exc:
                print(f"FAIL {exc}", file=sys.stderr)
                return 1
            updated = 0
            for entry in rows:
                klass = categories.get(entry.id)
                if klass and entry.category != klass:
                    entry.category = klass
                    updated += 1
            session.commit()
            print(f"分类刷新：{len(categories)}/{len(ids)} 条拿到官方 CLASS，更新 {updated} 条")
            missing = [pid for pid in ids if pid not in categories]
            if missing:
                print(f"未拿到分类（保留原值）：{', '.join(missing[:10])}")
        return 0

    # 目标清单：显式 id 优先，随后追加清单里尚未出现的条目
    targets: list[tuple[str, str]] = [(pid, "") for pid in args.pathway_ids]
    if args.list_organism:
        try:
            listed = _with_retry(
                lambda: list_pathways(args.list_organism, timeout=args.timeout, use_proxy=use_proxy)
            )
        except KgmlError as exc:
            print(f"FAIL {exc}", file=sys.stderr)
            return 1
        seen = {pid for pid, _ in targets}
        targets.extend((pid, name) for pid, name in listed if pid not in seen)
        if args.from_id:
            # 清单是按编号排的（01xxx 代谢在前、04xxx 细胞过程在后），
            # 只导前 N 条会得到清一色代谢通路，"apoptosis" 一条都搜不到。
            start = next((i for i, (pid, _) in enumerate(targets) if pid == args.from_id), None)
            if start is None:
                print(f"FAIL --from-id {args.from_id} 不在清单里", file=sys.stderr)
                return 1
            targets = targets[start:]
        print(f"清单：{args.list_organism} 共 {len(listed)} 条，待尝试 {len(targets)} 条")

    imported = skipped_existing = skipped_large = failed = attempted = 0
    failures: list[tuple[str, str]] = []

    with Session(engine) as session:
        repo = PathwayTopologyRepository(session)
        for pid, listed_name in targets:
            if args.max_attempts and attempted >= args.max_attempts:
                print(f"STOP 达到 --max-attempts={args.max_attempts}，停止尝试")
                break
            if args.limit is not None and imported >= args.limit:
                break

            attempted += 1
            try:
                if args.skip_existing and repo.has_topology(pid):
                    skipped_existing += 1
                    print(f"SKIP {pid}  已有拓扑")
                    continue

                # KEGG 会限流：连续请求常被 reset（WinError 10054）。
                # 节流 + 一次退避重试比"失败就跳过"更值 —— 后者会让语料出现
                # 无法解释的空洞。
                if attempted > 1 and args.delay > 0:
                    time.sleep(args.delay)
                try:
                    raw = fetch_kgml(pid, timeout=args.timeout, use_proxy=use_proxy)
                except KgmlError:
                    if attempted <= 1:
                        raise
                    time.sleep(1.5)
                    raw = fetch_kgml(pid, timeout=args.timeout, use_proxy=use_proxy)
                pathway = parse_kgml(raw, pathway_id=pid)
                nodes, edges = to_schemas(pathway)
                if len(nodes) > args.max_nodes:
                    skipped_large += 1
                    print(
                        f"SKIP {pid}  节点过多（{len(nodes)} > {args.max_nodes}）"
                        f"  ({pathway.title})"
                    )
                    continue

                # 拓扑表没有外键，但 `/api/viz/network/{id}` 会先查 pathways 判存在性。
                # 只导入拓扑而不建通路行，会让"刚导入就 404"。已有行不覆盖（人工维护的
                # 名称/分类优先），但可以把空着的 category 补上。
                row = session.get(Pathway, pid)
                if row is None:
                    session.add(
                        Pathway(
                            id=pid,
                            name=pathway.title or listed_name or pid,
                            # 分类来自编号前缀（KGML 不带分类），供前端按类着色
                            category=category_from_pathway_id(pid),
                            organism=pid[:3] if len(pid) > 3 else None,
                            gene_count=sum(len((node.kegg_ids or "").split()) for node in nodes),
                        )
                    )
                elif not row.category:
                    row.category = category_from_pathway_id(pid)

                graph = repo.replace_pathway(pid, nodes, edges)
                session.commit()
                imported += 1
                print(
                    f"OK   {pid}  {graph.node_count} nodes / {graph.edge_count} edges"
                    f"  ({pathway.title})"
                )
            except KgmlError as exc:
                session.rollback()
                failed += 1
                failures.append((pid, str(exc)))
                print(f"FAIL {pid}  {exc}", file=sys.stderr)

        # 索引与缓存：批量写入绕过了 Service，必须显式重建倒排索引。
        # `ensure_index()` 会比对数与表行数，不重建的话新导入的通路搜不到。
        if not args.no_index and imported:
            search_repo = PathwaySearchRepository(session)
            indexed = search_repo.rebuild_index()
            session.commit()
            print(f"INDEX 重建倒排索引：{indexed} 条")

    print(
        f"\n汇总：导入 {imported} / 已有跳过 {skipped_existing} / 过大跳过 {skipped_large}"
        f" / 失败 {failed} / 尝试 {attempted}"
    )
    if failures:
        print("失败明细：", file=sys.stderr)
        for pid, reason in failures:
            print(f"  - {pid}: {reason}", file=sys.stderr)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
