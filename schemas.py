"""schemas.py — Pydantic v2 模型（数据层/服务层对外的唯一契约）。

与 `db_models.py` 的分工：
    db_models  = 数据库里长什么样（内部实现）
    schemas    = 对外返回什么（稳定契约）
Repository 只把 ORM 对象翻译成这里的模型，绝不把 ORM 对象泄漏出去。

`from_attributes=True` 是 `model_validate(obj)` 能从 ORM 对象读属性的前提
（Pydantic v2 里它取代了 v1 的 `orm_mode`）。

⚠️ 同样地与 `tests/conftest.py` 里的等价桩逐字对齐，落地后桩自动失效。

文档约定（本文件所有字段都遵守）：
    * `description` —— 字段的业务含义与**边界行为**（可为空 / 谁生成 / 何时变），
      会出现在 OpenAPI 的 JSON Schema 里；
    * `examples`   —— 合法值示例，给 Swagger UI 的「Try it out」和读者做参照；
    * 模型级 `json_schema_extra={"example": {...}}` —— 该模型的完整报文示例。

⚠️ 这里只加**纯文档元数据**，不改任何默认值与必填性：
    `Field(description=..)` 不传 default，字段保持 required；
    `model_config` 在子类里写只写 `json_schema_extra`，Pydantic 会与基类的
    `from_attributes=True` **合并**（不是覆盖），因此 `model_validate(orm_obj)`
    照旧可用。这两点由 `tests/test_api_docs.py` 与既有数据层用例共同钉住。
"""

from __future__ import annotations

from datetime import datetime
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, computed_field

# --------------------------------------------------------------------------- #
# 泛型分页信封（数据层 BaseRepository.paginate() 的返回契约）
# --------------------------------------------------------------------------- #
T = TypeVar("T", bound=BaseModel)


class Page(BaseModel, Generic[T]):
    """分页结果信封。

    与实体 Schema 平级，是对外契约的一部分（repository 的 ``paginate()`` 返回它）。
    ``items`` 是某一页的实体列表（已翻译为对应 Schema，不含 ORM 对象）；
    ``total`` 是不受 limit/offset 影响的总命中数；``page`` / ``pages`` 为派生字段，
    方便前端直接翻页，无需自己再算一遍。
    """

    items: list[T] = Field(description="本页实体列表（已翻译为对应 Schema，绝不含 ORM 对象）。")
    total: int = Field(
        gt=-1,
        description="满足过滤条件的总记录数（不受 limit/offset 影响），可用于计算总页数。",
    )
    limit: int = Field(
        gt=0,
        description="本页大小（调用方传入的 page size，必须 ≥ 1；为 0 会让页码无法计算）。",
    )
    offset: int = Field(
        ge=0,
        description="本页起始偏移（调用方传入；offset=0 表示第一页）。",
    )

    @computed_field(  # type: ignore[prop-decorator]
        description="当前页码（从 1 开始，且不超过总页数）：min(offset // limit + 1, pages)。"
    )
    @property
    def page(self) -> int:
        """当前页码。

        ⚠️ 必须与 ``pages`` 夹取，否则 ``offset`` 超出末页时会出现
        ``page=2000 / pages=1`` 这种自相矛盾的组合（实测 ``limit=5&offset=9999``
        在空结果集上就是如此），前端的"上一页/下一页"会直接翻到负数。
        越界 offset 视为"落在末页"，与 SQL 返回空 items 的语义一致。
        """
        return max(1, min(self.offset // self.limit + 1, self.pages))

    @computed_field(description="总页数（向上取整）：total 为 0 时记为 1。")  # type: ignore[prop-decorator]
    @property
    def pages(self) -> int:
        return (self.total + self.limit - 1) // self.limit or 1


__all__ = [
    "AnalysisSchema",
    "GeneSchema",
    "Page",
    "PathwayEdgeSchema",
    "PathwayNodeSchema",
    "PathwaySchema",
    "PathwaySearchHit",
    "PathwaySubgraph",
]


class _OrmBase(BaseModel):
    """所有输出模型的基类：允许从 ORM 对象属性构造。"""

    model_config = ConfigDict(from_attributes=True)


class GeneSchema(_OrmBase):
    """基因（对外契约）。主键是数据库自增 int，不是 symbol。"""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": 1,
                "symbol": "TP53",
                "name": "tumor protein p53",
                "pathway_id": "hsa04115",
                "chromosome": "17p13.1",
            }
        }
    )

    id: int | None = Field(
        default=None,
        description=(
            "数据库自增主键。**仅当对象已落库时才有值**；"
            "构造待插入对象时保持缺省，由数据库生成后在响应里回传。"
        ),
        examples=[1, 42],
    )
    symbol: str = Field(
        description="基因符号（HGNC symbol），存储与匹配时统一为大写。长度 1–32。",
        examples=["TP53", "BRCA1", "EGFR"],
    )
    name: str = Field(
        description="基因全称。长度 1–255，无唯一约束（允许同名录入）。",
        examples=["tumor protein p53", "BRCA1 DNA repair associated"],
    )
    pathway_id: str | None = Field(
        default=None,
        description=(
            "所属通路 id（KEGG 风格小写），长度 ≤32。"
            "`None` 表示尚未归属任何通路，**不代表查询失败**。"
        ),
        examples=["hsa04115", "hsa00010", None],
    )
    chromosome: str | None = Field(
        default=None,
        description="染色体定位，长度 ≤16。`None` 表示未知。",
        examples=["17p13.1", "13q13.1", None],
    )


class PathwaySchema(_OrmBase):
    """生物通路（对外契约）。主键是 KEGG 风格的**字符串** id。"""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "hsa04115",
                "name": "p53 signaling pathway",
                "category": "Cellular Processes",
                "organism": "hsa",
                "gene_count": 68,
            }
        }
    )

    id: str = Field(
        description="通路 id。与 `GeneSchema.id` 不同，这里是**字符串且由外部给定**（非自增）。",
        examples=["hsa04115", "hsa00010"],
    )
    name: str = Field(
        description="通路名称。长度 ≤255。",
        examples=["p53 signaling pathway", "Glycolysis / Gluconeogenesis"],
    )
    category: str | None = Field(
        default=None,
        description="KEGG 一级分类（`Cellular Processes` / `Metabolism` 等），≤64 字符。",
        examples=["Cellular Processes", "Metabolism", None],
    )
    organism: str | None = Field(
        default=None,
        description="物种三字母码，≤16 字符。`hsa` = 人类。",
        examples=["hsa", "mmu", None],
    )
    gene_count: int = Field(
        default=0,
        description="该通路收录的基因数。缺省 0（表示未统计，而非该通路没有基因）。",
        examples=[0, 68],
    )


class PathwaySearchHit(_OrmBase):
    """检索命中的通路（对外契约）：**足以直接渲染图节点**的最小字段集。

    为什么不是 `PathwaySchema + score`：检索层此前只回 `{id, score}`，前端拿到 id
    却没有名称/大小/分类，画不出节点、也没法做图例。这里把「渲染一个节点所需的
    字段」一次性定死，避免调用方再逐条回查。

    ⚠️ `score` 是**查询内相对分**（本批最高分归一为 1.0），只用于同一次结果内排序，
    跨查询不可比较 —— 把 BM25 原始分当绝对相关性是常见误用。
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "hsa04115",
                "name": "p53 signaling pathway",
                "category": "Cellular Processes",
                "organism": "hsa",
                "gene_count": 68,
                "score": 1.0,
            }
        }
    )

    id: str = Field(
        description="通路 id（KEGG 风格）。",
        examples=["hsa04115", "hsa00010"],
    )
    name: str = Field(
        description="通路名称，用于节点标签。",
        examples=["p53 signaling pathway"],
    )
    category: str | None = Field(
        default=None,
        description="KEGG 一级分类，可用于节点配色/分组。",
        examples=["Cellular Processes", "Metabolism", None],
    )
    organism: str | None = Field(
        default=None,
        description="物种三字母码。`hsa` = 人类。",
        examples=["hsa", None],
    )
    gene_count: int = Field(
        default=0,
        description="基因数，可用于节点大小映射。缺省 0 表示未统计。",
        examples=[0, 68],
    )
    score: float = Field(
        default=0.0,
        description=(
            "相关性得分，**查询内相对值**：本批最高分为 1.0，其余按比例缩放；"
            "精确 id 命中固定为 1.0。仅用于同一次结果内排序，跨查询不可比较。"
        ),
        examples=[0.0, 0.42, 1.0],
    )


class AnalysisSchema(_OrmBase):
    """差异分析任务/结果记录（对外契约）。"""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": 7,
                "method": "deseq2",
                "dataset": "airway",
                "created_at": "2026-09-15T15:55:34Z",
                "status": "done",
            }
        }
    )

    id: int | None = Field(
        default=None,
        description="数据库自增主键。未落库时为 `None`。",
        examples=[7, None],
    )
    method: str = Field(
        description="差异分析方法名（小写）。长度 ≤32。",
        examples=["deseq2", "edger", "limma"],
    )
    dataset: str = Field(
        description="使用的数据集标识。长度 ≤64。",
        examples=["airway", "gse12345"],
    )
    created_at: datetime | None = Field(
        default=None,
        description=(
            "任务创建时间（ISO 8601，UTC）。`None` 表示尚未写入时间戳。"
            "⚠️ 该列无数据库默认值，需由业务层显式赋值。"
        ),
        examples=["2026-09-15T15:55:34Z", None],
    )
    status: str = Field(
        default="done",
        description="任务状态。缺省 `done`（当前实现只区分字符串，未做枚举约束）。",
        examples=["done", "running", "failed"],
    )


# --------------------------------------------------------------------------- #
# 通路拓扑（P0-a：KGML 落库后的对外契约，供网络图渲染使用）
# --------------------------------------------------------------------------- #
class PathwayNodeSchema(_OrmBase):
    """通路拓扑节点（对外契约）。

    ⚠️ 粒度是 **KGML entry**，不是一个基因：一个方框可能聚合多个基因，
    它们一起放在 `kegg_ids` 里。
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": 1,
                "pathway_id": "hsa04115",
                "entry_id": "10",
                "kegg_ids": "hsa:472",
                "name": "ATM",
                "node_type": "gene",
                "x": 372.0,
                "y": 707.0,
                "width": 46.0,
                "height": 17.0,
            }
        }
    )

    id: int | None = Field(
        default=None,
        description="数据库自增主键。未落库时为 `None`。",
        examples=[1, 128],
    )
    pathway_id: str = Field(
        description="所属通路 id（KEGG 风格，如 `hsa04115`）。",
        examples=["hsa04115", "hsa00010"],
    )
    entry_id: str = Field(
        description=(
            "KGML 内的 entry id（字符串形式）。边的 `src_entry`/`dst_entry` 引用此值，"
            "**不是**数据库主键。"
        ),
        examples=["3", "10"],
    )
    kegg_ids: str | None = Field(
        default=None,
        description=(
            "该 entry 覆盖的 KEGG 标识，空格分隔。多基因 entry 会有多个值；"
            "`group` / `map` 类型可能为 `None`。"
        ),
        examples=["hsa:472", "hsa:10912 hsa:1647 hsa:4616", None],
    )
    name: str = Field(
        description=(
            "显示名。取 KGML `graphics/@name` 的第一个别名（去掉后缀省略号）；"
            "无别名时回退到首个 KEGG 标识，再回退到 `entry {id}`。"
        ),
        examples=["ATM", "GADD45G", "entry 162"],
    )
    node_type: str = Field(
        default="gene",
        description="KGML entry 类型：`gene` / `compound` / `group` / `map` / `ortholog`。",
        examples=["gene", "compound", "group"],
    )
    x: float | None = Field(
        default=None,
        description="KEGG 官方图中的 x 坐标（像素）。可直接作为力导向布局的初始位置。",
        examples=[372.0, None],
    )
    y: float | None = Field(
        default=None,
        description="KEGG 官方图中的 y 坐标（像素）。与 `x` 同时存在才可用作布局种子。",
        examples=[707.0, None],
    )
    width: float | None = Field(
        default=None,
        description="节点在官方图中的宽度（像素），可用于决定节点视觉大小。",
        examples=[46.0, None],
    )
    height: float | None = Field(
        default=None,
        description="节点在官方图中的高度（像素）。",
        examples=[17.0, None],
    )


class PathwayEdgeSchema(_OrmBase):
    """通路拓扑边（对外契约），带方向与语义。"""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": 1,
                "pathway_id": "hsa04115",
                "src_entry": "10",
                "dst_entry": "9",
                "rel_type": "PPrel",
                "subtype": "activation",
            }
        }
    )

    id: int | None = Field(
        default=None,
        description="数据库自增主键。未落库时为 `None`。",
        examples=[1, 57],
    )
    pathway_id: str = Field(
        description="所属通路 id。",
        examples=["hsa04115"],
    )
    src_entry: str = Field(
        description="起点 `entry_id`（与 `PathwayNodeSchema.entry_id` 同域）。",
        examples=["10", "8"],
    )
    dst_entry: str = Field(
        description="终点 `entry_id`。与 `src_entry` 相同表示自环，渲染时应跳过。",
        examples=["9", "7"],
    )
    rel_type: str = Field(
        default="PPrel",
        description=(
            "KGML relation 类型：`PPrel`（蛋白-蛋白）/ `GErel`（基因表达）/ "
            "`PCrel`（蛋白-化合物）/ `maplink`（跨图引用）。"
        ),
        examples=["PPrel", "GErel", "PCrel"],
    )
    subtype: str | None = Field(
        default=None,
        description=(
            "主语义子类型，决定箭头样式：`activation` / `inhibition` / `binding` / "
            "`phosphorylation` 等。⚠️ KGML 允许一条 relation 带多个 subtype，"
            "此处只保留**第一个**。"
        ),
        examples=["activation", "inhibition", "binding", None],
    )


class PathwaySubgraph(BaseModel):
    """一张通路的可渲染子图：节点 + 边 + 来源标记。

    这是"数据 → 可视化"的交接点：`has_layout=True` 时前端可直接用 `x`/`y`
    作为布局种子（省一次力导向），否则由前端或服务端跑布局。
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "pathway_id": "hsa04115",
                "source": "kgml",
                "nodes": [{"entry_id": "10", "name": "ATM", "node_type": "gene"}],
                "edges": [{"src_entry": "10", "dst_entry": "9", "subtype": "activation"}],
            }
        }
    )

    pathway_id: str = Field(
        description="通路 id。",
        examples=["hsa04115"],
    )
    source: Literal["kgml", "bipartite"] = Field(
        description=(
            "数据来源：`kgml` = KEGG 官方拓扑（有方向与语义）；"
            "`bipartite` = 由 `genes.pathway_id` 生成的兜底二部图（无方向语义）。"
        ),
        examples=["kgml", "bipartite"],
    )
    nodes: list[PathwayNodeSchema] = Field(
        default_factory=list,
        description="节点列表。空列表表示该通路尚无拓扑数据。",
    )
    edges: list[PathwayEdgeSchema] = Field(
        default_factory=list,
        description="边列表。空列表表示该通路尚无拓扑数据。",
    )

    @computed_field(description="节点数。")  # type: ignore[prop-decorator]
    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @computed_field(description="边数。")  # type: ignore[prop-decorator]
    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @computed_field(description="是否所有节点都带可用的 KEGG 原生坐标（可作布局种子）。")  # type: ignore[prop-decorator]
    @property
    def has_layout(self) -> bool:
        return bool(self.nodes) and all(n.x is not None and n.y is not None for n in self.nodes)
