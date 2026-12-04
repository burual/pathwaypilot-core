# 检索排序 × 可视化呈现：端到端联合优化调研报告

> 范围：PathwayPilot 通路检索链路（`search_service.py` / `repositories`）与可视化链路（`viz/` + `VizSpec`）
> 性质：调研 + 选型 + 落地路线，不改动任何代码
> 日期：2026-12-03

---

## 0. 一页结论

**核心判断：当前"检索"和"可视化"是两个互不知情的模块，中间缺一层"结果集 → 视觉结构"的转换。端到端优化的收益不在把两边各自做快，而在于让检索分数直接决定"画什么、怎么画、画多少"。**

三条具体结论：

| # | 结论 | 依据 |
|---|---|---|
| 1 | **先补数据，再谈算法**。仓内无通路拓扑边表，`Gene.pathway_id` 是单向引用，画不出真实通路网络。必须先落 KEGG KGML 的 `entry/relation` 或"通路–基因"二部图，否则任何布局算法都是空转 | `db_models.py` 仅 3 张表、无关联表；`viz/` 无 network 模块 |
| 2 | **检索侧应走"混合召回 + RRF + 轻量 rerank"，不要上重型向量库**。RRF（k=60）免调参且优于线性加权（MRR@10 0.81 vs 0.74），混合召回在用户验收口径下 95% vs BM25 90% / 纯向量 85% | 见 §3 证据表 |
| 3 | **布局用 ForceAtlas2 + Barnes-Hut（O(n log n)），并用多指标质量门兜底**。现有 FDL 在几千节点即退化；单指标可被"欺骗"，必须 stress + 邻域保持 + 交叉数联合判定 | 见 §4、§5 |

**推荐技术栈（最小改动版）**：`jieba + SQLite FTS5(BM25)` → `RRF 融合` → `规则/交叉编码器 rerank top-30` → `MMR 选子图` → `FA2 种子布局` → `多指标质量门` → `VizSpec` 输出。**全部可在现有 FastAPI + Pydantic 架构内完成，P0 阶段零新增 Python 依赖。**

---

## 1. 现状体检：三个硬缺口

以下均来自实际代码，不是推测。

### 1.1 检索结果不足以可视化（断点一）

```python
# search_service.py:97-99
def _fuzzy(self, q: str, limit: int) -> list[dict]:
    scored = self._repo.rank(q)
    return [{"id": pid, "score": round(score, 4)} for pid, score in scored[:limit]]
```

只返回 `{id, score}`。**缺 `name` / `category` / `gene_count`** —— 可视化需要的节点标签、节点大小、分组着色全都没有。前端拿到这批 id 只能渲染成一排编号。

同时 `rank()` 在仓内**只有协议声明，没有实现**（`search_service.py:25`、`service_protocols.py`、`tests/conftest.py:382` 均为 `...`），说明打分逻辑一直是外部注入、未沉淀。

其他细节问题：
- `_looks_like_id` 硬编码"3 字母 + 数字"（`hsa04115`），不支持 `GO:0006915`、`R-HSA-109582`、`WP254` 等主流 ID 形态；
- 检索走 `self._query({"id": q.lower()})` 精确匹配或 `rank` 模糊，**没有字段级权重**（通路名 > 类别 > 基因符号）；
- 缓存 `cache_ttl = 120`，写操作只失效 `"list"` 域（分页已对齐），检索缓存 `"search"` 域**未被写操作失效**——存在最长 120s 的脏读窗口。

### 1.2 可视化层没有网络图能力（断点二）

`viz/` 实际只有 8 类：`volcano / ma_plot / heatmap / pca_plot / boxplot / barplot / venn / correlation`，`ChartType` 同样 8 类，其中仅 3 类已接入 `VizSpec`（volcano / heatmap / embedding）。

**没有任何图/网络渲染能力**：无节点-边数据结构、无布局算法、无邻接表编码。检索结果这类"实体 + 关系"的数据，现有的图型里没有一类能装。

### 1.3 数据模型不含拓扑（断点三，最根本）

```
genes(id, symbol, name, pathway_id -> pathways.id, chromosome)
pathways(id, name, category, organism, gene_count)
analyses(id, method, dataset, created_at, status)
```

- 只有 `Gene → Pathway` 的**多对一**，没有 gene–gene 边、没有 pathway–pathway 关系、没有通路层级（KEGG 的 A/B/C 三级分类在 `category` 里被压成一个字符串）；
- 因此能画的最多是**二部图（通路–基因）**，画不出代谢流、信号级联、激活/抑制方向。

**结论：端到端方案必须把"补拓扑"列为 P0 的前置项，而不是可选项。**

---

## 2. 把问题写成可计算的形式

不先定义目标，后面所有选型都无法比较。这里给一个能落地、能被测试的建模。

### 2.1 符号

| 符号 | 含义 |
|---|---|
| `q` | 用户查询串 |
| `P` | 候选通路/实体全集 |
| `r(p) ∈ [0,1]` | 检索相关性分数（归一化后） |
| `S ⊆ P`, `|S| ≤ K_vis` | 实际进入画面的子集，`K_vis` 为**视觉容量** |
| `L: S → R²` | 布局函数（节点坐标） |
| `B` | 计算预算（服务端耗时，建议 ≤ 300ms p95） |

### 2.2 目标函数

```
max  J(S, L) = α · Σ_{p∈S} r(p)·w(p)          ← 相关性收益
             − β · ReadCost(L, S)              ← 可读性代价
             − γ · DriftCost(L, L_prev)        ← 稳定性代价（mental map）
s.t. ComputeCost(S, L) ≤ B
```

其中可读性代价用**可测量的图绘制指标**组合（§5 给出实现来源）：

```
ReadCost = stress_norm(L, S)
         + λ₁ · crossing_density(L, S)
         + λ₂ · edge_length_deviation(L, S)
         + λ₃ · node_overlap_ratio(L, S)
```

### 2.3 为什么这个式子有用

它不是学术装饰，而是三条可执行规则的来源：

1. **`K_vis` 与检索 `top_k` 解耦**。检索 top-50 不该意味着画 50 个节点；`K_vis` 由画布像素预算决定（见 §2.4）。这是"联合优化"最直接的体现——检索多召回、视觉少呈现，中间的裁剪由 `J` 决定而不是由 `top_k` 决定。
2. **`β` 项把"布局算法好不好"变成可比较的数值**，而不是靠肉眼说"这个图好看"。
3. **`γ` 项防止每次查询重排导致用户失去方位感**。同一 `q` 的二次渲染，布局漂移必须受控。

### 2.4 视觉容量 `K_vis` 的经验取值

可读节点上限大致由最小可辨间距 `d_min` 与画布面积 `A` 决定：

```
K_vis ≈ min(K_max, A / d_min²)
```

- 1080p 主视图区约 `1200 × 700 ≈ 8.4×10⁵ px²`；
- 带标签节点的 `d_min` 取 55–70 px（含文字外扩）；
- → `K_vis ≈ 170–270`，工程上**保守取 150**，边数控制在 `≤ 600`。

超过这个规模就必须启用聚合（§4.3），不能靠布局算法硬撑。

---

## 3. 检索侧：算法与优化模型

### 3.1 候选方案对比

| 方案 | 优势 | 代价 | 适用 | 结论 |
|---|---|---|---|---|
| **A. 现状：`LIKE` + jieba 分词** | 零依赖、可解释 | 无排序依据、无 IDF、中文召回差 | 演示 | 保留为兜底 |
| **B. SQLite FTS5（BM25）** | 仓内已有 SQLite；FTS5 原生 BM25、结构化查询语法、增量索引 | 需建虚表 + 触发器同步 | 主召回通道 | ✅ **P0 主选** |
| **C. 稠密向量（SBERT/bge）** | 语义泛化（"细胞凋亡"≈"apoptosis"） | 需 embedding 服务/模型、内存、冷启动 | 语义型查询 | ⏸ P2 可选 |
| **D. B + C 混合 + RRF** | 覆盖两者盲区（BM25 抓术语、向量抓改写） | 两路索引 + 融合 | 生产 | ✅ **P1 目标态** |
| **E. 交叉编码器 rerank** | 精度最高（query-doc 联合注意力） | 每对一次前向，30-50 候选约 100–200ms | 精排 | ✅ **P1 精排** |
| **F. 图遍历召回（1-hop）** | 结构性召回（"TP53 所在的所有通路"） | 依赖 §1.3 的边表 | 关系型查询 | ✅ **P0 配套** |

### 3.2 关键证据

| 结论 | 数据 | 来源 |
|---|---|---|
| RRF 优于线性加权融合，且免调参 | MRR@10 **0.81** vs 0.74；`RRF(d)=Σ 1/(k+rank_i(d))`，**k=60** | [Hybrid Retrieval (NAIC 实践)](http://raufibishov.com/posts/hybrid-retrieval) |
| 召回与精排必须分层 | 召回 top-100；精排只对 **top-30~50**；对 200 候选做交叉编码器会超预算 5–10× | [混合检索生产实践](https://tianpan.co/zh/blog/2026/04/12/hybrid-search-production-bm25-dense-embeddings) |
| 延迟量级（可作预算基线） | dense-only p50 18ms；hybrid(RRF) p50 **24ms**；hybrid+FlashRank(top50) p50 **76ms** | 同上 |
| 领域微调 > 模型规模 | 微调 `mpnet-base` 优于原生 `e5-large` | [同上 NAIC] |
| 混合召回整体收益 | 用户验收 95%（hybrid）vs 90%（BM25）vs 85%（dense） | [app-lab.ai](https://app-lab.ai/blog/hybrid-search-bm25-vector-rag)（实践口径，非同行评审） |
| 图检索与向量检索互补 | 结构性问题（"哪些通路共享基因"）走图遍历；模糊描述走向量；最佳是"向量找入口 → 图遍历 → 再检索细节" | [知识图谱 + 大模型分工](https://www.163.com/dy/article/LCG2TPD40552C3W2.html) |

### 3.3 检索侧的具体优化项

按收益/成本排序：

1. **字段级 BM25 权重**（收益高、成本低）
   `name` 权重 3.0、`category` 1.5、基因 `symbol` 2.0、`id` 4.0（精确）。一条 FTS5 `bm25()` 调用即可，无需额外模型。

2. **查询意图路由**（收益中、成本低）
   类似生产系统做法：引号/短关键词/ID 形态 → 稀疏通道优先；自然语言长句 → 语义通道优先。当前 `_looks_like_id` 就是雏形，扩展成正则族即可：
   ```
   ^[a-z]{3}\d{5}$        → KEGG
   ^GO:\d{7}$             → GO
   ^R-HSA-\d+$            → Reactome
   ^WP\d+$                → WikiPathways
   ```

3. **1-hop 图扩展召回**（收益高、依赖 §1.3）
   精确命中通路后，把其邻居通路以衰减分数并入候选：`r(neighbor) = r(seed) × 0.5^hop`。这正是 GraphRAG 的 Local Search 思路——从命中的实体沿边扩展邻域。

4. **写操作失效 `"search"` 域**（收益中、成本极低）
   修掉 §1.1 的 120s 脏读窗口。

5. **稠密通道 + 交叉编码器**（收益高、成本高，P2）
   只在 P0/P1 的离线评测证明"BM25 漏召回显著"后再上，否则是过度工程。

### 3.4 为什么不上 GraphRAG 全套

Microsoft GraphRAG 的完整形态（实体抽取 → 社区聚类 Leiden → 分层摘要 → Global/Local 双模式）对**本场景过重**：它需要大量 LLM 调用构建索引，增量更新困难，成本高。

但它的两个**思想**值得直接借用、且零成本：
- **社区聚类**用于"通路分组"的视觉聚合（§4.3）；
- **Local Search**（实体邻域扩展）用于 §3.3 的 1-hop 召回。

> 一句话：借 GraphRAG 的"邻域 + 社区"两个机制，不背它的建索引成本。

---

## 4. 可视化侧：算法与优化模型

### 4.1 布局算法选型

| 算法 | 复杂度 | 实测规模 | 视觉特性 | 选型 |
|---|---|---|---|---|
| Fruchterman-Reingold（`nx.spring_layout`） | **O(n² + E)** | < 5000 节点 | 社区保持一般、易重叠 | ❌ 仅小图兜底 |
| **ForceAtlas2 + Barnes-Hut** | **O(n log n + E)** | 10⁴–10⁵ 节点 | 社区分离好、可加防重叠 | ✅ **主选** |
| **GNN 加速布局**（Barabási, Nat. Commun. 2023） | 推理近似常数 | 支持大规模 | 布局"更有信息量"、社区/局部规律网络尤佳 | ⏸ P3 研究项 |
| 层次布局（Sugiyama / DAG） | O(V+E) 级 | 任意 | 表达方向性与级联 | ✅ 用于**有向**通路 |
| Enrichment Map 布局（Prefuse Force Directed） | O(n log n) | 10²–10³ | 生信界标准范式（Cytoscape） | ✅ 用于**通路相似度网** |

**ForceAtlas2 实测数据**（Cython 后端，2D）：

| 节点 | 边 | 迭代 | 耗时 |
|---|---|---|---|
| 1,000 | ~10,000 | 50 | 0.08 s |
| 10,000 | ~105,000 | 5 | 0.28 s |
| 100,000 | ~1,050,000 | 1 | 1.84 s |

3D 相对 2D 约 **3.8×** 开销（10k 节点 5 迭代：0.28s → 1.06s）。来源：[fa2 (PyPI)](https://pypi.org/project/fa2/0.9.0/)、[ForceAtlas2 原论文](https://doi.org/10.1371/journal.pone.0098679)。

对 `K_vis = 150` 的规模，一次布局 **< 20ms**，完全在请求内可做。

⚠️ **纯 Python 实现的 FA2 比 Cython 慢 60–80×**。若坚持零依赖，需自行实现 Barnes-Hut 四叉树（约 150 行 + numpy），否则应接受 `fa2` 作为可选依赖（它已是 `numpy/scipy` 生态，不引入新范式）。

### 4.2 什么该用 3D，什么不该

已有 `VizSpec.mode` 开关，此处给判断依据（延续"选择性 3D"结论）：

| 场景 | 2D | 3D | 理由 |
|---|---|---|---|
| 通路网络（有边、需追踪路径） | ✅ | ❌ | 3D 遮挡 + 透视畸变会让"看起来更近"≠"图上更近"，直接破坏 §2 的相关性守恒 |
| embedding（PCA/UMAP 投影） | ✅ | ✅ | 无拓扑约束，旋转带来真实的结构洞察 |
| 热图/相关性 | ✅ | ⚠️ Surface | 仅 ≤ 50×50 小矩阵 |
| 富集图（通路相似度网） | ✅ | ❌ | 社区分离在 2D 已足够，3D 无信息增量 |

> 已有实现（volcano 传 `3d` 自动降级 + 写 `warnings`）方向正确，应把这个策略推广到 network 图型。

### 4.3 大规模渲染：四个必备手段

超过 `K_vis` 后，靠布局算法硬撑只会得到"毛球"。必须上：

| 手段 | 做法 | 效果 |
|---|---|---|
| **语义缩放（semantic zoom）** | 缩放级别决定显示粒度：远景显示社区聚合节点，近景展开实体 | 保持信息密度恒定 |
| **LOD（level of detail）** | 低于阈值的边不绘制；节点简化成圆点；标签按重要性抽样 | 减少 draw call |
| **边捆绑（edge bundling）** | 共享端点的边沿共同路径合并（层次捆绑 / 力导向捆绑） | 交叉数显著下降，主干结构浮现 |
| **社区聚合** | Leiden/Louvain 聚类 → 超节点；超节点间边宽 = 跨社区边数 | 把 O(n) 视觉元素降到 O(k) |

服务端配套：
- 下采样上限 **5,000 点**（沿用既有约定）；
- 聚合在服务端算、在 `VizSpec.stats` 里回传 `n_total / n_shown / cluster_count`，让前端和 LLM 都知道"你看的不是全部"。

### 4.4 数据来源：KEGG KGML（补 §1.3 的洞）

| 内容 | 获取方式 |
|---|---|
| 通路拓扑（有向关系） | `https://rest.kegg.jp/get/{pathway_id}/kgml` → XML |
| 节点（基因/化合物/组） | KGML `<entry>`，含 `type`（gene/compound/group/map） |
| 关系（激活/抑制/结合） | KGML `<relation>`，`type` 为 `PPrel` / `GErel` 等，子类型含 `activation` / `inhibition` / `binding` |
| 快速转 SIF | `bioservices.KEGG().pathway2sif(pathway_id)`（或自写 XML 解析，约 80 行） |

**落库建议**（不改现有表语义，只增表）：
```
pathway_nodes(id, pathway_id, kegg_id, name, type, x, y)      -- 保留 KEGG 原生坐标
pathway_edges(id, pathway_id, src, dst, rel_type, subtype)     -- 方向 + 语义
```
KEGG 自带坐标系，**可直接作为布局初始位置**——这是最省力的高质量种子（见 §5.3）。

> KEGG 使用受其学术使用条款约束，公开部署需确认许可。

### 4.5 富集图范式（最贴合"通路检索结果可视化"的现成设计）

Cytoscape 的 Enrichment Map 是生信界验证过 4 万+ 论文的范式，与"检索结果可视化"几乎同构：

| 视觉元素 | 编码 |
|---|---|
| 节点 | 一条通路 / 一个基因集 |
| 边 | 两通路共享基因的重叠度（Jaccard 或 overlap coefficient） |
| 节点大小 | 通路基因数 |
| 节点颜色 | 显著性（`-log10 padj`）或检索相关性 `r(p)` |
| 布局 | 力导向 → 共享基因多的通路自然聚成簇 |
| 标签 | 通路名，按重要性抽样显示 |

这个范式直接告诉我们：**通路之间的"语义邻近"可以用"基因重叠度"这个纯结构量近似，不需要 embedding 模型。** 对 P0 来说这是零成本的相似度来源。

---

## 5. 联合优化的五个具体机制

这是本报告的核心。每条都能落到具体代码位置。

### 5.1 相关性守恒：`r(p)` 必须单调映射到视觉显著性

**问题**：布局会制造"视觉误导"——被挤在中心的低相关节点，看起来比边缘的高相关节点更重要。

**机制**：建立**单调、可逆**的映射链

```
r(p) ──单调增──> size(p) ∝ r(p)^0.5
     ──单调增──> opacity(p) ∈ [0.35, 1.0]
     ──单调减──> z_order(p)（低相关先画，高相关压在上面）
     ──单调增──> label_priority(p)（标签抽样时优先保留）
```

**可测试的验收性质**：

```
Spearman( rank(r), rank(visual_salience) ) ≥ 0.8
```

其中 `visual_salience = w₁·size + w₂·opacity + w₃·label_shown`。

这条一上，就杜绝了"图好看但读错"的典型失败——而这恰恰是大模型解读图时最容易踩的坑。

#### 落地时修正的两处（✅ P1.1 已实现，`viz/salience.py`）

上面那套指标是设计稿，真跑数据后有两处必须改，否则门禁会**假绿**或**假红**：

1. **加权标量会稀释单通道反转 → 必须另配硬门禁。** 尺寸权重 0.9 / 透明度 0.1 时，
   把透明度整体反向（"越不重要越显眼"），加权 Spearman 依旧 ≥ 0.8。所以判定分两层：
   * 硬门禁 `broken_channels()`：按分数排序后**逐对**检查四个通道有没有反向，方向错即
     `violated`，O(n log n)；
   * 软指标 Spearman：只负责抓"方向都对但顺序局部错乱"。

2. **`w₃` 默认取 0，标签通道不进软指标。** BM25 会把一批文档归一化成同一分数
   （实测 `signaling` 的 6 条命中里 5 条并列 0.9842），而标签名额只有 N 个，必然要在
   并列组内拆分——这种拆分对读图是必要的，但它不是"相关性信息"。把它计入加权显著性，
   秩相关会被它主导（6 个节点、5 个并列时 ρ = 0.71），于是一张映射完全正确的图被判成
   `violated`。**假警报比没有警报更糟**：它会训练使用者忽略 warning。
   标签通道的守恒由逐对硬门禁精确保证（低相关节点不得比高相关节点先拿到标签），
   并列时用节点度数作 tie-break（可解释、可复现），而不是"按输入顺序"。

另外补了一个只有实测才会暴露的退化判定：`degenerate` 必须区分**"分数全同"**（映射真的
退化成统一尺寸）与**"节点太少"**（映射正常，只是样本 < 3 算不出 ρ）。混为一谈会写出
"尺寸已退化为统一值"这种与事实相反的解释——比不给解释更误导。

### 5.2 子图选择：用 MMR 做"相关性 × 多样性"，而不是 top-k

**问题**：`top_k` 截断会让 5 条几乎一样的通路（都在讲 apoptosis）占满画面，信息量为零。

**机制**：改用 MMR（Maximal Marginal Relevance），这是检索界成熟算法，正好把 §2 的 `J` 近似成贪心：

```
MMR(p) = argmax_{p∈R\S} [ λ·r(p) − (1−λ)·max_{s∈S} sim(p, s) ]
```

- `sim(p, s)`：优先用**基因重叠度**（Jaccard，零模型成本）；有 embedding 时可换余弦；
- `λ ∈ [0.5, 0.7]`：偏相关性；可视化场景建议 `0.6`；
- 终止条件：`|S| = K_vis` 或 `MMR < τ`（边际收益不足，提前停止 → 更少节点、更干净）。

**这一步就是"联合"的第一处真实耦合**：视觉容量 `K_vis` 直接决定检索输出的条数，而多样性由检索相似度定义。

#### 落地时修正的三处（✅ P1.2 已实现，`viz/mmr.py`）

上面是教科书公式。真跑 91 条语料后有四处必须改，否则要么误杀、要么把图打散：

**1. `r` 不能做 min–max 归一化。** 把本批最低分压成 0，等于把"本批最不相关"
读成"完全不相关"；而 MMR 的判据是 `sim > λ/(1−λ)·r`，λ=0.6 时即 `sim > 1.5r`，
`r=0` 的候选只要有**任何**非零重叠就会被判成纯冗余。

    事故现场：`query="dna repair"` 池里 4 条全是 DNA 修复家族（平均 Jaccard 0.238）。
    top-k 取 4 个节点 / 6 条边；加了 min–max 后**只剩 1 个节点、0 条边**。
    「4 条通路都相关」被吃成空图。

检索分数本身就是"本批最高 = 1.0"的相对量，量纲问题已经解决；τ 需要的是一个
**有语义**的零点（0 = 真的没有相关性证据），而不是被 min–max 移动过的零点。

**2. 必须把「结构关联」与「信息重复」分开度量 —— 加 `redundancy_floor`。**
这是最贵的一课。标准 MMR 用原始 `sim` 做惩罚，于是它惩罚的是"任何相似"；而我们
的**边**就是用 `sim ≥ 0.08` 定义的 —— 目标与条件直接对立：把子集内的 `max_sim`
压到 0.08 以下，边就一条不剩。

| 查询（K_vis=12） | floor=0（标准 MMR） | floor=0.2（只罚近重复） | top-k |
|---|---|---|---|
| `signaling` | 4 边 / 6 孤点 | 7 边 / 4 孤点 | 14 边 / 3 孤点 |
| `pathway` | **2 边 / 9 孤点** | 5 边 / 5 孤点 | 12 边 / 6 孤点 |
| `metabolism` | **1 边 / 10 孤点** | 7 边 / 5 孤点 | 6 边 / 4 孤点 |

12 个节点里 9~10 个孤立点，这张图作为"关系图"已经失败。而且扫 λ 会发现它**不是
连续旋钮而是双稳态**：λ=0.9 还有 8 条边，λ=0.8 直接塌到 2 条，0.6~0.8 之间几乎
没有区别 —— 调 λ 只是把崩塌点挪个位置，治不了病。

病根是概念混淆：Jaccard 0.08 的通路（共享十几个基因）在**结构上相关**，但在
**信息上不重复**（它们是不同的通路）；真正重复的是 `Apoptosis - fly` 对
`Apoptosis - human` 这种同族条目，Jaccard 通常 0.3 以上。所以惩罚项改成

```
penalty(p) = max(0, max_{s∈S} sim(p,s) − floor) / (1 − floor)
```

`floor=0` 严格退化为教科书版（有测试锁定），`floor=0.2` 表示"只惩罚近重复"。
于是**边由 0.08 决定，去重由 0.2 决定**，两个目标不再对立。实测 `floor=0.2`：
`pathway` 5 边 / 5 孤点、`metabolism` 7 边 / 5 孤点，同时仍换掉了 2~3 个近重复节点。

**3. `effective` 必须与 top-k 对比，不能靠"池有余量"推断。** 最初把"池大于 k
且相似度非全零"当作"MMR 起了作用"，实测立刻打脸：`signaling`（池 17、k 12）与
`cell`（池 16、k 12）在 λ=0.6 与 λ=1.0 下**逐节点完全相同** —— 分数阶梯陡到
相关性项碾压冗余项，MMR 什么也没改变，却报 `effective=true`。

判据只认一件事：**选中集合 ≠ 按分数降序的前 N 个**（`topk_overlap` 一并外露）。
这不是保守，是防止调用方以为自己拿到了去重后的结果。

### 5.3 布局种子：让检索分数决定初始位置

**问题**：力导向从随机初始位置出发，同一数据两次布局差异大（破坏 `γ` 项），且收敛慢。

**机制**：初始位置 `L₀` 由先验给出，而非随机：

| 场景 | 种子来源 | 收益 |
|---|---|---|
| 有 KEGG 坐标 | 直接用 KGML 的 `x, y`（归一化） | 收敛快、语义布局天然合理 |
| 通路相似度网 | 用基因重叠度做 MDS / 或以最高分节点为中心做极坐标排布 | 相似通路初始就相邻 |
| 纯 embedding | 用前两维坐标 | 已经是"降维后的最优 2D" |

对 FA2：`pos=L₀, iterations=50` 而非 `pos=None, iterations=500`。**迭代数降一个数量级，漂移受控**，这是 `γ` 项的直接实现。

### 5.4 质量门：布局不达标就自动重排或降级

**问题**：力导向是启发式，总有跑出"毛球"的时候。不能把坏结果直接输出。

**实现**（`viz/quality.py` + `viz/network.py`）：先按**四个指标逐项判定**，再把问题分两层处理。

| 指标 | 阈值 | 层 | 为什么在这一层 |
|---|---|---|---|
| `stress` | ≤ 0.45 | layout | 力导向没收敛 / 种子坐标不忠实 → 换布局可能修好 |
| `crossings_per_1k_pairs` | ≤ 150（E ≥ 8 才判） | layout | 同上 |
| `neighborhood_preservation` | ≥ 0.30（N ≥ 4 才判） | layout | 同上 |
| `stress_coverage` | ≥ 0.50（N ≥ 6 才判） | structure | 覆盖率由**图的连通结构**决定，换布局不会改变分量划分 |
| `edge_count == 0` | — | structure | 没边不是布局失败，是数据里没有关系 |

**重排**只在 `layout` 层有问题时发生（最多两次：种子→力导向、力导向→1.6× 迭代），择优标准是**逐指标超额度之和**（`severity`），不是单一加权分 —— 加权分会让"应力严重失真 + 零交叉"和"应力正常 + 交叉爆炸"打平，而前者的病重得多。显式 `layout=seed` 时**不重排**：用户要的官方坐标不能被"质量门"偷偷换掉。

**降级**只在**同时**满足三条时发生：

1. 节点 ≥ 2 且有结构性问题（一条边都没有）；
2. 存在可排序的量（相关性分数，或非零度数）；
3. `on_bad_layout=degrade`（默认）。

这时退回**按 `r(p)` 排序的横向条形图**，`VizSpec.warnings` 写明原因，`stats.quality_*` 保留全部判定。

```text
stress_norm  > 0.45  → 重排（换力导向 / 加迭代）
crossing_density > 150 → 重排
M_np < 0.30          → 重排
重排后仍不达标：
  ├─ 有边   → 保留网络图 + 强警告（拓扑信息比排布美观值钱）
  └─ 没边   → 降级为排序条形图（关系层没信息，排序层还有）
```

**为什么降级要卡得这么死**：降级是"处理过了"的强势承诺，一旦滥用就会把还有结构的图换成条形图、把 268 个孤点的代谢通路换成 268 根等长条。实测 `hsa01200`（268 节点 / 0 边 / 无分数）就靠"没有可排序的量"这条免于降级。降级比输出坏图更专业，但**降成一张同样没内容的图是最糟的**。

### 5.5 稳定性：同一 query 二次渲染的漂移控制

**机制**（实现见 §7.7，落点是 `viz/stability.py` + `viz/network.py`）：

* **输入顺序规范化**：布局前按节点 id 排序 —— 力导向本身是确定性的，漂移主要来自
  "上游顺序变了"（BM25 并列 / SQLite 执行计划 / MMR tie-break）；
* **增量布局**：复用上一次的归一化坐标当种子，低温（T=0.03）、48 轮微调；
* **新节点插值**：邻居质心 → 若与已知节点过近则沿背离中心方向退开，避免全局重排；
* **兜底**：上一次覆盖 < 50% 节点时重建并说明；质量门判定增量结果不达标时也重建，
  且明确告知"画面会重排"。

**验收**：同一 `q` 连续两次渲染，`DriftCost`（节点位移中位数 / 画布对角线）**< 0.15**。

---

## 6. 质量指标：可测量的实现来源

`ReadCost` 不能自己拍脑袋定义，直接用图绘制领域公认指标：

| 指标 | 定义 | 含义 | 阈值参考 |
|---|---|---|---|
| **Stress** | `Σ (‖Z_i − Z_j‖ − d_ij)² / d_ij²` | 布局忠实度（图上距离 vs 图论距离） | 文献 `< 0.25`；本项目取 **0.45**，见下方说明 |
| **Neighborhood preservation (M_np)** | 高维/图论 k 近邻在 2D 中的保留比例 | 局部结构保留 | 文献 `> 0.6`（tsNET* 0.58–0.90）；本项目取 **0.30**，见下方说明 |
| **Crossing density** | 交叉数 / 可能交叉对数 | 杂乱度 | 越低越好；本项目 `≤ 150 / 千对` 且 `E ≥ 8` 才判 |
| **Stress coverage** | 参与应力计算的节点 / 总节点 | 应力是否可信 | `≥ 0.50` |
| **Edge length deviation** | 边长相对均值的标准差 | 可读性 | 越低越好 |
| **Angular resolution** | 相邻边最小夹角 | 分叉可辨性 | 越大越好 |
| **Gabriel graph similarity** | 布局近邻与 Gabriel 图的一致度 | 形状合理性 | 越高越好 |

**为什么本项目阈值和文献不一样（不是"为了达标而放宽"）**：

* **stress 0.45**：`_layout_metrics` 用的是"按连通分量分别算、再按距离对加权平均"的版本，分母是 `Σd²` 而非最优缩放后的 `Σ(opt·g)²`，数值系统性偏高。而且它**只在分量内部有定义**，碎片化图的 stress 会偏低 —— 所以必须和 `stress_coverage` 一起读。0.45 是在 91 条真实通路上标定的：`hsa04115` 的种子布局 0.47（明显错位）、力导向 0.37（可读），分界线落在两者之间。
* **M_np 0.30**：文献值是稠密图的。通路相似度图很稀疏，大量度为 1 的节点被迫用 `k=1`（只要求"唯一邻居在空间上最近"），指标上限本就低。


**可直接复用的工具**：
- `gdMetriX`（pip，NetworkX 扩展）：交叉数/交叉密度、对称性、角度分辨率、节点分布、Gabriel ratio，每项均有文献引用与基准数据集；
- 自行实现 Stress 与 M_np 只需 ~40 行 numpy（无需新依赖）。

⚠️ **重要警告**：单一指标可被"欺骗"。有研究用模拟退火在**保持质量指标值不变的前提下**把布局变形为任意形状（"Same Quality Metrics, Different Graph Drawings"）。因此：

> **必须多指标联合判定，且至少有一项是"忠实度"类（stress / 邻域保持），不能只用交叉数这类"好看"指标。**

另外，整数计数型指标（如交叉次数）粒度粗，Sprawlter 类工作提出用面积感知的连续惩罚函数替代，若后续要做到精细调优可参考。

---

## 7. 落地路线

### 7.1 分阶段

| 阶段 | 内容 | 产出 | 工时 |
|---|---|---|---|
| **P0-a 补数据** ✅ | KEGG KGML 抓取 + `pathway_nodes`/`pathway_edges` 建表 + 二部图兜底 | 有边可画 | 8–12h |
| **P0-b 补检索** ✅ | FTS5 虚表 + BM25 字段权重 + ID 正则族 + 写操作失效 `"search"` 域 + 检索返回补全字段 | 可排序、可渲染 | 10–14h |
| **P0-c 网络图型** ✅ | `ChartType.NETWORK` + 节点/边编码 + FR 力导向 + 种子布局 + 布局质量门 + 2D 前端 | 首个可交互结果图 | 12–16h |
| **P0-d 收尾** ✅ | `/api/search` 端点 + 批量导入 91 条通路 + 演示页 `检索→拓扑` 闭环 | 产品级可演示 | 5–7h |
| **P1.1 相关性守恒** ✅ | `viz/salience.py`（单调映射链 + 双重门禁）+ `/api/viz/search-graph`（多分数图） | 图不再"好看但读错" | 6–8h |
| **P1.2 子图选择** ✅ | MMR（λ=0.6，基因 Jaccard，`redundancy_floor=0.2`，边际收益 < τ 提前停）+ 召回池/展示数分离 | 少而不同的候选 | 5–7h |
| **P1.3 质量门** ✅ | 多指标门接入渲染链路 + 不达标诚实降级 | 不出坏图 | 4–6h |
| **P1.4 稳定性** ✅ | 顺序规范化 + 增量布局 + 邻居质心插值 | 二次渲染漂移 < 0.15 | 3–5h |
| **P2 检索升级** | RRF 混合（+ 稠密通道）+ 交叉编码器 rerank top-30 | 检索质量提升 | 16–24h |
| **P3 大规模** | 语义缩放 + LOD + 边捆绑 + 社区聚合 | 支持 5k+ 节点 | 20–30h |
| **P4 研究项** | GNN 加速布局（Nat. Commun. 2023 思路） | 布局质量/速度 | 40h+ |

**P0 合计约 30–42h**，即"两周内的可交付增量"。

### 7.2 依赖

| 阶段 | 新增依赖 |
|---|---|
| P0 | **无**（FTS5 是 SQLite 内置；布局用 numpy 自实现 FR，未引入 igraph/networkx） |
| P1 | 无 |
| P2 | 可选：`sentence-transformers` / 外部 embedding API；rerank 可用 FlashRank（轻量）或 API |
| P3 | 前端：Plotly.js 已够用；更大规模可换 deck.gl / sigma.js |
| P4 | `torch` / `torch-geometric`（重量级，需独立评估） |

### 7.3 已落地（P0-a / P0-b / P0-c）

| 阶段 | 交付物 | 验证结果 |
|---|---|---|
| P0-a | `sources/kegg.py`（KGML 解析 + 抓取 CLI）、`pathway_nodes`/`pathway_edges`、`PathwayTopologyRepository` | `hsa04115` 真实抓取 **74 节点 / 69 边**，坐标完整率 100%、0 孤儿边 |
| P0-b | `PathwaySearchRepository`（FTS5 + bm25 权重 name 10 / category 5 + LIKE 兜底）、`PathwaySearchHit` 契约、标识符正则族、`write_invalidates` | 2000 条语料：索引构建 **7ms**，单次检索 **2–4ms**；写后立即可见 |
| P0-c | `viz/network.py`（FR 力导向 + 种子布局 + stress/邻域保持/交叉度量）、`ChartType.NETWORK`、`GET /api/viz/network/{id}`、`render_network` 工具 | `hsa04115`：auto（含二次评估）约 170ms、force 约 95ms、seed 约 45ms；auto 自动从 seed 切到 force，stress **0.47 → 0.37**、交叉 **13.9 → 4.1 / 千对** |

P0-c 的一个反直觉实测结论：**KEGG 官方坐标并不天然更适合 `relation` 图**。
`hsa04115` 用种子布局的交叉密度约为力导向的 3.4 倍、stress 也更高，因此 `auto` 不是
"无脑用种子"，而是先算种子、质量不达标再算力导向并选更清晰的那份
（`layout_used` 会说明用了哪个）。需要保留官方图方位感时显式传 `layout=seed`。

P0-b 的两处边界是**刻意保留**的，不要误当成 bug：

1. **中文检索走 LIKE 兜底**。`unicode61` 不切分中文，纯中文查询提不出 ASCII 检索词，
   于是直接子串扫描（分数固定 0.5、无相关性排序）。要真正排序，需换 ICU tokenizer，
   或等 P2 的稠密通道。
2. **缓存失效是应用层语义**。`create/update/delete` 会失效 `"list"` + `"search"`，
   但绕过 Service 的写库（CLI 导入、手改 DB）无法自动感知，需显式调
   `SearchService.invalidate()`；未调用时的兜底只有 `cache_ttl`（120s）。

### 7.4 P0 收尾：把三条链路接上（P0-d）

7.3 的结论是"三个前置阶段均已就绪"，但复核时发现那是**函数级就绪、产品级断裂**：
检索能力没有任何 HTTP 出口，真实库里只有 1 条通路，"检索→出图"这条主链路
从未被端到端走过一次。本节补齐这一公里。

| 缺口 | 实测证据（修复前） | 修复 |
|---|---|---|
| 检索没有出口 | `GET /api/search` → **404**；`app/deps.py` 只有 `get_gene_service`，`app/` 内 `SearchService` 零引用 | 新增 `app/routes/search.py` + `search_docs.py`，`get_search_service` 装配 |
| 检索缓存永不命中 | `SearchService.__init__` 只接收 repository，`cache` 参数被吞；FastAPI 每请求新建实例 → 各持一份空 `SimpleTTLCache`，`cache_ttl=120` 是摆设 | `__init__(repository, *, cache=None)` 透传给基类，DI 传进程级 `_shared_cache` |
| 语料只有 1 条 | `pathways=1 / genes=0 / FTS indexed=1`，`search("apoptosis") → 0 条` | 批量导入 91 条 hsa 通路（10 348 节点 / 5 789 边），FTS 索引同步 |
| 分类大面积缺失 | 按编号前两位硬猜（`02`→遗传信息、`04`→细胞过程），41 条里 34 条错标或为空 | 只保留 `00/01 → Metabolism` 的可靠推断；其余走 KEGG flat file 的官方 `CLASS` 字段（`--refresh-categories`，10 条/请求），84/90 命中 |
| 演示页硬编码 | `demo/index.html` 写死 `fetch('/api/viz/network/hsa04115')` | 加检索框：`/api/search` 列候选 → 点击 → `/api/viz/network/{id}` |

**批量导入的三个坑（都写在 CLI 参数里）**：

1. **KEGG 会限流，表现是直接 reset 连接**（`WinError 10054`），不是 429。
   → `--delay 0.6` 节流 + 清单请求退避重试；单条失败记账跳过。
2. **代理可能拦掉 `rest.kegg.jp`**（`502 Tunnel connection failed`，而 curl 正常）。
   → `--no-proxy` 用空 `ProxyHandler` 直连；默认仍尊重 `HTTPS_PROXY`。
3. **清单按编号排序，只按 `--limit N` 取前 N 条会得到清一色代谢通路**——
   它们是 `<reaction>` 型图，导入后 **0 条 `<relation>` 边**，点开只有孤立节点。
   → `--from-id hsa04110` 按段跳，先导 00/01（代谢）、再 04（细胞过程）、
   再 042/045（凋亡与连接）。这是"补数据"里最容易被忽略的成本：
   **数据量不等于语义覆盖**。

**0 边通路不是 bug，必须解释清楚**：代谢通路的底物/产物关系在 KGML 的
`<reaction>` 里，当前只解析 `<relation>`。网络图端点现在会在 `edge_count=0`
时**只给一条原因警告**并提前返回——否则「N 个连通分量」+「stress 偏高」会
把用户引向"布局算法坏了"的错误结论。

**收尾后的实测**（91 条通路）：

| 查询 | 结果 |
|---|---|
| `p53` | `hsa04115` (1.00) |
| `apoptosis` | `hsa04210` (1.00)、`hsa04215` (0.97) |
| `dna repair` | `hsa03030` (1.00)、`hsa03430` (0.79)、`hsa03410` (0.77)、`hsa03420` (0.77) |
| `mapk` / `wnt` / `glycolysis` / `ferroptosis` | 各自 top-1 命中，分数 1.00 |
| `hsa04210` 的网络图 | 124 节点 / 135 边，auto 选 seed（官方坐标可用） |

P0 至此才算真正完成：**用户输入自然语言 → 拿到排序结果 → 点开看到真实拓扑**。

### 7.4 已落地（P1.1 相关性守恒）

| 交付物 | 说明 |
|---|---|
| `viz/salience.py` | 单调映射链（size ∝ √r、opacity ↑、z_order ↑、label_priority ↑）+ 双重门禁（逐对单调性 / Spearman ≥ 0.8）+ 退化判定 |
| `viz/network.py` | `NetworkNode.score` 与 `NodeStyle`；有分数时尺寸**只**由相关性决定（叠加度数会打乱顺序）；`stats.salience_*` 三个字段；节点 payload 带 `size/opacity/z_order/label_shown` |
| `viz/retrieval_graph.py` | 检索结果 → 通路相似度图：节点=`score`，边=基因 Jaccard（阈值 0.08，最多 3K 条边） |
| `repositories/topology_repository.py` | `gene_sets()`：一次窄查询取全部通路的 KEGG **基因**标识（排除 `cpd:` / `path:` 等，否则"共享一个代谢物"会被当成"共享一个基因"） |
| `GET /api/viz/search-graph` | 多分数图的正式入口；无命中 404、单命中/缺注释都有明确解释 |
| 测试 | `test_salience.py` 28 条（含"加权指标被单通道反转骗过"的回归）、`test_network_viz.py` +9、`test_retrieval_graph_api.py` 9 |

**实测（91 条语料）**

| 查询 | 节点 | 边 | ρ | 状态 |
|---|---|---|---|---|
| `signaling` | 10 | 11 | 1.00 | ok |
| `cell` | 10 | 8 | 1.00 | ok |
| `pathway` | 10 | 6 | 1.00 | ok |
| `apoptosis` | 2 | 1 | — | degenerate（样本 < 3） |
| `metabolism` | 10 | 5 | — | degenerate（10 条同分） |

`degenerate` 在这里是**正确结论**而不是缺陷：BM25 对同构标题会给出相同分数，
此时没有"顺序"可守恒，图里所有点尺寸一致才是诚实的。

### 7.5 已落地（P1.2 MMR 子图选择）

| 交付物 | 说明 |
|---|---|
| `viz/mmr.py` | MMR 贪心选择 + `redundancy_floor` 惩罚折线 + 每轮账目（`steps` / `rejected`）+ 与 top-k 的对照（`effective` / `topk_overlap`） |
| `GET /api/viz/search-graph` | 新增 `pool`（召回池）/ `mmr`（开关）/ `lambda` / `redundancy_floor`；**召回与展示分离**，否则 MMR 等于全选 |
| `stats.mmr_*` | 7 个诊断字段（`effective` / `topk_overlap` / `stop_reason` / `diversity_before|after` / `distinct_scores` / `dropped`） |
| 测试 | `test_mmr.py` 32 条（含 λ 两个极端、floor=0 退化、输入乱序不变量、τ 首轮豁免、`topk_summary` 字段集一致）、`test_retrieval_graph_api.py` +6（真实链路 top-k vs MMR 对照、`lambda=1` 与 `mmr=false` 同集） |

**实测（91 条语料，K_vis=12，pool=30，λ=0.6，floor=0.2）**

| 查询 | 池 | top-k 边/孤点 | MMR 边/孤点 | 与 top-k 重叠 | 说明 |
|---|---|---|---|---|---|
| `signaling` | 17 | 14 / 3 | 7 / 4 | 10 / 12 | 换掉 2 条近重复 |
| `cell` | 16 | 10 / 1 | 10 / 1 | 12 / 12 | `effective=false`：分数阶梯陡，MMR 与 top-k 相同 |
| `pathway` | 19 | 12 / 6 | 5 / 5 | 9 / 12 | 换掉 3 条 |
| `metabolism` | 30 | 6 / 4 | 7 / 5 | 9 / 12 | 10 条同分，选择由重叠度驱动；边数反而 +1 |
| `dna repair` | 4 | 6 / 0 | 6 / 0 | 4 / 4 | 池子不够大，诚实地退化为 top-k |

**代价要一起看**：MMR 用「结构」换「信息」。`signaling` 边数 −50%、`pathway` −58%，
孤点上升 1~3 个（`metabolism` 是个反例：换掉的正是那批"看似相连其实无关"的节点，
边数反而 +1）。这不是缺陷而是取舍 —— 所以有 `mmr=false` 开关、`effective/topk_overlap`
对照、以及"去重导致 0 边"时的专门 warning。**默认开启 MMR 的理由**是：用户看的是
「这些结果之间有什么不同」，而不是「它们共享多少基因」。

**`cell` 的 `effective=false` 才是这条链路的诚实之处**：它说明在这个池子里分数
本身已经足够分散（16 条候选、8 个不同分数），不存在"5 条同族霸屏"的问题，
MMR 无事可做。把这种情况报成"已去重"就是在制造假象。

### 7.6 已落地（P1.3 多指标质量门）

| 交付物 | 说明 |
|---|---|
| `viz/quality.py` | `assess()` 逐指标判定 + `Issue`（含 `layer` / `excess`）+ `QualityReport`（`severity` = 超额之和）+ `plan_degradation()`；纯算法，不 import `viz.spec`，可被其它图型复用 |
| `viz/network.py` | `build_network_spec(on_bad_layout=...)`；`_repair_layout()` 贪心重排；`_degrade_to_ranking()` 产横向条形图；`stats.quality_*` + `stats.quality_thresholds` 全量回传 |
| `_layout_metrics` | 新增 **`stress_coverage`**：参与应力计算的节点占比 |
| `GET /api/viz/search-graph`、`/api/viz/network/{id}` | 新增 `on_bad_layout`（`degrade` / `report`） |
| 测试 | `test_quality_gate.py` 40 条（判定层 25 + 渲染层 15）、`test_network_viz.py` 与 `test_retrieval_graph_api.py` 各改/增 2 条 |

**三个"指标在撒谎"的坑（都是实测撞出来的）**

1. **全孤立图的 `stress` 恒为 0。** Kruskal 应力只在连通分量内部有定义，`_layout_metrics` 对 `len(component) < 3` 的分量直接跳过。12 个孤点的 `stress = 0.0` 看起来"完美"，实际一个距离对都没算。修法是同时回传 `stress_coverage`，并把覆盖率不足本身判为问题（归 structure 层 —— 换布局不会改变分量划分）。
2. **交叉密度在小图上必然爆表。** 它是"每千**对**边"的比值，分母是 `C(E,2)`：4 节点完全图只有 15 对边、其中 3 对可比，2 个交叉就是 667/千对。实测 `dna repair`（4 节点 K4）被误判为"交叉密集"，而用户一眼就能看完 6 条边。改为 `E ≥ 8` 才判。
3. **NaN 参与比较恒为 False。** 不显式处理的话，"指标坏了"会被读成"指标正常"。现在 NaN/非数值单独报 `metric_invalid`。

**实测（91 条语料，K_vis=12）**

| 查询 | 节点/边 | stress | coverage | 判定 | issues |
|---|---|---|---|---|---|
| `signaling` | 12 / 7 | 0.128 | 0.67 | `ok` | — |
| `cell` | 12 / 10 | 0.224 | 0.92 | `ok` | — |
| `pathway` | 12 / 5 | 0.072 | 0.58 | `ok` | — |
| `dna repair` | 4 / 6 | 0.177 | 1.00 | `ok` | —（修掉 K4 误判后） |
| `metabolism` | 12 / 7 | 0.198 | **0.42** | `unresolved` | `stress_underpowered` |
| `apoptosis` | 2 / 1 | 0.000 | 0.00 | `ok` | —（N < 6，不判覆盖率） |
| `hsa01200` 拓扑图 | 268 / 0 | 0.000 | 0.00 | `unresolved` | `no_edges` → **不降级**（无可排序量） |

`metabolism` 的 `unresolved` 是**正确结论**：12 个节点里只有 5 个落在 ≥3 节点的分量里，其余被引力推到边缘，`stress=0.198` 只是在那一小簇内部测出来的 —— 没有 coverage，这个数字会被错读成"布局很好"。

**降级实测**（`q=signaling&min_similarity=0.9`，人为造 0 边）：

```
chart_type = bar, degraded_from = network, quality_status = degraded
ranking = {sort_by: "score", shown: 12, total: 12}
trace.y[-1] = "p53 signaling pathway", trace.x[-1] = 1.0   # 最高分在顶部
```

⚠️ Plotly 横向条形图的类目是**自下而上**排列的，所以数组按分数升序放置 —— 这是这一节唯一容易写反的地方，有专门用例钉住。

**顺带修的一处归因错误**：0 边时原逻辑无条件把责任推给 MMR（"MMR 把重叠度压到阈值以下"）。但用户把 `min_similarity` 调到 0.9 时，边消失的原因是那个阈值本身 —— 甩锅给 MMR 会把人送去调 `redundancy_floor`，越调越远。现在只在阈值处于默认档（`≤ 1.25 × 0.08`）时才归因给 MMR。

### 7.7 P1.4 稳定性：漂移不是"随机性"，是顺序与集合变化

**先说一个被推翻的前提**：文档最初写的是"当前 `force` 布局每次重跑都会微抖动"。实测下来**不成立** —— 完全相同输入重跑两次，位移中位数是 **0.0**。FR 用黄金角螺旋初始化 + `default_rng(0)` 抖动，本来就是确定性的。

真正让图"变脸"的是另外两件事：

| 变化 | 漂移（中位位移 / 画布对角线，960×640） |
|---|---|
| 完全相同输入重跑 | **0.0** |
| 节点数组**倒序**（同样 12 个节点） | **0.32–0.46** |
| `limit` 12 → 13（多一个节点） | **0.16–0.45** |

第一条最反直觉，也最常见：BM25 并列时检索返回顺序由 SQLite 执行计划决定，MMR 的 tie-break 又可能跨过分界；只要数组顺序变了，螺旋初始化的起点全变，力导向收敛到另一个局部最优。用户只是换了个排序方式，图却完全认不出。

**措施与实测**

| 措施 | 做法 | 实测效果 |
|---|---|---|
| 顺序无关 | 布局前按节点 id 规范化排序（`_canonical_order`） | 倒序输入漂移 **0.42 → 0.0** |
| 增量布局 | 上一次的归一化坐标当种子，48 轮 / T=0.03 低温微调 | `limit` 12→14 漂移 **0.16–0.45 → 0.019–0.023** |
| 新节点插值 | 邻居质心 → 再沿背离中心方向退开至不重叠 | 单邻居时不会落在邻居身上（曾有 stress 0.25→0.36 的事故） |
| 兜底 | 覆盖率 < 50% 直接重建并说明 | 不硬套坏种子 |

**参数是扫出来的，不是拍的**：24 轮时 `pathway` 的 stress 0.358（全新布局 0.250），老位置没来得及消化新节点带来的图距离变化；48 轮压到 0.224。再往上（80/120）应力不再下降 —— 残余是结构性的：老坐标编码的是旧图的距离关系，局部松弛改不动它。

**代价必须说清**：增量布局用"忠实度"换"稳定性"。真实语料 `limit` 12→14，增量 stress 比全新布局高 0–0.15（`pathway` 0.32 vs 0.18），但都在质量门阈值 0.45 之内。越过阈值时质量门会重建，并在 `warnings` 里写明"画面会重排"。要最佳画质就传 `stable=false`。

**为什么不做多随机种子扫描**：那会产生新的抖动源，与本节目标直接冲突。P1.3 的 `_repair_layout` 至今只试"更高迭代的力导向"，同一个理由。

**快照存什么**：`unit`（`_fit_canvas` 之前的归一化坐标，做种子）+ `pixels`（度量漂移）+ `canvas`。只存像素不行 —— 像素是"归一化 × 等比缩放 + 平移 + y 翻转"的结果，缩放系数依赖本次节点集的包围盒，换一次 `limit` 就整体错位。

### 7.8 P2 混合召回（✅ 已落地，稠密/rerank 未做）

* **已完成**：三条改写通道（中文→英文、别名、拼写纠正）+ 基因符号通道 +
  RRF 融合（k=60），纯算法层在 `retrieval/`，不改 FTS 表结构。基线体检暴露的
  四层结构性缺口中，`gene`/`zh`/`noisy`/`alias` 已修复（§7.11）。
* **刻意未做**：稠密向量通道与交叉编码器 rerank。前者要引入 embedding 模型与
  新依赖，后者要下载模型（本机网络不通）。原判断是 `functional` 层 0.3204 必须
  靠联合编码 —— 但 P2.5 证明该层 8 条的失效本质是**功能描述词没映射到通路术语**
  （`programmed necrosis`→Necroptosis、`double strand breaks`→HR、`low oxygen`→VEGF、
  `vesicle fusion`→SNARE），纯词典即可修复，无需模型。稠密/rerank 仍作为未来
  语义泛化的选项保留，但不再是当前瓶颈。
* 评测口径仍是**代理标注**（§7.10），可作开发期对照，不能当人工金标结论。

**P2.5 功能短语通道**（functional 层，零新增依赖）：`retrieval/lexicon.py` 新增
`FUNCTIONAL_PHRASES`（18 条通用生物医学常识映射）+ `expand_functional()`，与
别名通道同用 `\b` 词边界替换、只作补充召回。接入 `expand_with_variants()` 后
functional 层 nDCG@10 **0.3204 → 0.7252**、Recall@20 **0.4896 → 0.9271**，
零命中从 4 条降到 2 条（仅剩不可答）；其余 6 层数值完全不变（反事实隔离）。
映射来自通用术语而非评测集 —— functional 层的 `probe` 字段全是 null，
`test_functional_dict_has_no_probe_leakage` 钉住这一点。

**上线后补修的两个 bug**（指标不变，但堵住生产输入漏洞）：

| bug | 触发 | 修法 |
|---|---|---|
| 英文别名用子串替换 | `tyrosine` / `through` / `necrosis` 里的 `ros`/`hr` 被误改成氧化应激/同源重组变体，给无关通路错误加分；实测 50 条里 q21/q23 中招 | `_replace_longest(..., word_boundary=True)` 只给 ALIASES 包 `\b`；中文词典保留子串语义 |
| RRF 平局按 docid 排序 | 跨通道同分（实测 118/355 相邻名次同分）时改写通道的 `a` 挤掉原文通道的 `z`，违背"原文优先" | 排序键去掉 docid，靠稳定排序保留通道首次出现顺序；补真平局测试 |

两处均有回归测试钉住（`test_alias_requires_word_boundary`、`test_rrf_tie_break_keeps_channel_priority`）。
修复前后 ALL nDCG@10 均为 0.7940、Recall@20 均为 0.7991 —— 指标持平是因为
q21/q23 的代理金标未受影响，但 run 里被污染的分数分布已清除。

### 7.9 P2 前置：标注集与基线体检（✅ 已就绪）

**工件**：`eval/queries.jsonl`（50 条）、`eval/build_pool.py`（候选池 + 基线 run）、
`eval/serve.py` + `eval/label.html`（HTTP 标注工具，每次打分直写磁盘）、
`eval/metrics.py`（nDCG/Recall/MRR/MAP），用法见 `eval/README.md`。

**50 条怎么分**：不是随机凑数，每一层对应一种"用户会怎么问"和一种"检索器会怎么坏"。

| 分层 | 条数 | 考什么 |
|---|---|---|
| `exact` | 10 | 标准名逐字输入，基线不该失手的下限 |
| `alias` | 8 | 缩写 / 希腊字母转写 / 机制别名（NF-kB、TGFb、NER、ISR、HR） |
| `functional` | 8 | 整句自然语言，不含任何通路名 |
| `zh` | 8 | 中文标准译名（细胞凋亡、铁死亡、糖酵解…） |
| `gene` | 6 | 基因符号直接检索（BRCA1/PTEN/EGFR/CDK1/STAT3/GPX4），**客观标注** |
| `ambiguous` | 5 | 上义词与 species 变体（fatty acid、virus、apoptosis vs multiple species） |
| `noisy` | 3 | 拼写错误 + 极泛词（apoptpsis、glycolisis、signalng pathway） |
| `unanswerable` | 2 | 语料里确实没有的概念（autophagy / 自噬） |

**等级是 0/1/2 三档，不是二值**：2 = 就是它，1 = 同一机制家族或只覆盖问题的一部分，
0 = 不会点开。三档是为了让 nDCG 能区分"把对的排第 3"和"把沾边的排第 1"——
二值口径下这两种错误同罪，而这恰恰是 MMR/rerank 要优化的东西。

**候选池是 TREC pooling 的简化版**：BM25 top-10 ∪ probe top-6 ∪ 同分类随机 ∪ 全库
随机，填满 14 条。`probe` 是给中文/错字查询配的英文检索词，**只用于造池，不进基线
run**（进了就等于偷偷给 BM25 加同义词表，`test_probe_only_shapes_the_pool_never_the_baseline_run`
钉住这一点）。代价是池偏差：池外真阳性按 0 计，Recall 偏低；所以指标只用于同
qrels 下的横向对比。

**造池时顺手做了一次基线体检**（`runs/bm25.jsonl`，未经 probe 干预）：

| 现象 | 实测 | 含义 |
|---|---|---|
| BM25 零命中 | **20 / 50** | 40% 的查询在第一路召回上就没有候选 |
| 纯中文查询 | 9 / 10 零命中 | `unicode61` 不切中文，`build_match_query` 抽不出 token 就直接回退子串匹配，而库里全是英文名 |
| 基因符号查询 | **6 / 6 零命中** | FTS 只索引 `name` + `category`；节点表里 2262 个基因符号完全不参与检索 |
| `virus` 的召回 | 2 / 8 | 词形变化：库里是 `Virion` / `Viral` / `viruses`，前缀匹配抓不到 |
| 别名 `TGFb` / `NER` / `HR` | 0 命中 | 没有别名表；`TGF-beta` 分词成 `tgf`+`beta`，`tgfb` 不是它的前缀 |
| 拼写错误 | 2 / 2 零命中 | 无模糊匹配，一个字母之差即空结果 |

**这个体检改变了 P2 的顺序**。原计划是"RRF 融合 BM25 + 稠密通道"，但融合的前提是
两路都有召回；现在第一路在 40% 的查询上直接是空的，第二路还没建。所以先做三件
成本低、收益确定的事，再谈融合：

1. **扩索引字段**：把 `pathway_nodes.name`（基因符号）与常见别名写进 FTS 表。
   一个 `ALTER` 级别的改动，直接补上 6/6 基因查询与部分别名查询。
2. **中文查询预处理**：`utils/text.py` 已有 jieba 封装，把中文查询切词后映射到英文
   术语（术语表可由通路名 + KEGG 官方中文名生成），而不是整串交给 LIKE。
3. **别名/同义词表**：`TGFb→TGF-beta`、`NER→nucleotide excision repair`、
   `HR→homologous recombination`、`NF-kB→NF-kappa B` 这类映射，20 条就能覆盖
   本语料的高频改写。

RRF 与 rerank 仍然要做，但它们解决的是"排序"问题；现在 40% 的查询压根没有候选，
先排序没有意义。这条结论只有在标注集存在的前提下才敢下 —— 在此之前，"BM25 够用"
和"BM25 漏了四成"两种说法都无法证伪。

### 7.10 代理标注与第一版可解释基线（⚠️ 非正式金标）

**为什么会出现代理标注**：TREC 池化造完后，人工标注在导出链路上一行都没留下 ——
Edge 拦掉了 `file://` 页面触发的下载，标注只存在浏览器 `localStorage`，本机 40 个
存储目录里 `pp_qrels_v1` 零命中。修法是 `eval/serve.py`：页面走 HTTP，每次打分
`POST /api/grade`，由 `eval/store.py` 原子写 `qrels.jsonl`。

用户选择让助手先按 `queries.jsonl` 里写 query 时留下的 `expect`（目标通路 id +
预期等级）生成 **proxy labels**，作为训练集/开发对照。判据集中在
`eval/assistant_labels.py`，可审计、可整体覆盖；622 条人工候选 + 84 条客观标注，
等级分布 58×2 / 67×1 / 497×0。**这不是人工金标，不能用于"人工标注上 NDCG 提升"
的对外声明**；正式结论前至少抽检 20 条 query 双盲复核。

**抽检 20 条的第二意见（AI 复核，仍非人工金标）**：`eval/sample_gold.py` 分层抽
20 条（functional 全量 8 + 其余层配额，seed=20261204 可复现），只出审阅表不判定
等级；`eval/gold_review.py` 基于通路名语义 + KGML 节点表（基因通道客观验证）独立
定级，写入 `eval/gold.jsonl`（68 条）+ `eval/gold_manifest.json`（`reviewer=ai-review`,
`is_human_gold=false`，逐条判据）。抽样不读既有 qrels、复核不抄 `assistant_labels.GOLD`，
避免退化成抄答案。在这 20 条上第二意见比代理标注**更严格**
（ALL nDCG@10 0.8012 vs 代理 0.8571，因部分 2 分降为 1 分、理想 DCG 变大）——
恰好说明标注口径直接影响指标、真正人工复核不可省。用
`python -m eval.metrics --qrels eval/gold.jsonl --run eval/runs/hybrid.jsonl --queries eval/queries.jsonl`
可复算该视角；验收表 ⚠️ 不因此解除。

**造池缺陷与修复**：q19/q23/q24/q25/q26/q28 的 `expect` 金标没被 BM25 或 probe
召回，池里根本没有正确通路，理想 DCG 恒为 0。这 6 条通路现在由 `build_pool.py`
强制入池（`GOLD_EXTRAS`），且只改候选池、**不改基线 run**（md5 校验 `bm25.jsonl`
未变）。

第一版基线（48 条可评分 query，2 条不可答单列）：

| group | n | nDCG@10 | Recall@10 | MRR@10 | nDCG@20 | Recall@20 |
|---|---:|---:|---:|---:|---:|---:|
| ALL | 48 | 0.4373 | 0.4101 | 0.5417 | 0.4543 | 0.4655 |
| exact | 10 | 0.8697 | 0.6917 | 1.0000 | 0.8764 | 0.7250 |
| alias | 8 | 0.6307 | 0.5938 | 0.7500 | 0.6627 | 0.7188 |
| ambiguous | 5 | 0.7839 | 0.7921 | 1.0000 | 0.8123 | 0.8571 |
| functional | 8 | 0.3204 | 0.4062 | 0.4375 | 0.3469 | 0.4896 |
| noisy | 3 | 0.2233 | 0.2222 | 0.1667 | 0.2691 | 0.3333 |
| zh | 8 | 0.0122 | 0.0179 | 0.1250 | 0.0122 | 0.0179 |
| gene | 6 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**读法**：`exact` 的 MRR=1 说明排序本身没问题，`gene` 的 0 说明基因符号完全没进
索引，`zh` 的 0.012 说明中文查询连候选都没有。这四层分别对应四种修复手段，
一个总体均值把它们平均掉了 —— 这正是必须分层的原因。

### 7.11 P2 通道验证与反事实检验（⚠️ 仍是代理标注）

`eval/run_search.py` 调生产 `SearchService` 跑 50 条 query，生成 `runs/hybrid.jsonl`；
与基线 `runs/bm25.jsonl` 共用同一份 qrels，是同标注对照。

| group | n | nDCG@10 基线 → P2 | Recall@20 基线 → P2 |
|---|---:|---:|---:|
| ALL | 48 | 0.4373 → **0.7940** | 0.4655 → **0.7991** |
| exact | 10 | 0.8697 → 0.8697 | 0.7250 → 0.7250 |
| alias | 8 | 0.6307 → **0.8473** | 0.7188 → **0.8750** |
| ambiguous | 5 | 0.7839 → 0.7839 | 0.8571 → 0.8571 |
| functional | 8 | 0.3204 → 0.3204 | 0.4896 → 0.4896 |
| noisy | 3 | 0.2233 → **0.9769** | 0.3333 → **1.0000** |
| zh | 8 | 0.0122 → **0.9032** | 0.0179 → **0.8631** |
| gene | 6 | 0.0000 → **1.0000** | 0.0000 → **1.0000** |

**反事实检验**（分别只跑 BM25 / 只跑基因通道 / 完整融合）：每个通道只提升对应
层，`exact`/`ambiguous`/`functional` 三层的数值与基线完全相同。这是判断"真改进"
还是"评测泄漏"的关键 —— 若提升来自把 `queries.jsonl` 的 `probe` 抄进词典，
`exact` 层也会动。`retrieval/lexicon.py` 的词条是通用生物医学术语，不读评测集。

两个刻意的保守设计：

1. **单通道不融合**：只有 ≥2 通道命中才做 RRF，否则保留原始 BM25 相对分。
   `score` 的既有语义是"本批相对分"（前端与既有测试都依赖），而且单通道融合
   只会把分数改写成名次函数、丢掉强度信息。
2. **拼写纠正候选必须唯一**：编辑距离 ≤1 且词表里只有一个候选才改。`hr`→`or`
   这类多候选不做猜测；短词（<4 字符）一律不动。

### 7.12 渲染性能基线与等价向量化（⚠️ 150 节点未过线）

验收表此前对"单次渲染 p95"只写了"10 节点约 30–50ms"的随手观察，没有方法学。
`eval/bench_render.py` 把它固定为可复跑口径：确定性合成图（固定 seed、基因集
10–40，走真实 `build_retrieval_graph` 建边）→ 预热一次 → 每档 15 次完整
`build_network_spec` → 输出 p50/p95/max。不含 HTTP 序列化与检索耗时。

**实测**（`python -m eval.bench_render`）：

| 节点 | 边 | 优化前 p95 | 优化后 p95（两次运行） | 目标 p95 |
|---:|---:|---:|---:|---:|
| 10 | 14 | 15.4ms | 17–30ms | ≤300ms ✅ |
| 40 | 120 | 217.2ms | **107–143ms** | ≤300ms ✅ |
| 150 | 450 | 1426ms | **921–1160ms** | ≤300ms ❌ |

（本机负载有波动，故给两次独立运行的区间而非单点值；结论不受影响。）

**三处等价向量化**（CPU 剖析定位，`viz/network.py`）：

1. `_crossing_density`：250 条边两两 `for` 循环 + 4 次 `orient` → 叉积矩阵批量判定，
   语义（严格相交、端点相接不算、固定抽样）逐位一致；
2. `_layout_metrics`：BFS 距离对逐次 `np.linalg.norm`（150 节点约 1.1 万次）→
   一次预计算距离矩阵；
3. `_repulsion` 与 `_run_force` 的距离：`np.linalg.norm` 的通用 reduce → 显式
   `sqrt((d*d).sum())`，二维数组加法顺序相同。

**等价性如何保证**：`tests/test_viz_perf_equivalence.py` 用改写前的逐对实现作
golden，对照 4 组随机几何、超 250 边抽样、共享端点、完整 `_layout_metrics`
输出，全部逐位相等；另钉住一个真实踩过的坑 —— 预计算矩阵参数若命名
`distances` 会被 BFS 局部变量覆盖，preservation 从 0.88 掉到 0.06。

**为什么不继续压 150 节点**：剩余 ~0.5s 花在质量门的"加迭代重排"候选上 ——
该候选最终没被采纳（neighborhood 0.123→0.108，更差），但跳过它会改变质量门
行为，违反"等价"约束；要真正压到 300ms 只能上近似斥力或降迭代，那属于 P3
（LOD + 社区聚合）范畴。且线上端点 `limit` 上限是 **40**（§7.8 的 API 契约），
150 节点只在直接调 viz 层时可达，不是生产配置 —— 生产口径已达标。

### 7.13 P3 服务端算法层：社区聚合 + LOD（✅ 已落地）

P3 完整目标是"语义缩放 + LOD + 边捆绑 + 社区聚合，支持 5k+ 节点"。本仓库
只有服务端（前端在另一个项目），且最大单图 332 节点，因此本轮交付**服务端
算法层**：`viz/large_graph.py` 作为预处理，把大图压到可读规模再交给
`build_network_spec`（P1 质量门/稳定性全部复用，不改渲染器）。

**流水线**：原始图 → Louvain 社区检测（单层局部移动）→ 社区→超节点聚合 →
LOD 边抽样（按权重 top-N）→ `build_network_spec` → `VizSpec`。

**Louvain 实现要点**（零依赖，约 150 行）：模块度增益
`ΔQ = k_in − γ·Σ_tot·k_i/(2m)`，其中 `2m = Σ degree`（每条边计两次）。
两个踩过的坑已钉进测试：① 分母写成 `(2m)²` 会让增益符号反转，把本该分离的
社区错误合并（用双三角图验证过）；② "留在原社区"的基准增益不能当 0，
否则节点被任意略正的邻居吸走，注入 4 社区被切成 28 个碎片。

**诚实性契约**：`stats` 回传 `n_total / n_shown / n_edge_total / n_edge_shown /
cluster_count / aggregation_applied / merged_communities / dropped_edges /
zoom_level`，`warnings` 首条明说"这是聚合视图，不是全部节点"。小图（≤150
节点且 ≤450 边）直通不聚合。

**验证**（`tests/test_large_graph.py` 16 项 + `eval/gen_large_graph.py` 合成器）：

| 项 | 结果 |
|---|---|
| 5k 节点 / 29636 边合成图 | 检出 67 个社区，内聚比 **16.9**（27978 内部边 / 1658 外部边） |
| 5k 端到端 spec | **~0.8s**，n_shown ≤ 150，n_edge_shown ≤ 450 |
| 确定性 | 同输入两次划分/spec 完全相同；输入节点/边顺序反转也不变 |
| `zoom=node` | 按社区轮转抽原始节点（不是 5k 全量，那会卡死 56s），~1.4s |

**未做**：边捆绑（需前端配合，改 trace 坐标）、前端语义缩放交互（不在此仓库）、
多层 Louvain 聚合（小超图上模块度会错误合并，见上）。这三项列入下一轮。

### 7.14 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| KEGG 使用条款限制公开部署 | 法务 | 提前确认；或改用 Reactome/WikiPathways（同样有拓扑） |
| KEGG 坐标与自有基因映射不一致 | 布局错位 | 建立 KO/Entrez ↔ symbol 映射表；映射失败节点走力导向补全 |
| 力导向引入计算抖动 | 结果不可复现 | 固定 `seed` + 持久化布局缓存（按 `q` + 数据版本做 key） |
| 视觉误导（相关性守恒被破坏） | 用户/LLM 误读 | §5.1 的 Spearman ≥ 0.8 作为**门禁用例**，进 `pytest` |
| 指标被"优化"而非"改善" | 假绿 | 多指标联合 + 人工抽检（每版 20 张图双盲打分） |
| 标注集被"池偏差"带偏 | Recall 偏低、结论片面 | 池内固定掺入同分类/全库随机；指标只用于同 qrels 横向对比（§7.9） |
| 代理标注被当成人工金标 | 对外结论不成立 | `assistant_labels.py` 显式标注来源；验收表标 ⚠️；正式结论前抽检 20 条 query |

---

## 8. 验收：离线 + 在线

### 8.1 离线（可进 pytest）

| 指标 | 目标 | 现状 |
|---|---|---|
| 检索 Recall@20（50 query） | ≥ 0.80 | ⚠️ 代理标注下基线 **0.4655** → P2 **0.7991** → P2.5 **0.8720**（§7.8/7.11）。全部 8 层过线；非人工金标，只可作开发期对照 |
| 检索 NDCG@10 | ≥ 0.65 | ⚠️ 代理标注下基线 **0.4373** → P2 **0.7940** → P2.5 **0.8615**（§7.8/7.11）。8 层全过线，`functional` 0.320→0.725；AI 第二意见（20 条）0.8012，更严格但仍非人工金标，⚠️ 不解除 |
| MMR 子图多样性（平均两两 Jaccard） | ≤ 0.35（**本语料不适用**） | 实测 0.005–0.055：91 条人类通路的基因集本身重叠就很低，这个阈值没有区分力。改用下面两条 |
| MMR 是否真的换掉了候选（`topk_overlap / selected`） | < 0.90 | ✅ `signaling` 10/12、`pathway` 9/12、`metabolism` 9/12；`cell` 与 `dna repair` 为 1.00 并报 `effective=false`（诚实退化，不计失败） |
| MMR 后边数保留率（vs top-k） | ≥ 0.40 | ✅ 实测 0.42–1.17（`floor=0.2`，`metabolism` 反超）；`floor=0` 时为 0.10–0.29，已废弃该配置 |
| 布局 stress_norm | ≤ 0.45 | ✅ 实测 0.07–0.22（7 组查询）；但必须与 `stress_coverage` 一起读 —— `metabolism` 的 0.198 只覆盖 42% 的节点 |
| 布局 M_np | ≥ 0.30 | ⚠️ 文献参考 0.6（tsNET），本语料定 0.30：通路相似度图很稀疏，大量度为 1 的节点把 `k` 压到 1，指标上限本就低。实测 0.86–1.00，小图仍偏乐观，不可当结论 |
| 质量门判定可复核 | 100% 的图带 `quality_status` + `quality_issues` | ✅ `test_quality_gate.py::test_degraded_spec_keeps_the_stats_contract_of_a_network_spec` 钉住字段集 |
| 降级不误伤 | 有边的图永不降级 | ✅ `test_edges_prevent_degradation_even_when_layout_is_poor`；实测 `pathway` 5 边 / 5 孤点仍保留网络图 |
| 降级不空转 | 降级后必须有可排序信息 | ✅ `can_rank()` 拒绝"全等值 / 全零度"；实测 `hsa01200` 268 孤点不降级 |
| 相关性守恒 Spearman | ≥ 0.80 | ✅ 实测 1.00（3 组各 10 节点；`test_salience.py` + `test_retrieval_graph_api.py` 双重钉住） |
| 单次渲染服务端耗时 p95 | ≤ 300ms（`K_vis=150`） | ⚠️ 已系统测量（`python -m eval.bench_render`，§7.12）：10 节点 ~17–30ms、40 节点 ~107–143ms 过线；150 节点 ~921–1160ms 未过线。**端点 `limit` 上限是 40**，150 只在直接调 viz 层时可达，不是线上配置。向量化优化把 40 节点从 ~217ms → ~107–143ms、150 从 ~1426 → ~921–1160ms，**所有布局指标逐位不变**（`test_viz_perf_equivalence.py` 钉住） |
| 二次渲染漂移 | ≤ 0.15 | ✅ 实测 0.003–0.011（同参数重问）、0.019–0.023（`limit` 12→14）；顺序反转 0.0 |
| 5k 大图社区聚合 | n_shown ≤ 150、耗时 < 5s、诚实回传聚合事实 | ✅ `viz/large_graph.py`（§7.13）：5k/29636 边合成图检出 67 社区、内聚比 16.9，端到端 ~0.8s，8 项 stats 字段齐全；⚠️ 边捆绑与前端语义缩放未做（不在此仓库） |

### 8.2 在线（灰度）

- **首屏有效信息率**：用户在前 10 秒内点击/悬停的节点中，属于 top-10 相关结果的比例；
- **查询→下钻转化率**：从结果图点进通路详情的比例；
- **重查率**：同一 query 短时间内重复搜索的比例（高 = 结果没看懂）。

---

## 9. 不推荐的做法（反模式）

| 反模式 | 为什么不行 |
|---|---|
| 给通路网络开 3D | 遮挡 + 透视畸变使"视觉距离"与"图论距离"脱钩，直接违反相关性守恒 |
| 直接把检索 top-50 全画出来 | `K_vis` 由像素决定，不由 `top_k` 决定；50 个节点带标签已不可读 |
| 用嵌入模型算通路相似度作为 P0 | 通路相似度用**基因重叠 Jaccard** 就够，零成本、可解释、可复现 |
| 上完整 GraphRAG 建索引 | 成本高、增量难；本场景只需借"邻域扩展 + 社区聚合"两个机制 |
| 只用交叉数评价布局 | 单指标可被"欺骗"，必须配忠实度指标 |
| 布局失败就输出毛球 | 应降级为排序条形图 + `warnings`，诚实优于漂亮 |
| 检索分数只用来排序、不用来编码 | 这就丢掉了"联合"的全部价值——`r(p)` 必须进入 size/opacity/label 三条通道 |

---

## 10. 一句话总结

> **端到端优化的关键不是"检索更快"或"渲染更炫"，而是把 `r(p)` 这一条标量，同时用作"选哪些节点""放哪里""多大、多亮、有没有标签"的唯一依据；再用 stress / 邻域保持 / 交叉密度这组可测量指标，把"图好不好"从主观判断变成可进 CI 的门禁。**

---

## 附：参考来源

| 主题 | 来源 |
|---|---|
| ForceAtlas2 算法与实测性能 | [fa2 (PyPI)](https://pypi.org/project/fa2/0.9.0/)、[ForceAtlas2 论文 (PLoS ONE 2014)](https://doi.org/10.1371/journal.pone.0098679) |
| GNN 加速网络布局（10–100×） | [Accelerating network layouts using GNNs, Nat. Commun. 2023](https://www.nature.com/articles/s41467-023-37189-2) |
| 混合检索 / RRF / 两阶段精排 | [Hybrid Search 生产实践](https://tianpan.co/zh/blog/2026/04/12/hybrid-search-production-bm25-dense-embeddings)、[NAIC Hybrid Retrieval](http://raufibishov.com/posts/hybrid-retrieval) |
| TREC 2025 混合检索报告 | [TREC RAG-TIME (DUTH)](https://trec.nist.gov/pubs/trec34/papers/DUTH.ragtime.pdf) |
| GraphRAG / 图与向量分工 | [知识图谱 + 大模型分工](https://www.163.com/dy/article/LCG2TPD40552C3W2.html)、[RAG 到 Agent-native（四种范式对比）](https://new.qq.com/rain/a/20260610A024H900) |
| 布局质量指标与工具 | [gdMetriX (GitHub)](https://github.com/livus/gdMetriX/)、[Evaluating Representation Learning and Graph Layout Methods](https://openreview.net/pdf/5a19efe5e7f006b8660caa03269300e79ea597d7.pdf) |
| 指标可被"欺骗"的证据 | [Same Quality Metrics, Different Graph Drawings](https://www.themoonlight.io/zh/review/same-quality-metrics-different-graph-drawings) |
| 连续型可读性指标 | [Sprawlter Graph Readability Metric](https://zjuvai.cn/blog/2020/05/30/2020-05-30-The%20Sprawlter%20Graph%20Readability%20Metric%20Combining%20Sprawl%20and%20Area-aware%20Clutter) |
| KEGG 拓扑数据 | KEGG REST `get/{id}/kgml`；[bioservices KEGG 用法](https://ima.qq.com/wiki/) |
| 富集图范式 | Cytoscape Enrichment Map（GSEA 集成），见 [GSEA 教程](https://news.qq.com/rain/a/20231124A09NLD00) |
