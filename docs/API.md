# PathwayPilot API 参考

面向**接口使用者**的 HTTP 文档。本文件里的每一个响应报文都是**照抄真实运行输出**
（用 `TestClient` 实际打出来的），不是手写的示意。

| | |
|---|---|
| 交互式文档 | `/docs`（Swagger UI）· `/redoc`（ReDoc）· `/openapi.json` |
| 基础地址 | `http://localhost:8000`（本地开发；见 OpenAPI 的 `servers`） |
| 版本 | `0.1.0` |
| 数据格式 | 请求与响应均为 `application/json; charset=utf-8` |
| 鉴权 | ⚠️ **当前未启用**，见 [第 2 节](#2-认证方式) |

---

## 目录

1. [快速开始](#1-快速开始)
2. [认证方式](#2-认证方式)
3. [端点参考](#3-端点参考)
4. [错误码说明](#4-错误码说明)
5. [维护约定](#5-维护约定)

---

## 1. 快速开始

### 1.1 启动服务

```bash
# 依赖：fastapi / uvicorn / sqlalchemy / pydantic
python -m pip install -r requirements-dev.txt

# 启动（⚠️ 服务数据缓存 / 布局快照仍是进程内状态，workers 必须是 1；
#       大图渲染缓存可切 Redis，见「缓存」一节）
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --reload
```

启动后打开 <http://localhost:8000/docs> 可交互试用全部端点。

⚠️ **启动要等 2–3 秒**：这段时间几乎全是框架导入（`import app.main` 约 1.7 s，
`create_app()` 只要 1–2 ms），端口在此之前**没有 listen**。这时刷新浏览器只会得到
`ERR_CONNECTION_REFUSED`，看起来像服务挂了。等终端打出 `Application startup complete`
再访问；用 `--reload` 时每次热重载同样要付这笔钱。分解与复跑方式见
`docs/RETRIEVAL_VIZ_JOINT_OPTIMIZATION.md` §7.20（`python -m eval.bench_cold_start`）。

### 1.2 冒烟验证

```bash
curl -s http://localhost:8000/api/health
```

```json
{
  "success": true,
  "data": { "status": "ok" },
  "message": "ok",
  "meta": {},
  "error": null
}
```

### 1.3 统一响应信封

**所有**响应 —— 成功与失败 —— 都是同一个五字段结构：

```json
{
  "success": true,
  "data": {},
  "message": "ok",
  "meta": {},
  "error": null
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `success` | bool | **判断成功请以此为准**，不要只看 HTTP 状态码 |
| `data` | any \| null | 载荷。失败时为 `null`；删除类成功操作也为 `null` |
| `message` | string | 人类可读说明。**仅供展示，不要用于程序判断** |
| `meta` | object | 附加元信息，**键不是稳定契约**：列表有 `count`、创建有 `status`、删除有 `deleted` |
| `error` | object \| null | 失败详情 `{code, detail, status}`；成功时为 `null` |

> 设计取舍：本服务的路由**刻意不声明 `response_model`**，让信封原样透传 ——
> 否则 FastAPI 会按模型裁剪响应，`meta` 里的 `count` / `status` / `deleted` 会被悄悄丢掉。
> OpenAPI 里的 schema 由 `app/openapi_models.py`（**仅文档用**）提供。

### 1.4 列表的过滤与分页

`GET /api/genes` 的查询参数：

| 参数 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `symbol` | string | — | 按符号精确过滤，**大小写不敏感**。不传 = 不过滤 |
| `pathway_id` | string | — | 按通路 id 精确过滤。不传 = 不过滤 |
| `limit` | int | `20` | 返回条数，`1–200`，越界返回 422 |
| `offset` | int | `0` | 跳过条数，`≥0`，用于翻页 |

⚠️ `GET /api/genes` 的响应是**分页信封**（`data` 为 `Page[GeneSchema]`，含 `items` / `total` / `limit` / `offset` / `page` / `pages`），详见 [3.2](#32-分页查询基因列表)。`total` 是满足过滤条件的总命中数（**不受** `limit`/`offset` 影响），可直接用 `pages` 翻页，不必自行计算；分页参数 `limit`/`offset` 越界返回 422 `VALIDATION_ERROR`。

---

## 2. 认证方式

### 2.1 当前状态：未启用

**本版本没有任何鉴权。** 所有端点可直接访问，无需任何请求头。

这一点值得强调，因为仓库里确实有 JWT / 密码哈希 / 权限矩阵的实现与测试
（`tests/test_auth.py`），但它们**只是测试用的参考契约**，
磁盘上并不存在 `auth/` 包，也没有任何路由挂载鉴权依赖。

因此：**不要**在客户端里传 `Authorization` 头并期待它被校验 —— 传了也会被忽略
（不会报错，但也不会提供任何保护）。生产部署前必须自行在网关层补齐鉴权。

### 2.2 路线图上的方案（尚未实现）

计划采用 `Authorization: Bearer <JWT>`，由独立的 `auth/` 包负责签发与校验。
参考契约与 `tests/test_auth.py` 保持一致，可据此**预先**准备客户端代码：

| 项 | 约定 |
|---|---|
| 请求头 | `Authorization: Bearer <token>` |
| 算法 | `HS256` |
| 载荷（claims） | `sub`（主体标识）、`iat`（签发时间）、`exp`（过期时间），可附加自定义 claim（如 `role`） |
| 默认有效期 | 1800 秒 |
| 令牌非法/过期 | `401`，`error.code = "INVALID_TOKEN"` |
| 权限不足 | `403`，`error.code = "ACCESS_DENIED"`（fail-closed：未知角色零权限） |

启用后的调用形态（**当前会失败，因为还没有签发端点和校验**）：

```bash
TOKEN="<your-jwt>"
curl -s http://localhost:8000/api/genes/1 -H "Authorization: Bearer $TOKEN"
```

---

## 3. 端点参考

| 方法 | 路径 | 说明 | 成功码 |
|---|---|---|---|
| `POST` | `/api/genes` | 新建基因记录 | `201` |
| `GET` | `/api/genes` | 分页查询基因列表 | `200` |
| `GET` | `/api/genes/by-symbol/{symbol}` | 按基因符号查询（大小写不敏感） | `200` |
| `GET` | `/api/genes/{gene_id}` | 按数据库自增主键查询 | `200` |
| `PUT` | `/api/genes/{gene_id}` | 局部更新（只改显式给出的字段） | `200` |
| `DELETE` | `/api/genes/{gene_id}` | 删除 | `200` |
| `GET` | `/api/health` | 健康检查 | `200` |
| `GET` | `/api/search` | 检索通路（FTS5 + BM25 相关性排序） | `200` |
| `GET` | `/api/viz/charts` | 列出图型与 2D/3D 渲染模式 | `200` |
| `POST` | `/api/viz/render` | 按 2D/3D 模式渲染图表规格 | `200` |
| `GET` | `/api/viz/network/{pathway_id}` | 读取通路拓扑并渲染网络图 | `200` / `404` |
| `GET` | `/api/viz/search-graph` | 检索结果 → MMR 选子图 → 通路相似度网络图（相关性守恒） | `200` / `404` |
| `POST` | `/api/viz/large-graph` | 大规模图聚合成社区视图 + 可展开簇索引（语义缩放） | `200` |
| `GET` | `/api/skills/openai.json` | 导出 OpenAI function-calling tools | `200` |
| `GET` | `/api/skills/prompt.md` | 导出系统提示词 | `200` |
| `POST` | `/api/skills/execute` | 执行一次大模型 tool_call | `200` |

---

### 3.1 新建基因记录

```http
POST /api/genes
Content-Type: application/json
```

**请求体**

| 字段 | 类型 | 必填 | 约束 | 说明 |
|---|---|---|---|---|
| `symbol` | string | ✅ | 1–32 字符 | 基因符号，存储与匹配时统一为大写 |
| `name` | string | ✅ | 1–255 字符 | 基因全称，无唯一约束 |
| `pathway_id` | string \| null | ❌ | ≤32 字符 | 所属通路，KEGG 风格小写（如 `hsa04115`） |
| `chromosome` | string \| null | ❌ | ≤16 字符 | 染色体定位（如 `17p13.1`） |

⚠️ 请求体是 `extra="forbid"`：**多写一个字段就返回 422**，而不是被静默忽略。
把 `symbol` 拼成 `symbols` 会立刻报错，不会变成一条字段全空的记录。

```bash
curl -s -X POST http://localhost:8000/api/genes \
  -H 'Content-Type: application/json' \
  -d '{
        "symbol": "TP53",
        "name": "tumor protein p53",
        "pathway_id": "hsa04115",
        "chromosome": "17p13.1"
      }'
```

`201 Created`：

```json
{
  "success": true,
  "data": {
    "id": 1,
    "symbol": "TP53",
    "name": "tumor protein p53",
    "pathway_id": "hsa04115",
    "chromosome": "17p13.1"
  },
  "message": "gene created",
  "meta": { "status": 201 },
  "error": null
}
```

`id` 由数据库自增生成，**只在响应里回传**，请求中不要传（传了会被 422 拒绝）。

---

### 3.2 分页查询基因列表

```bash
curl -s 'http://localhost:8000/api/genes?pathway_id=hsa04115&limit=5&offset=0'
```

`200 OK`，`data` 为分页信封 `Page[GeneSchema]`（`total` 为总命中数，`items` 为本页数组）：

```json
{
  "success": true,
  "data": {
    "items": [
      {
        "id": 1,
        "symbol": "TP53",
        "name": "tumor protein p53",
        "pathway_id": "hsa04115",
        "chromosome": "17p13.1"
      }
    ],
    "total": 1,
    "limit": 5,
    "offset": 0,
    "page": 1,
    "pages": 1
  },
  "message": "ok",
  "meta": {},
  "error": null
}
```

空结果不是错误：返回 `200` + `data.items: []` + `data.total: 0`。
`total` 不受 `limit`/`offset` 影响，可据此计算总页数（`pages` 字段已直接给出）。
参数越界（如 `limit=201`、`offset=-1`）返回 `422`。

> `offset` 超过末页（例如数据缩水后前端仍带着旧页码）不会报错：`items` 为空，
> `page` 会被**夹到末页**（`page ≤ pages` 恒成立）。`pages` 在 `total=0` 时记为 `1`。
> 翻页器可以直接用 `page` / `pages`，不需要自己再夹一次。

---

### 3.3 按基因符号查询

```bash
# 大小写不敏感：tp53 / TP53 / Tp53 等价
curl -s http://localhost:8000/api/genes/by-symbol/tp53
```

`200 OK`：`data` 为单个基因对象（结构同 3.1 的 `data`）。

路径是**两段**（`/by-symbol/{symbol}`），与单段的 `/{gene_id}` 不冲突。
符号不存在时返回 `404 NOT_FOUND`，而不是空对象。

---

### 3.4 按主键查询

```bash
curl -s http://localhost:8000/api/genes/1
```

`200 OK`：

```json
{
  "success": true,
  "data": {
    "id": 1,
    "symbol": "TP53",
    "name": "tumor protein p53",
    "pathway_id": "hsa04115",
    "chromosome": "17p13.1"
  },
  "message": "ok",
  "meta": {},
  "error": null
}
```

主键**必须是整数**：`/api/genes/abc` 会被挡成 `422`，根本不会走到业务层。

---

### 3.5 局部更新

```bash
curl -s -X PUT http://localhost:8000/api/genes/1 \
  -H 'Content-Type: application/json' \
  -d '{"name": "p53 renamed"}'
```

`200 OK`（注意 `symbol` / `pathway_id` / `chromosome` 都**原样保留**）：

```json
{
  "success": true,
  "data": {
    "id": 1,
    "symbol": "TP53",
    "name": "p53 renamed",
    "pathway_id": "hsa04115",
    "chromosome": "17p13.1"
  },
  "message": "gene updated",
  "meta": {},
  "error": null
}
```

**「不传」与「传 null」语义不同** —— 这是最容易踩的坑：

| 请求体 | 效果 |
|---|---|
| `{"name": "p53 renamed"}` | 只改 `name`，其余字段**保持原值** |
| `{"pathway_id": null}` | 把 `pathway_id` **显式清空** |

请求体所有字段都是可选的（语义上是 PATCH）。目标不存在返回 `404`。

---

### 3.6 删除

```bash
curl -s -X DELETE http://localhost:8000/api/genes/1
```

`200 OK`（**不是 204** —— 本服务统一走信封，因此仍有响应体）：

```json
{
  "success": true,
  "data": null,
  "message": "gene deleted",
  "meta": { "deleted": true },
  "error": null
}
```

⚠️ 目标不存在时返回 `404`，**不是幂等成功**。
若需要幂等删除语义，请在调用方把 `404` 视为「目标已达成」。

---

### 3.7 健康检查

```bash
curl -s http://localhost:8000/api/health
```

返回 `200` + `data.status = "ok"`。

⚠️ 这是**存活探针**：只要有进程响应就返回 200，**不检查数据库/缓存**。
依赖不可用时它依然 200。需要「依赖就绪」语义请另加 `/api/ready`（尚未实现）。

---

### 3.8 可视化渲染（2D / 3D）

可视化层把「算法」与「渲染」解耦：服务端返回与 Plotly 兼容的 `VizSpec`，
前端按 `mode` 选择 2D 或 3D trace。算法仍复用 `viz/` 的火山图分类、热图 z-score 等实现。

**列出图型**

```bash
curl -s http://localhost:8000/api/viz/charts
```

`200 OK`，`data.charts` 每项含 `chart_type` / `modes` / `implemented` / `description`。

**渲染火山图（2D）**

```bash
curl -s -X POST http://localhost:8000/api/viz/render \
  -H 'Content-Type: application/json' \
  -d '{"chart_type":"volcano","mode":"2d",
       "data":{"log2FoldChange":[2.5,-2.0,0.1],"padj":[0.001,0.01,0.5]}}'
```

`200 OK`，`data` 为 `VizSpec`：

```json
{
  "success": true,
  "data": {
    "chart_type": "volcano",
    "mode": "2d",
    "data": {
      "traces": [
        {"type": "scatter", "mode": "markers", "name": "Up",
         "x": [2.5], "y": [3.0], "text": ["G0"],
         "marker": {"color": "#D73027", "size": 8}}
      ]
    },
    "encoding": {"x": "log2FoldChange", "y": "-log10(padj)", "title": "Volcano"},
    "stats": {"up": 1, "down": 1, "ns": 1, "total": 3,
              "padj_cutoff": 0.05, "lfc_cutoff": 1.0},
    "warnings": []
  },
  "message": "rendered",
  "meta": {},
  "error": null
}
```

**2D/3D 约定**

| 图型 | 2D | 3D | 说明 |
|---|---|---|---|
| `volcano` | ✅ `scatter` | ❌ | 传 `3d` 会自动降级为 2D，并在 `warnings` 说明 |
| `heatmap` | ✅ `heatmap` | ✅ `surface` | 3D 为曲面 |
| `embedding` | ✅ `scatter` | ✅ `scatter3d` | 3D 要求每行至少 3 列坐标 |
| `network` | ✅ `scatter`（线 + 点） | ❌ | 透视会让「看起来近」误导连通判断，固定 2D |

`embedding` 的 3D 调用示例：

```bash
curl -s -X POST http://localhost:8000/api/viz/render \
  -H 'Content-Type: application/json' \
  -d '{"chart_type":"embedding","mode":"3d",
       "data":{"coords":[[1,2,3],[4,5,6]],"groups":["A","B"]}}'
```

参数非法（矩阵不矩形、3D 坐标不足、阈值越界）返回 `422 VALIDATION_ERROR`。

---

### 3.9 大模型 Skill（OpenAI tools）

网站把「能力注册表」投影成标准 function-calling schema。用户用自己的大模型 API Key
**在浏览器直连**，Key 不经过本服务；服务端只负责执行 tool_call。

**第一步：取 tools 与系统提示词**

```bash
curl -s http://localhost:8000/api/skills/openai.json
curl -s http://localhost:8000/api/skills/prompt.md
```

`data.tools` 可直接作为 OpenAI 兼容接口的 `tools=[...]`：

```json
{
  "type": "function",
  "function": {
    "name": "render_chart",
    "description": "按图型与 2d/3d 模式渲染，返回 VizSpec。",
    "parameters": {"type": "object", "properties": {"chart_type": {"type": "string"}}}
  }
}
```

**第二步：LLM 返回 tool_call 后，交给服务端执行**

```bash
curl -s -X POST http://localhost:8000/api/skills/execute \
  -H 'Content-Type: application/json' \
  -d '{"name":"render_chart",
       "arguments":{"chart_type":"volcano",
                    "data":{"log2FoldChange":[2.1],"padj":[0.001]}}}'
```

`200 OK`，`data.result` 即该能力的返回值（通常是 `VizSpec`）。

**调用环**

1. 前端取 `tools` + `prompt`；
2. 用用户 Key 调 LLM（`tools` 原样传入）；
3. LLM 返回 `tool_calls`；
4. 前端把 `name` / `arguments` 转给 `/api/skills/execute`；
5. 结果以 `role: "tool"` 回填，继续对话；
6. 前端按返回的 `VizSpec` 渲染 2D/3D。

**安全边界**

* `/api/skills/execute` 只接受注册表内的能力名，不会执行任意代码/SQL；
* 参数经 Pydantic 校验，未知字段/越界值返回 `422 VALIDATION_ERROR`；
* 服务端不接收、不保存用户的 LLM API Key。

---

### 3.10 通路网络图（拓扑 + 布局）

读取某条通路的拓扑（`pathway_nodes` / `pathway_edges`），做布局后返回 `VizSpec`。
数据由 `python -m sources.kegg <pathway_id>` 从 KEGG KGML 导入。

```bash
curl -s 'http://localhost:8000/api/viz/network/hsa04115?layout=auto&iterations=120'
```

**查询参数**

| 参数 | 默认 | 说明 |
|---|---|---|
| `mode` | `2d` | 网络图固定 2D；传 `3d` 会降级并写 warning |
| `layout` | `auto` | `auto` / `seed` / `force` |
| `iterations` | `120` | 布局迭代上限（10–500）；种子布局实际封顶 30 |
| `label_top_n` | `25` | 显示文字标签的节点数（按度数取 Top-N） |
| `on_bad_layout` | `degrade` | 布局质量不达标时：`degrade`（无任何边时改出排序条形图）/ `report`（保留网络图，只写 warnings） |

**布局策略**

* `auto`：有 KEGG 原生坐标时先用种子布局；若质量门判定不达标，依次尝试
  **力导向**、**1.6× 迭代的力导向**，按「逐指标超额度之和」择优；`layout=seed` 时
  **不会**重排（用户要的官方坐标不能被偷偷换掉）；
* `seed`：强制保留 KEGG 官方图坐标（熟悉官方图的用户方位感更好）；
* `force`：忽略坐标，从头跑 Fruchterman–Reingold 力导向。

⚠️ 实测 `hsa04115`：种子布局 stress 0.47、交叉 13.9 / 千对；力导向 stress 0.37、
交叉 4.1 / 千对。官方图是「人读的图」，未必忠实于提取出的 `relation` 图，
所以 `auto` 默认会做质量门，并在 `warnings` 说明是否切换过布局。

**布局质量指标（`data.stats`）**

| 指标 | 含义 | 期望 |
|---|---|---|
| `stress` | 图距离与屏幕距离的失配程度（按连通分量加权） | 越低越好，`≤ 0.45` |
| `stress_coverage` | **参与应力计算的节点占比** | `≥ 0.50`；低于它时 `stress` 不可信 |
| `neighborhood_preservation` | 布局近邻与图上近邻的重合率 | `≥ 0.30` |
| `crossings_per_1k_pairs` | 每千对边的交叉数（抽样估计） | `≤ 150`，且 `E ≥ 8` 才判 |
| `components` | 连通分量数 | 1 最理想 |
| `layout_used` | 实际使用的布局（`seed` / `force`） | — |
| `source` | `kgml` 或 `bipartite`（无拓扑时的兜底） | — |

> ⚠️ `stress = 0.0` 有两种含义：**布局完美**，和**一个距离对都没算**。Kruskal 应力
> 只在连通分量内部有定义，不足 3 个节点的分量会被跳过。必须同时看
> `stress_coverage` —— 12 个孤点的图 `stress` 恰好是 0.0。

**质量门结论（`data.stats`，字段集恒定）**

| 字段 | 含义 |
|---|---|
| `quality_status` | `ok` / `repaired`（重排后达标）/ `degraded`（已降级）/ `unresolved`（不达标且未降级） |
| `quality_severity` | 逐指标超额幅度之和，0 表示达标；用于比较两个候选布局 |
| `quality_issues` | 逐条判定：`{code, layer, metric, value, threshold, excess}`；`layer` 为 `layout`（可重排）或 `structure`（重排无解） |
| `quality_thresholds` | 本次使用的阈值，便于复核"为什么判它不达标" |

```json
{
  "success": true,
  "data": {
    "chart_type": "network",
    "mode": "2d",
    "data": {
      "nodes": [{"id": "10", "label": "ATM", "kind": "gene", "x": 320.0, "y": 260.0, "degree": 2}],
      "edges": [{"source": "10", "target": "9", "relation": "PPrel", "subtype": "activation"}],
      "traces": [
        {"type": "scatter", "mode": "lines", "name": "relations", "x": [320.0, 420.0, null], "y": [260.0, 300.0, null]},
        {"type": "scatter", "mode": "markers", "name": "gene", "x": [320.0], "y": [260.0], "text": ["ATM"]}
      ]
    },
    "encoding": {"x": "x", "y": "y", "label": "label", "layout": "auto", "layout_used": "force"},
    "stats": {"node_count": 74, "edge_count": 69, "stress": 0.39,
              "stress_coverage": 0.84, "neighborhood_preservation": 0.24,
              "crossings_per_1k_pairs": 1.6, "components": 13,
              "layout_used": "force", "source": "kgml",
              "quality_status": "unresolved", "quality_severity": 0.25,
              "quality_issues": [
                {"code": "neighborhood_low", "layer": "layout", "metric": "neighborhood_preservation",
                 "value": 0.24, "threshold": 0.3, "excess": 0.25}
              ]},
    "warnings": ["图含 13 个连通分量；其中 12 个极小碎片已排到主图右侧，它们与主体之间没有边。",
                 "布局近邻与图上近邻的重合率偏低（24%），画面上挨着的节点在图里未必相连。"]
  },
  "message": "rendered",
  "meta": {},
  "error": null
}
```

* 通路不存在 → `404 NOT_FOUND`；
* 该通路尚无 KGML 拓扑 → 自动回退为「通路–基因」二部图（`stats.source = "bipartite"`，
  `warnings` 说明缺少方向与激活/抑制语义）；
* 参数越界 → `422 VALIDATION_ERROR`；
* **降级**：`on_bad_layout=degrade`（默认）且图**一条边都没有**、又存在可排序的量
  （相关性分数或非零度数）时，返回 `chart_type = "bar"` 的横向条形图：
  `stats.degraded_from = "network"`、`stats.ranking = {sort_by, shown, total}`、
  `encoding.x = "relevance (r)"`。此时 `stats` 仍保留全部网络图诊断字段
  （`quality_*` / `stress*` / `salience_*`，后者为 `not_applicable`），调用方不必按图型分支。
  **有边但画得差不会降级** —— 换条形图会丢掉拓扑。

**不连通图的碎片会被归位，而不是靠斥力决定位置**

力导向的斥力是全局的，而连通分量内部没有跨分量的边：孤立点与两三个点的碎片
因此没有引力把自己拉回来，停在哪里完全由斥力平衡决定（实测「20 节点链 + 3 个
孤立点」时它们散落在画布各处的空白里）。现在的做法是在布局结束后，把**极小
碎片**（≤ 3 个节点，或 ≤ 总节点数的 2%）按规模降序竖排到主图右侧，间距取主图
尺寸的 6%。这样它们读起来像一块「未连接项」，而不是掉队的节点。

* 种子布局（`layout=seed`，KGML 官方坐标）**不参与归位** —— 保真优先；
* 增量布局每次都会重新归位，两次结果一致，不会出现「刷新一下就跳」；
* 归位后若仍与其他节点过近，防重叠松弛会再微调几个像素。

对应地，`warnings` 里的文案会写明「其中 N 个极小碎片已排到主图右侧」，
不再说「被引力挤到边缘」（那个现象已经不存在了）。

大模型侧对应能力：`render_network`（直接传 `nodes` / `edges`），
或 `render_chart(chart_type="network")`。

---

### 3.11 检索通路（相关性排序）

```http
GET /api/search?q=p53&limit=20&exact=false
```

把用户输入变成"可渲染的 id + 展示字段"。这是 P0 端到端的入口：
`/api/search` 选通路 → `/api/viz/network/{id}` 出图。

#### 查询参数

| 参数 | 类型 | 默认 | 约束 | 说明 |
|---|---|---|---|---|
| `q` | string | 必填 | 2–200 字符 | 检索词。自由文本走 BM25；标识符形态走精确匹配 |
| `limit` | int | `20` | `1–50` | 最多返回条数。**不提供 `offset`**（见下） |
| `exact` | bool | `false` | — | 强制把 `q` 当通路 id 做精确匹配 |

#### 排序语义

| 输入形态 | 走的通道 | 分数 |
|---|---|---|
| `hsa04115` / `GO:0006915` / `R-HSA-109582` / `WP254` | 主键精确匹配 | 固定 `1.0` |
| 其他自由文本 | FTS5 `bm25`，权重 `name 10 / category 5 / organism 1` | 按本批最高分归一化到 `1.0` |
| 索引不可用（无 FTS5 编译） | `LIKE` 子串扫描 | 固定 `0.5`，**无相关性** |
| 含中文但提不出 ASCII 词 | `LIKE` 兜底 | 固定 `0.5`，**无相关性** |

`PathwaySearchHit` 字段与视觉用途：

| 字段 | 类型 | 视觉用途 |
|---|---|---|
| `id` | string | 下游 `/api/viz/network/{id}` 的路径参数 |
| `name` | string | 节点 / 列表标签 |
| `category` | string \| null | 分组着色（来自 KEGG 编号前缀，非 KGML 自带） |
| `organism` | string \| null | 物种（`hsa` 等） |
| `gene_count` | int | 节点大小 |
| `score` | float | 相关性，`0–1` |

```json
{
  "success": true,
  "data": [
    {"id": "hsa04115", "name": "p53 signaling pathway", "category": "Cellular processes",
     "organism": "hsa", "gene_count": 86, "score": 1.0},
    {"id": "hsa04210", "name": "Apoptosis", "category": "Cellular processes",
     "organism": "hsa", "gene_count": 136, "score": 0.6231}
  ],
  "message": "ok",
  "meta": {"query": "p53", "limit": 20, "exact": false, "count": 2},
  "error": null
}
```

#### 边界与约定

* **空结果不是错误**：返回 `200` + `data: []`。
* `q` 少于 2 字符、`limit` 越界 → `422 VALIDATION_ERROR`。
* **没有 `offset`**：BM25 的分数随批次变化，翻页后同一实体的 `score` 不可比较；
  这个接口的用途是"选一条去看图"，不是浏览全库。
* **多词查询是 OR 召回**：`cell cycle` 会切词后 OR 连接，只要命中任一 token 就返回，
  命中 token 越多分数越高。因此"看起来无关"的结果可能只是部分命中，属预期行为。
* **缓存**：结果是进程级缓存（TTL 120s）。绕过 Service 的批量导入
  （`python -m sources.kegg`）会**重建 FTS 索引**，但不会清应用层检索缓存；
  导入后可重启服务或调用 `SearchService.invalidate()` 立即生效。

#### 导入语料（P0 数据前置）

```bash
# 单条
python -m sources.kegg hsa04115

# 批量：拉该物种全部通路，成功导入 40 条为止；已有拓扑跳过
python -m sources.kegg --list-organism hsa --limit 40 --skip-existing --no-proxy
```

* `--max-nodes 400`：单图节点上限，`hsa01100` 这类全局总图（数千节点）会被跳过；
* `--delay 0.5`：批量请求间隔，KEGG 会限流（连续请求常见 `WinError 10054`）；
* `--no-proxy`：代理拦截 `rest.kegg.jp`（返回 `502 Tunnel connection failed`）时直连；
* 导入结束会打印「导入 / 已有跳过 / 过大跳过 / 失败」四项汇总，并重建 FTS 索引。

---

### 3.12 检索结果图（相关性守恒）

`GET /api/viz/search-graph`

把**一次检索的结果集**渲染成网络图：节点是命中的通路，边是通路之间的**基因重叠度**
（Jaccard）。与 [3.10 通路网络图](#310-通路网络图拓扑--布局) 的区别是它天然带
**多个相关性分数**——因此可以真正检验「相关性守恒」：越相关的通路，点越大、
越不透明、越晚绘制（压在上面）、越优先拿到文字标签。

节点集不是简单的 top-k：先从检索取 `pool` 条候选，再用 **MMR**（λ=0.6）在
"相关性"与"基因层面不重复"之间做贪心取舍，挑出 `limit` 个。详见
[MMR 子图选择](#mmr-子图选择p12)。

#### 请求参数

| 参数 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `q` | string | 必填 | 检索词，2–200 字符；结果集（召回池）经 MMR 后成为节点集 |
| `limit` | int | `12` | 画多少条通路（2–40），即视觉容量 `K_vis` |
| `pool` | int | `30` | 召回池大小（2–50）。必须显著大于 `limit`，否则 MMR 没有选择余地 |
| `mmr` | bool | `true` | 关闭后退回纯相关性 top-k，便于对照 |
| `lambda` | float | `0.6` | 相关性权重 λ：1 等于 top-k（与 `mmr=false` 选出**同一批**节点），0 等于纯多样性（0–1） |
| `redundancy_floor` | float | `0.2` | 重复下限：Jaccard 低于它不计入冗余惩罚（0–1，不含 1） |
| `min_similarity` | float | `0.08` | 连边阈值：两条通路基因集合的 Jaccard 下限（0–1） |
| `label_top_n` | int | `20` | 标签名额（按相关性取 Top-N） |
| `iterations` | int | `120` | 力导向迭代上限（10–500） |
| `bundle` | float | `0.0` | 边捆绑强度（0–1）。0 = 关闭、连线是直线；0.3–0.6 把同一对分组之间的连线拉成互相靠拢的曲线。**只改 trace 的绘制坐标**，`edges` 里的 `source`/`target` 不变；启用后 `stats.edge_bundle.applied=true`，且 `crossings_per_1k_pairs` 等布局指标仍只描述直线骨架 |
| `on_bad_layout` | string | `degrade` | 布局质量门不达标时：`degrade`（无任何边时改出相关性排序条形图）/ `report`（保留网络图，只写 warnings） |
| `stable` | bool | `true` | 复用上一次布局（增量布局）。关掉则每次从头布局 |

> ⚠️ `lambda` 是 Python 保留字，用 `requests` 传参要写成
> `params={"lambda": 0.6}` 或 `**{"lambda": 0.6}`，不能写 `lambda=0.6`。

> 连边阈值 `0.08` 是实测定出来的：`0.15` 时 `cell` 只剩 2 条边、14 个连通分量
> （一屏孤点，等于没画）；`0.05` 开始出现"只共享一两个基因"的跨家族噪声边。
>
> ⚠️ `redundancy_floor` 必须**高于** `min_similarity`。两者量的是两件事：
> 0.08 是"结构上有关联"（要连边），0.2 是"信息上重复"（要去重）。若把 floor
> 设得比连边阈值还低，去重会把边一起消掉 —— 实测 `floor=0` 时 `pathway`
> 从 13 条边掉到 2 条、9 个孤点。

#### 成功响应 `200`

```json
{
  "success": true,
  "data": {
    "chart_type": "network",
    "mode": "2d",
    "data": {
      "nodes": [
        {"id": "hsa04210", "label": "Apoptosis", "kind": "pathway",
         "x": 916.0, "y": 544.01, "degree": 1, "score": 1.0,
         "size": 22.0, "opacity": 1.0, "z_order": 1, "label_shown": true},
        {"id": "hsa04215", "label": "Apoptosis - multiple species", "kind": "pathway",
         "x": 44.0, "y": 95.99, "degree": 1, "score": 0.9678,
         "size": 6.0, "opacity": 0.35, "z_order": 0, "label_shown": true}
      ],
      "edges": [
        {"source": "hsa04210", "target": "hsa04215",
         "relation": "gene_overlap", "subtype": "Jaccard 0.18"}
      ]
    },
    "encoding": {"x": "x", "y": "y", "label": "label", "group": "kind",
                 "title": "检索「apoptosis」的相关通路", "layout": "auto",
                 "label_policy": "top_relevance", "salience_method": "relevance"},
    "stats": {
      "node_count": 2, "edge_count": 1, "labelled": 2,
      "salience_method": "relevance", "salience_status": "degenerate",
      "salience_spearman": null, "nodes_without_score": 0,
      "selection": "mmr", "pool_size": 2, "selected": 2,
      "mmr_lambda": 0.6, "mmr_threshold": 0.0, "mmr_redundancy_floor": 0.2,
      "mmr_stop_reason": "exhausted", "mmr_effective": false,
      "mmr_topk_overlap": 2, "mmr_dropped": 0,
      "diversity_before": 0.18, "diversity_after": 0.18, "distinct_scores": 2,
      "relevance_min": 0.9678, "relevance_max": 1.0, "source": "retrieval",
      "quality_status": "ok", "quality_severity": 0.0, "quality_issues": [],
      "stress": 0.0, "stress_coverage": 0.0, "components": 2,
      "layout_stability": "fresh", "prior_matched": 0, "drift_budget": 0.15,
      "drift_cost": null, "drift_worst": null, "drift_matched": 0,
      "drift_added": 0, "drift_removed": 0, "drift_within_budget": null
    },
    "warnings": [
      "只有 2 个节点，样本不足以计算秩相关（映射仍按相关性单调生效，只是不给分数）。",
      "候选池只有 2 条，不超过要画的 4 个节点，MMR 没有可选余地，结果等同按相关性取 top-k。"
    ]
  },
  "message": "rendered",
  "meta": {"query": "apoptosis", "limit": 4, "pool": 4, "hits": 2, "selected": 2},
  "error": null
}
```

#### MMR 子图选择（P1.2）

**问题**：检索天然聚集。一个 query 打到 `apoptosis`，前 8 条可能全是
`Apoptosis` / `Apoptosis - fly` / `Apoptosis - worm` 这类同族条目。按分数截断
top-k，画出来是一坨几乎同名的点——信息量接近零，而图的容量是稀缺资源。

**机制**：Maximal Marginal Relevance 贪心选择：

```
MMR(p) = argmax_{p ∈ R\S} [ λ·r(p) − (1−λ)·penalty(p) ]
penalty(p) = max(0, max_{s∈S} sim(p,s) − floor) / (1 − floor)
```

* `r(p)`：检索分数（本仓的 `rank()` 已把本批最高归一为 1.0，天然在 `[0,1]`）；
* `sim`：基因集合 Jaccard；
* `λ=0.6` 偏相关性，`λ=1` 严格退化为 top-k，`λ=0` 为纯多样性；
* `floor=0.2`：**只惩罚近重复**。设 0 得到教科书版 MMR，但它会和连边阈值打架。

**三个实测出来的修正**（不看数据一定踩）：

1. **不能对 `r` 做 min–max。** 把本批最低分压成 0 会让"最不相关"被读成"完全
   不相关"，而 MMR 的判据是 `sim > 1.5r`（λ=0.6）——`r=0` 时任何非零重叠都
   被判成纯冗余。事故现场：`dna repair` 池里 4 条全是 DNA 修复家族，top-k 取 4 个
   / 6 条边，加 min–max 后**只剩 1 个节点、0 条边**。
2. **`floor` 必须高于 `min_similarity`。** 否则"去重"把"连边"一起消掉，
   12 个节点里 9~10 个孤点。而且 λ 不是连续旋钮而是双稳态：λ=0.9 保 8 条边，
   λ=0.8 直接塌到 2 条，0.6~0.8 之间几乎没有区别——调 λ 治不了病。
3. **第一个节点无条件入选。** τ 的语义（边际收益不足）对空集不成立；τ 的上界
   也卡在 λ（`τ > λ` 直接 422），否则会产出空图。

**`stats` 里的 MMR 字段**

| 字段 | 含义 |
|---|---|
| `selection` | `mmr` / `top_k`（关闭时） |
| `pool_size` | 召回池大小（`max(pool, limit)`） |
| `selected` | 实际选中的节点数 |
| `mmr_effective` | **MMR 是否真的改变了输出**：选中集合 ≠ 按分数降序的前 N 个 |
| `mmr_topk_overlap` | 与 top-k 的交集大小；等于 `selected` 说明没起作用 |
| `mmr_stop_reason` | `k_reached` / `below_threshold`（边际收益不足，提前停）/ `exhausted`（池子不够大）/ `empty` |
| `diversity_before` / `diversity_after` | 全池 / 子集的平均两两 Jaccard；`null` 表示不足 2 个节点（无对可比 ≠ 完全不相似） |
| `distinct_scores` | 池内不同分数的个数。远小于 `pool_size` 说明 BM25 大量并列，此时选择主要由基因重叠度驱动 |
| `mmr_dropped` | 被 MMR 挤掉的候选数 |

`mmr_effective=false` 不是故障，而是诚实结论：池子不够大、相似度全为 0、
或分数阶梯足够陡时，MMR 与 top-k 结果完全相同——**此时不该宣称做了去重**。

#### 相关性守恒：`stats` 的三个字段

| 字段 | 取值 | 含义 |
|---|---|---|
| `salience_method` | `relevance` / `degree` | 有分数按相关性编码；无分数才退回按度数 |
| `salience_spearman` | 数值 / `null` | `rank(score)` 与 `rank(视觉显著性)` 的秩相关，验收线 **0.80** |
| `salience_status` | `ok` / `degenerate` / `violated` | 见下 |

* **`ok`**：守恒成立（实测多数查询为 `1.0`）；
* **`degenerate`**：**测不出**，不是失败。两种原因分开表述：分数全部相同（映射真的
  退化成统一尺寸），或节点数 < 3（映射正常但算不出相关系数）；
* **`violated`**：某个视觉通道方向反了（例如"越不重要越显眼"），或秩相关跌破 0.80。
  此时 `warnings` 会明确提示**不要**按点的外观判断相关性强弱。

守恒的判定是**两层**的：逐通道逐对单调性（硬门禁，方向错即失败）+ 加权 Spearman
（软指标，抓"方向都对但顺序局部错乱"）。只用加权指标会漏：尺寸权重占绝对多数时，
把透明度整体反向，Spearman 依然达标。

#### 布局稳定性（P1.4）

**问题**：同一句话问两次，图长得不一样。用户不会读代码，只会认为"数据变了"。

实测（91 条语料）把原因分成两件事，**都不是"力导向有随机性"**：

| 变化 | 漂移（中位位移 / 画布对角线） |
|---|---|
| 完全相同的输入重跑 | **0.0**（力导向本来就是确定性的） |
| 节点数组**倒序**（BM25 并列时上游顺序会变） | **0.32–0.46** |
| `limit` 12 → 13（多一个节点） | **0.16–0.45** |
| 上述两种变化 + P1.4 措施 | **0.003–0.023** |

**措施**

1. **顺序无关**：布局前按节点 id 规范化排序。力导向对初始条件敏感，而数组顺序
   会随 BM25 并列、SQLite 执行计划、MMR 的 tie-break 变化；
2. **增量布局**（`stable=true`，默认）：用上一次的坐标当种子，只做 48 轮低温
   （T=0.03）微调；新增节点落在**邻居质心**，再沿背离中心的方向退开，直到不与任何
   已知节点重叠（质心直接落点会贴在邻居身上，或在两个相邻邻居的边中间）；
3. **兜底**：上一次布局覆盖不到 50% 的节点时不做增量，直接重建并说明原因。

**`stats` 里的稳定性字段**（键集合恒定，无条件时值为 `null`）

| 字段 | 含义 |
|---|---|
| `layout_stability` | `fresh`（没有上一次）/ `incremental`（沿用了）/ `rebuilt`（有上一次但没用上）/ `not_applicable`（降级为条形图） |
| `prior_matched` | 上一次布局里对上的节点数 |
| `drift_cost` / `drift_worst` | 位移中位数 / p90，均按画布对角线归一 |
| `drift_matched` / `drift_added` / `drift_removed` | 可比的 / 新增的 / 消失的节点数 |
| `drift_within_budget` | `drift_cost ≤ drift_budget` |
| `drift_budget` | 预算，固定 `0.15` |

**代价要说清**：增量布局用"忠实度"换"稳定性"。实测 `limit` 从 12 加到 14 时，
增量布局的 stress 比全新布局高 0–0.15（`pathway` 0.32 vs 0.18）—— 老位置编码的是
旧图的距离关系，局部松弛改不动它。两者都仍在质量门阈值内；需要最佳画质时用
`stable=false`。

#### 边界与约定

* 检索无命中 → `404 NOT_FOUND`（没有可画的图；空数组不是一张图）；
* 只命中 1 条 → `200`，`stats.node_count=1`，并在 `warnings` 说明"没有可以连线的对象"；
* 命中的通路都没有基因注释（KGML 未导入）→ `200`，无边，`warnings` 说明原因是缺注释；
* `pool ≤ limit` → `200`，池被抬到 `limit`，`mmr_effective=false`，`warnings` 说明
  "MMR 没有可选余地"（不静默装作做过）；
* MMR 把子集相似度压到连边阈值以下 → `200`，`stats.edge_count=0`，`warnings` 建议
  调高 `redundancy_floor` 或设 `mmr=false`。这是"信息多样性换结构可读性"的固有代价，
  不是 bug。⚠️ 这条归因只在 `min_similarity` 处于默认档（≤ 0.10）时给出：用户显式调高
  阈值时，边消失的原因是阈值本身，把责任推给 MMR 会让人越调越远；
* 布局默认 `auto`：这里的节点是通路，没有 KGML 坐标可用，所以实际走力导向；
  "相似的通路靠在一起"本身就是按边权收敛的结果，用坐标种子反而会把语义邻近打散；
* **布局稳定性（P1.4）**：同一查询（`limit` 变化也算）第二次渲染会沿用上一次的
  坐标，`stats.layout_stability="incremental"`、`stats.drift_cost` 给出位移；
  快照只存在进程内（单 worker 有效），`stable=false` 可强制全新布局；
* **布局质量门（P1.3）**：指标越界时先重排（1.6× 迭代的力导向），仍不达标且
  **一条边都没有**、又存在可排序的量 → 降级为 `chart_type="bar"` 的相关性排序条形图
  （`stats.degraded_from="network"`，`stats.ranking` 说明排序口径）。`on_bad_layout=report`
  可保住网络图。有边但画得差**不会**降级 —— 换条形图会丢掉拓扑；
* 找不到可排序的量（无分数、度数全 0）→ 不降级，保留孤点图 + `no_edges` 解释。
  条形图在这里会是一排等长条，比孤点图更有欺骗性。

```bash
curl -s 'http://localhost:8000/api/viz/search-graph?q=signaling&limit=12&pool=30'
```

```bash
# 对照实验：关掉 MMR，看 top-k 原本会画出什么
curl -s 'http://localhost:8000/api/viz/search-graph?q=signaling&limit=12&mmr=false'
```

### 3.13 大规模图社区视图（语义缩放第一层）

```
POST /api/viz/large-graph
```

把大图聚合成社区视图，并同时返回**可展开簇索引** —— 语义缩放（远景看社区、
近景看通路）的服务端一半。5 000 节点的力导向是 O(n²) 斥力 + O(E²) 交叉统计
（实测 56 s），而且画出来是一团毛球；这里先用 Louvain 检出社区、压成
≤ `max_nodes` 个超节点，再复用 `build_network_spec` 的布局与质量门。

**请求体**

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `nodes` | array | 必填 | 每项至少含 `id`，可选 `label` / `score` / `genes`；上限 20 000 |
| `edges` | array | `[]` | 每项含 `source` / `target`，可选 `weight`；上限 200 000。`weight` 省略或 `null` 按 1 处理；**必须是有限非负数**，`inf` / `nan` / 负数 / 非数值一律 422 |
| `max_nodes` | int | 150 | 超节点数上限（1–1 000），超出的社区并入「其他社区」 |
| `max_edges` | int | 450 | LOD 保留的边数（0–20 000），按权重降序截断 |
| `zoom` | enum | `community` | `community` 聚合出簇；`node` 不聚合，只做 LOD |
| `resolution` | float \| `"auto"` | `auto` | Louvain 分辨率 γ。`auto` 在 0.25/0.5/1/4/16 上选「划分最稳定」的那个；给正数则直接用 |
| `bundle` | float | 0 | 边捆绑强度（仅 `zoom=node` 生效） |
| `title` / `iterations` | — | — | 标题、力导向迭代上限（10–500） |

**响应**

```json
{
  "success": true,
  "data": {
    "spec": { "chart_type": "network", "data": { "nodes": [], "edges": [], "traces": [] },
              "stats": { "n_total": 5000, "n_shown": 40, "cluster_count": 40,
                         "community_modularity": 0.9713, "louvain_levels": 3,
                         "louvain_resolution": 1.0, "louvain_resolution_policy": "auto",
                         "louvain_plateau_width": 4.159, "louvain_candidates": 5,
                         "aggregation_applied": true, "zoom_level": "community",
                         "cache_status": "miss" } },
    "clusters": [
      { "id": "cluster_0", "community": 0, "label": "社区 0（125 节点）",
        "member_count": 125, "member_ids": ["n00000", "..."], "x": 462.1, "y": 215.3 }
    ]
  },
  "meta": { "n_total": 5000, "n_shown": 40, "cluster_count": 40, "expandable": 40 }
}
```

| 簇字段 | 为什么需要它 |
|---|---|
| `id` | 与 `spec.data.nodes` 里的超节点 id 同源，hover 到的点可直接反查 |
| `member_ids` | 前端已持有全量图，自行筛子图；不重复回传 5 000 个节点副本 |
| `x` / `y` | 超节点在父图坐标系里的像素位置 —— 展开动画的起点，没有它只能瞬移 |

`stats.community_modularity` 是本次划分的加权模块度 Q（0–1），
`stats.louvain_levels` 是实际跑了几层聚合。两个字段都是**判断聚合值不值得信**
的依据：Q 接近 0 说明社区结构很弱，这张聚合图不比随机分块更有信息（详见
§7.16）。

γ 有三个伴随字段，缺一不可：

| 字段 | 含义 |
|---|---|
| `louvain_resolution` | 实际使用的 γ（`auto` 时是自动选中、且**已真实跑过**的那一档） |
| `louvain_resolution_policy` | `auto` / `fixed` / `none`（小图直通，没跑 Louvain） |
| `louvain_plateau_width` | 该划分在候选阶梯上连续不变的对数跨度；`0` 表示只有一档命中，说明划分对 γ 很敏感 |
| `louvain_candidates` | 扫了几档 γ（`auto` 为 5，`fixed` 为 1） |

⚠️ `louvain_resolution` 单独看没有解释力：0.5 和 16 都可能是"正确"的划分。
必须配合 `louvain_plateau_width` 读 —— 宽平台说明这是图里真实存在的尺度，
单点命中说明换一档 γ 就散架。也正因为 γ 是模型参数而非可观测量，本端点
**不声称**社区数等于"真实的社区个数"。

**退化划分：不会返回单点图**

「最宽平台」有个坑：无社区结构的图（随机图、纯相似度矩阵）在低 γ 下会把
全图合并成 **1 个社区**，而 0.25 / 0.5 连续两档都是同一划分 → 拼出最宽平台
→ 被选中。5 000 个节点因此被画成 1 个点、0 条边，看起来像加载失败。

现在的处理分两层：

1. **候选池排除退化划分**：只有 1 个社区（全塌）或每节点一个社区（全散）的
   划分不参与平台竞争；只有全部候选都退化（完全图、无边图）时才退回全体。
2. **回退兜底**：若最终划分仍只有 1 个社区，端点不返回单点图，而是自动改成
   节点级视图 —— `aggregation_applied=false`、`zoom_level="node"`、
   `clusters=[]`，并在 `warnings` 首条说明"没有检测到社区结构"。即使调用方
   显式传了会塌缩的 γ（如 `resolution=0.5`）也如此。

```json
// 5 000 节点随机图，修复前 vs 修复后
// 修复前：n_shown=1  edge_count=0   cluster_count=1   Q=0
// 修复后：n_shown=10 edge_count=45  cluster_count=10  Q=0.2523  γ=1.0
```

`auto` 会多跑 4 次全图 Louvain（5k 图端到端约 0.7 s；传固定 γ 约 0.35 s）。
对延迟敏感或需要复现历史划分时传固定 γ（例如 `"resolution": 1.0`）。

`zoom=node` 或小图直通时 `clusters` 为空：没有聚合就没有第二层。

### 缓存（两级，默认进程内 / 可切 Redis）

同一份图会被反复提交：从展开视图退回社区层、社区/节点视图切换、多人看同一张图。
这些请求的结果**逐字节相同**，所以端点带了两级缓存
（`viz/large_graph_cache.py`）：

| 级别 | 命中条件 | 省掉 |
|---|---|---|
| 划分 | 图不变 + γ 策略不变 | 5 次全图 Louvain（5k 图约 0.55 s） |
| 结果 | 图不变 + **全部**渲染参数不变 | 其余全部 |

`stats.cache_status` 说明本次结果怎么来的：

| 值 | 含义 | 5k 图 HTTP 端到端 |
|---|---|---|
| `hit` | 整份结果复用 | 0.16–0.26 s |
| `partial` | 划分复用、结果重算（如只改了 `max_nodes` / `title`） | 0.34 s |
| `miss` | 全部重算（含约 50 ms 图指纹） | 0.8–0.9 s |
| `off` | 未启用缓存（直接调库函数时） | — |

缓存 key 是图的 blake2b 指纹，覆盖影响渲染的节点字段（`id`/`entry_id`、`label`/
`name`、`kind`/`node_type`、`x`、`y`、`score`）与全部边。**`genes` 不参与** ——
它不进渲染（hover 只有 label / kind / degree / score），改它不会让缓存失效。

缓存**不改变输出**：同一份输入，带缓存与不带缓存的 `spec` / `clusters` / `stats`
逐字段相同（只有 `cache_status` 不同），
`tests/test_large_graph_cache.py::test_cache_does_not_change_output` 钉住了这一点。

默认是**进程内**缓存：TTL 15 分钟、上限 32 条划分 + 8 条结果（约 2.3 MB）。
多 worker 部署时每个进程各一份、命中率按 worker 数摊薄。要让 worker 之间共享，
设 `PATHWAYPILOT_REDIS_URL` 并安装 `redis` 客户端（可选依赖）：

```bash
python -m pip install redis                 # 可选依赖；不装则自动降级为进程内
export PATHWAYPILOT_REDIS_URL=redis://127.0.0.1:6379/0
```

此时后端换成 `RedisLargeGraphCache`：key / 值经 pickle 存 Redis（结果集约 75 KiB，
往返约 1.2 ms），过期交给服务端的 `EX`。**Redis 连不上就降级为进程内并打 warning**
—— 缓存故障不该让服务起不来。接口与本地版完全一致，端点与客户端无需改动（响应
里也不会出现新字段：`cache_status` 的取值集合不变）。

⚠️ 客户端是注入的，`viz/` 不 import `redis`；`RedisLargeGraphCache` 只要求
`get / set(ex=) / delete / scan_iter` 四个方法。序列化用 pickle，因此 Redis 实例
必须与写入方同等可信（能与 Redis 交互的人等于能在进程内执行代码）。要与不受信方
共用实例时，应改用 JSON。

```bash
curl -s -X POST http://localhost:8000/api/viz/large-graph \
  -H 'Content-Type: application/json' \
  -d '{"nodes":[{"id":"n1","score":0.9}],"edges":[{"source":"n1","target":"n2"}],"max_nodes":150}'
```

展开某个簇：前端用 `member_ids` 筛出子图，交给 `POST /api/viz/render`
（`chart_type=network`）渲染节点级视图。本端点不保存跨请求的父图状态。

交互演示见 `demo/semantic_zoom.html`（`/demo/semantic_zoom.html`）：点击超节点
展开、缩放跨过阈值自动展开、面包屑返回全局，`?expand=cluster_3` 可深链到某个簇。

---

## 4. 错误码说明

### 4.1 错误码表

`error.code` 是**机器可读**的稳定标识，`error.status` 与 HTTP 状态码一致。

**当前端点实际会返回的：**

| `code` | HTTP | 触发条件 | 客户端建议动作 |
|---|---|---|---|
| `NOT_FOUND` | 404 | 目标基因不存在（按 id 或按 symbol 查询、更新、删除）；通路不存在（`/api/viz/network/{id}`）；检索无命中导致无法成图（`/api/viz/search-graph`） | 提示不存在；删除场景可视为「已达成」 |
| `VALIDATION_ERROR` | 422 | ① 入参校验失败（缺必填、超长、分页参数 `limit`/`offset` 越界、检索 `q` 少于 2 字符或 `limit` 超过 50、id 非整数、请求体含未知字段）<br>② 主键格式非法（无法转 int）<br>③ 可视化数据非法（`padj` 越界、矩阵不矩形、坐标非数值、`iterations` 越界） | 修正请求后重试，**不要**盲目重试 |
| `SERVICE_ERROR` | 500 | 未预期的服务端异常（兜底） | 记录并上报；稍后重试 |

> ⚠️ **分页错误面（来自本次「服务层/路由层分页打通」）**：`GET /api/genes` 的 `limit`/`offset` 由路由层 `Query(ge=1, le=200)` / `Query(ge=0)` 钉死，**越界即 422 `VALIDATION_ERROR`**，不会进入业务逻辑（响应见 [4.3](#43-排错示例) 的 422 示例，错误字段为 `query.limit` / `query.offset`）。
> 仓储层 `BaseRepository.paginate` 另有 `limit≥1` / `offset≥0` 的 `ValueError` 防御，但正常经路由调用时已被 FastAPI 前置拦截；若绕过路由直接调服务，`@service_error_handler` 会将其兜底为 500 `SERVICE_ERROR`。
> 分页是**成功路径**变更：`total` / `page` / `pages` 现随 `data` 信封返回，不引入新错误码，详见 [3.2](#32-分页查询基因列表)。

> ⚠️ **可视化 / Skill 错误面**：`/api/viz/render`、`/api/viz/network/{id}`、
> `/api/viz/search-graph` 与 `/api/skills/execute` 的参数问题（未知 `chart_type`、
> 矩阵不矩形、3D 坐标不足、未知能力名、缺必填 `data`、`layout` / `iterations` /
> `min_similarity` / `lambda` / `redundancy_floor` 越界）统一返回 `422 VALIDATION_ERROR`；`/api/viz/network/{id}`
> 的通路不存在、`/api/viz/search-graph` 检索无命中，均返回 `404 NOT_FOUND`；
> 未预期的服务端异常兜底为 `500 SERVICE_ERROR`。
> 用户的大模型 Key 不经过本服务，不存在与 Key 相关的错误码。
>
> **数值列的合法性检查（422，不是"画出来就算完"）**：
>
> | 字段 | 规则 | 为什么 |
> |---|---|---|
> | `data.padj`（volcano） | 必须落在 `[0, 1]` 且有限 | 负数 / >1 只可能是传错列（把 log2FC 或 `-log10(padj)` 当 padj）；旧实现会把它夹到 `1e-300`，在图顶画出一个"极显著但不显著"的灰点 |
> | `data.padj == 0` | 允许 | 浮点下溢的真实情形；按 `1e-300` 处理（y=300），并在 `warnings` 里说明有多少个点被抬到图顶 |
> | `data.log2FoldChange` | 必须有限 | `NaN` / `Infinity` 会变成 `null` 坐标，点在图上"无处可落" |
> | `data.matrix`（heatmap） | 每格为数值或 `null` | `null` = 缺失值，以空白格渲染（**不补 0**）；非数值（如 `"x"`）→ 422 |
> | `data.coords`（embedding） | 每格必须是数值 | 字符串坐标会画出分类轴乱点，必须 422 |
> | `encoding.iterations`（network） | `10–500` | 与 `render_network` 能力、network 路由的约束一致；此前经 `encoding` 可绕过，能传 `100000` 锁死 CPU |

**已在异常体系中定义、但当前没有任何端点会返回：**

| `code` | HTTP | 说明 |
|---|---|---|
| `CONFLICT` | 409 | 资源冲突（如唯一约束）。`ConflictError` 已定义，暂无调用点 |
| `ACCESS_DENIED` | 403 | 权限不足。需要 `auth/` 落地后才会出现，见 [2.2](#22-路线图上的方案尚未实现) |
| `INVALID_TOKEN` | 401 | 令牌非法/过期。同上，属规划中 |

### 4.2 错误信封结构

```json
{
  "success": false,
  "data": null,
  "message": "gene not found: '999'",
  "meta": {},
  "error": {
    "code": "NOT_FOUND",
    "detail": {},
    "status": 404
  }
}
```

* `detail` 对普通业务错误是空对象 `{}`；
* **入参校验失败**时 `detail.errors` 是 FastAPI/Pydantic 的错误列表；
* 500 响应**不会**回传 traceback（只给 `SERVICE_ERROR` + 通用 message）。

### 4.3 排错示例

**404 —— 目标不存在**

```bash
curl -s http://localhost:8000/api/genes/999
```

```json
{
  "success": false,
  "data": null,
  "message": "gene not found: '999'",
  "meta": {},
  "error": { "code": "NOT_FOUND", "detail": {}, "status": 404 }
}
```

**422 —— 路径参数类型不对**（注意 `detail.errors[0].loc` 指向 `path`）

```bash
curl -s http://localhost:8000/api/genes/abc
```

```json
{
  "success": false,
  "data": null,
  "message": "request validation failed",
  "meta": {},
  "error": {
    "code": "VALIDATION_ERROR",
    "detail": {
      "errors": [
        {
          "type": "int_parsing",
          "loc": ["path", "gene_id"],
          "msg": "Input should be a valid integer, unable to parse string as an integer",
          "input": "abc"
        }
      ]
    },
    "status": 422
  }
}
```

**422 —— 请求体缺字段**（`loc` 前缀为 `body`，可能一次返回多条）

```bash
curl -s -X POST http://localhost:8000/api/genes \
  -H 'Content-Type: application/json' \
  -d '{"symbol": ""}'
```

```json
{
  "success": false,
  "data": null,
  "message": "request validation failed",
  "meta": {},
  "error": {
    "code": "VALIDATION_ERROR",
    "detail": {
      "errors": [
        {
          "type": "string_too_short",
          "loc": ["body", "symbol"],
          "msg": "String should have at least 1 character",
          "input": "",
          "ctx": { "min_length": 1 }
        },
        {
          "type": "missing",
          "loc": ["body", "name"],
          "msg": "Field required",
          "input": { "symbol": "" }
        }
      ]
    },
    "status": 422
  }
}
```

> 注意本服务的 422 也用统一信封，而**不是** FastAPI 默认的 `{"detail": [...]}`。
> 只按 `detail` 解析的客户端在这里会取不到东西，请统一读 `error.code`。

---

## 5. 维护约定

改动 API 时请同步维护本文件与 OpenAPI 元数据，否则文档会与实现悄悄分叉：

| 你改了什么 | 需要同步的地方 |
|---|---|
| 新增/修改端点 | 路由装饰器的 `summary` / `description` / `tags` / `response_description` / `responses`，以及本文件第 3 节 |
| 文档文案或响应示例 | `app/routes/genes_docs.py`（markdown 说明 + JSON 示例都是**数据**，集中在这个模块）与本文件 |
| 新增/修改字段 | Pydantic 模型的 `Field(description=..., examples=[...])` 与本文件的字段表 |
| 新增错误码 | `base_service.py` 的异常类 + 本文件 4.1 的错误码表 |
| 信封结构变化 | `utils/response.py` 与 `app/openapi_models.py`（两者字段名由 `tests/test_api_docs.py` 钉住） |

这些约束并非只靠自觉：`tests/test_api_docs.py` 会断言
① 每个操作都有 `summary`/`description`/`tags`/`response_description`；
② 每个请求/输出模型字段都有 `description`；
③ 信封模型与 `utils/response.ApiResponse` 的字段名一致；
④ 文档里的示例值能真正通过模型校验。
漏写文档会让测试变红 —— 文档与代码一起被门禁保护。

### 5.1 已知框架约束：OpenAPI 里的示例看不到 `null`

`/docs` 与 `/openapi.json` 中，响应示例里的 **`null` 值会被 FastAPI 剥掉**。
原因是 `fastapi/openapi/utils.py` 的 `get_openapi()` 结尾对整个文档执行了：

```python
jsonable_encoder(OpenAPI(**output), by_alias=True, exclude_none=True)
```

后果：成功示例看不到 `"error": null`，失败示例看不到 `"data": null`，
`DELETE` 成功示例看不到 `"data": null`。这是**框架行为，无法通过配置关闭**。

对读者没有实际影响 —— 运行时响应始终包含全部五个键。若需要逐字精确的报文，
以本文件的示例为准（本文件是独立 markdown，字符串不受该行为影响），
或直接看路由 `description` 里的 JSON 代码块。
