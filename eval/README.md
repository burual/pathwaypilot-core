# 检索评测集（50 query 人工标注）

这套工件的唯一目的：让"检索变好了"这句话可以被证伪。当前 91 条通路语料下，
任何自称"排序优化"的改动都必须在这份 qrels 上跑出可复现的 nDCG 差异，否则
就是自己跟自己比。

```
queries.jsonl   50 条查询（人工撰写，8 个分层）
build_pool.py   造候选池 + 导出 BM25 基线 run
serve.py        标注服务：把页面挂在 HTTP 上，每次打分直接写盘
store.py        标注状态的唯一真相源（进度、校验、原子写盘）
assistant_labels.py 助手生成的代理标注判据（**不是人工金标**）
label.html      标注页（由 serve.py 提供，也可双击但无法自动落盘）
label_data.js   由 build_pool.py 生成，供 label.html 读取
qrels.jsonl     定稿的标注（入库）
labels.json     标注过程状态（机器文件，不入库）
metrics.py      nDCG@k / Recall@k / MRR@k / MAP@k
bench_render.py 渲染 p95 基准（布局 + 度量 + 质量门，可复跑）
bench_bundle.py 边捆绑基准（束内中点离散度 / 偏离弦 / 耗时，可复跑）
sample_gold.py  分层抽 20 条做第二意见复核（只出审阅表，不判等级）
gold_review.py  AI 第二意见定级 → gold.jsonl（**不是人工金标**）
runs/bm25.jsonl 当前 BM25 的 top-50（改进前的对照基线）
```

## 1. 生成候选池

```bash
python -m eval.build_pool
```

产出 `pool.jsonl`（50 × 14 = 700 个候选）、`label_data.js`、`runs/bm25.jsonl`。

> 改了检索实现后要重跑：池子里的 `bm25_rank` 会过期。**qrels 不受影响**，
> 因为标注的是"这条通路与这个查询有多相关"，与谁把它排上来无关。

## 2. 标注

```bash
python -m eval.serve          # 起服务并自动打开浏览器（127.0.0.1:8901）
python -m eval.serve --status # 只看进度，不起服务
```

**每点一次等级就写一次磁盘**（`eval/labels.json` + `eval/qrels.jsonl`），关页面、
换浏览器、断网都不影响进度。页面右上角显示连接状态：

| 显示 | 含义 |
|---|---|
| `● 已连接，每次打分直接写入 eval/qrels.jsonl` | 正常，可以放心标 |
| `○ 未连服务，标注只存浏览器` | 双击打开的 `file://` 页面；跑上面的命令再刷新 |
| `⚠ 写盘中断` | 服务被关掉了；重启服务并刷新，进度不会丢 |

| 键 | 作用 |
|---|---|
| `1` | 不相关：用户不会点开 |
| `2` | 沾边：同一机制家族、上下位概念、只覆盖问题的一小部分 |
| `3` | 就是它：用户点开后会认为"找对了" |
| `j` / `k` | 上下移动 |
| `n` / `p` | 下一条 / 上一条 query |
| `u` | 撤销上一次打分 |

键盘 `1`/`2`/`3` 对应 qrels 里的等级 **0/1/2**（连续三个键，手不用挪）。
再按一次同一个键 = 取消该条。

判据是**用户会不会点开看**，不是字面相似度。举例：

- `q19 how does a cell decide to die after DNA damage`
  → Apoptosis 与 p53 都按 `3`（一个讲结果、一个讲决策），Necroptosis 按 `2`
  （另一种死法，但用户大概率也想看）。
- `q43 fatty acid` → Fatty acid metabolism 按 `3`；Fatty acid elongation 按 `2`
  （太窄，但确实是这个上义词的下位）。
- `q49 autophagy` → 语料里没有自噬通路，**候选全部按 `1`（= 0 分）**。标完在指标里
  会体现为"不可答查询"，单独统计，不混进 nDCG 均值。

`stratum = gene` 的 6 条是**客观标注**：通路含该基因 = 2，不含 = 0，由节点表直接
给出，页面里锁定不可改、也不占人工进度。它们的用途是测召回，不是测排序。

**只看"人工 x / 616 候选"这一行**。上方进度条也只算人工部分——之前把 84 条客观
标注混进去，页头显示"已完成 6/50 条"，看起来像干了不少活，实际人工是 0。

## 3. 算分

标注过程中 `eval/qrels.jsonl` 一直在更新，随时可算：

```bash
python -m eval.metrics --qrels eval/qrels.jsonl --run eval/runs/bm25.jsonl --queries eval/queries.jsonl
```

输出总体 + 分层的 nDCG@10 / Recall@10|20 / MRR@10，以及不可答查询的处理情况。

```bash
# 只输出 JSON，便于写进 CI 或做版本对比
python -m eval.metrics --qrels eval/qrels.jsonl --run eval/runs/bm25.jsonl --json
```

## 4. 三条口径，读指标前必须知道

1. **池偏差**：不在池里的通路一律按 0 计。Recall 被系统性低估，所以这个数
   只能用于**同一份 qrels 下的方法对比**，不能对外宣称"召回率只有 62%"。
2. **不可答查询不进均值**。`autophagy` / `自噬` 的理想 DCG 是 0，硬算会变成
   0/0；当 0 计入均值等于用语料里没有的东西惩罚检索器。它们单独统计
   "是否返回空" —— 对不可答查询，返回 9 条看似相关的结果比返回 0 条更糟。
3. **`n/a` 不是 0**。某个分层一行 `n/a`，意思是"这个分层里没有可算的 query"，
   通常因为该分层的查询在基线里全部零命中 —— 这本身就是一个结论。

## 5. 当前 qrels 的来源是代理标注（⚠️）

人工标注在导出链路上没留下数据，用户选择让助手先按 `queries.jsonl` 里写 query
时留下的 `expect`（目标通路 id + 预期等级）生成训练集。判据写在
`assistant_labels.py`，可审计、可整体覆盖；每行都能追到一条 `expect` 或通路语义判断。

- 622 条人工候选 + 84 条客观标注；等级分布 58×2 / 67×1 / 497×0。
- **不能**用它对外声称"人工标注上的 NDCG 提升"。正式结论前至少抽检 20 条
  query 双盲复核。
- 已做抽检的第二意见（`gold.jsonl`，AI 复核，**仍非人工金标**）：
  ```bash
  python -m eval.sample_gold    # 分层抽 20 条 -> gold_sample.json（只出审阅表，不判等级）
  python -m eval.gold_review    # 独立定级 -> gold.jsonl + gold_manifest.json
  python -m eval.metrics --qrels eval/gold.jsonl --run eval/runs/hybrid.jsonl --queries eval/queries.jsonl
  ```
  `gold_manifest.json` 写明 `reviewer=ai-review` / `is_human_gold=false` 与逐条判据。
  第二意见不读既有 qrels、不抄代理 GOLD，避免退化成抄答案。它在 20 条上比代理
  标注更严格（nDCG@10 0.8012 vs 0.8571），说明标注口径直接影响指标 —— ⚠️ 验收
  表不因此解除，真正的人工双盲复核仍不可省。
- `q19/q23/q24/q25/q26/q28` 的正确答案原本不在候选池里（BM25 零命中且 probe
  没救回来），现在由 `build_pool.py` 里的 `GOLD_EXTRAS` 强制入池；基线 run
  不受影响。

第一版基线（48 条可评分 query）：

| group | n | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|
| ALL | 48 | 0.4373 | 0.4101 | 0.5417 |
| exact | 10 | 0.8697 | 0.6917 | 1.0000 |
| alias | 8 | 0.6307 | 0.5938 | 0.7500 |
| ambiguous | 5 | 0.7839 | 0.7921 | 1.0000 |
| functional | 8 | 0.3204 | 0.4062 | 0.4375 |
| noisy | 3 | 0.2233 | 0.2222 | 0.1667 |
| zh | 8 | 0.0122 | 0.0179 | 0.1250 |
| gene | 6 | 0.0000 | 0.0000 | 0.0000 |

`exact` 的 MRR=1 说明排序没问题；`gene` 的 0 是基因符号没进 FTS 索引；
`zh` 的 0.012 是中文查询连候选都没有。三者对应三种不同修复，看总体均值看不到。

## 6. P2 混合召回：通道与对照

```bash
python -m eval.run_search    # 用生产 SearchService 生成 runs/hybrid.jsonl
python -m eval.metrics --qrels eval/qrels.jsonl --run eval/runs/hybrid.jsonl --queries eval/queries.jsonl
```

`runs/bm25.jsonl`（`build_pool.py` 产出）与 `runs/hybrid.jsonl`（本脚本产出）共用
同一份 qrels，是**同标注对照**；前者只调 `repo.rank()`，后者调完整的
`SearchService.search()`，评的是用户实际拿到的结果。

| 通道 | 修的问题 | 实现位置 |
|---|---|---|
| 中文 → 英文 | `unicode61` 不切中文，提不出 ASCII token | `retrieval/lexicon.py` |
| 别名 / 缩写 | `TGFb` 不是 `TGF-beta` 的前缀 | 同上 |
| 拼写纠正 | `apoptpsis` 差一个字母即零命中 | 同上，编辑距离 ≤1 且候选唯一 |
| 基因符号 | FTS 只索引通路名，2262 个基因符号不参与检索 | `PathwaySearchRepository.rank_by_gene()` |
| RRF 融合 | 多通道分数不可直接相加 | `retrieval/fusion.py`，k=60 |

**只在 ≥2 个通道命中时才做 RRF**；单通道保留原始 BM25 相对分（`score` 的既有
语义），exact 层的 MRR=1.0 因此不受影响。平局时保持输入顺序，即原文通道优先。

分层结果（48 条可评分 query，代理标注）：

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

**反事实检验**：分别只跑 BM25 / 只跑基因通道 / 完整融合，确认每个通道只提升
对应层，exact/ambiguous/functional 不变。词典是通用术语资源，**不使用**
`queries.jsonl` 的 `probe` 字段 —— 那是标注辅助，拿它当检索输入等于作弊。

## 7. 渲染性能基准

```powershell
# 默认 10 / 40 / 150 节点，每档 15 次采样；输出 p50 / p95 / max
python -m eval.bench_render

# 自定义档位与采样数，JSON 输出便于版本对比
python -m eval.bench_render --sizes 10,40,150 --samples 30 --json
```

口径：`build_network_spec` 单次调用（布局 + 度量 + 质量门），不含检索与 HTTP
序列化；确定性合成图走真实 `build_retrieval_graph` 建边。目标 p95 ≤ 300ms。
实测 10/40 节点过线，150 节点 1160ms 未过线 —— 但线上 `/api/viz/search-graph`
的 `limit` 上限是 40，150 只在直接调 viz 层时可达。不做 pytest 绝对耗时断言
（CI 机器差异会 flaky），算法等价性由 `tests/test_viz_perf_equivalence.py` 钉住。

**剩余缺口**：`functional` 层已经过 P2.5 功能短语通道提升到 nDCG@10 0.7252
（见主文档 §7.8）；稠密向量 / 交叉编码器仍未做，本机无模型依赖且网络不通，
等环境可用后再评估。
