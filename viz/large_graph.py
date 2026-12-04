"""viz/large_graph.py — 大规模图的社区聚合 + LOD 预处理层（P3 服务端部分）。

## 为什么要这一层

``build_network_spec`` 的力导向是 O(n²) 斥力 + O(E²) 交叉统计：150 节点约
0.9s（§7.12），5k 节点会直接卡死。但真正的问题不是"算得慢"，而是**5k 个点的
毛球本来就不可读** —— 硬画出来只是把 CPU 烧掉换一张看不懂的图。

§4.3 给出的答案是语义缩放：远景看社区，近景看实体。本模块实现它的服务端部分：

    原始图（5k 节点）── Louvain 社区检测 ──▶ 超节点图（≤ max_nodes）
                                          ──▶ LOD 边抽样（≤ max_edges）
                                          ──▶ build_network_spec（复用 P1 全部质量门）

分辨率 γ 默认自动选（`select_resolution`）：在候选阶梯上取"最宽稳定平台"。
不用「Q 最大」是因为那正是分辨率极限 —— 环形团簇上被错误合并的划分 Q 反而
更高（0.8879 vs 0.8758），argmax Q 会稳定地选错。细节见 `select_resolution`。

**不改渲染器**：``build_network_spec`` 的 P1.1 相关性守恒、P1.3 质量门、P1.4
稳定性都在里面，聚合层只负责"喂给它多少东西"，避免算法分叉。

## 诚实性契约（§4.3 明确要求）

聚合后必须在 ``stats`` 里回传 ``n_total / n_shown / cluster_count /
aggregation_applied``，并在 ``warnings`` 里明说"看到的是聚合视图"。让人以为
"5k 个点都画出来了"比画得慢更糟。

## 零依赖

Louvain 自实现（纯 Python），不引入 networkx/igraph/community。遍历顺序全部
显式排序，保证同一输入两次得到同一划分（P1.4 的可复现要求）。

## 为什么内核用 CSR + 队列（性能）

5k 节点 / 29 636 边的一张图，自动选 γ 要跑 5 次全图 Louvain。朴素 dict 邻接
写法下每次约 380ms（合计 2.3s），拆解后瓶颈很集中：

* 每层 `_build_graph` 都把 29 636 条边重新建一次 dict-of-dict 并逐节点排序；
* `isinstance(node, Mapping)` 走 `typing.Mapping.__instancecheck__`，单次请求
  被调用 28 万次；
* 全量扫描调度要 9–15 轮才能收敛（每轮 5 000 次节点访问，共 4.5 万次）。

对应的三项改动都不改变语义：

1. **CSR + 整数索引**：邻接压成 `offsets / nbrs / weights` 三条数组，节点用
   下标而非字符串 id。同样的划分（6 张基准图上 `_partition_signature` 逐位
   相同），单次快 1.3–1.9 倍。
2. **图只建一次**：`_Graph` 不可变，5 个 γ 共用同一份 level-0 邻接；归一化
   从 8 次降到 1 次，`modularity` / `aggregate` 也复用同一份归一化边。
3. **队列调度**：只把"邻居刚移动过"的节点重新入队，访问次数从 4.5 万降到
   1.5 万（约 3 倍）。这不是近似 —— 队列空时每个节点都满足"无正增益"，仍是
   局部最优；实测在 6 张基准图上选出的 γ 与划分与原实现完全一致，唯一差异点
   （5k 图 γ=0.25）Q 反而更高（0.990065 vs 0.989812，40 社区 vs 39）。

净效果：5k 图自动选 γ 从 2.35s 降到约 0.70s（函数级）；真实 HTTP 端到端
0.73–0.88s，其中约 60ms 是框架与 3.8MB 请求体的解析。

重复请求的复用**不在本模块里**：缓存容器是 `viz/large_graph_cache.py`，
`build_large_graph_layers` 只接受一个注入的 `cache` 参数（默认 `None` = 不缓存）。
本模块因此保持"纯函数 + 无全局状态"，缓存命中与否不改变任何输出。

## 多层聚合为什么要小心

多层 Louvain 的第二层是在"每个社区压成一个超节点"的图上再跑一次局部移动。
这里有一个**必须保留自环**的硬约束：社区内部的边聚合成超节点后不再有端点，
只能记成自环（权重 = 内部边权和，每条边计一次），而超节点的度必须等于成员
度之和，也就是 `外部度 + 2 × 自环权重`。

丢掉自环会同时弄坏两件事：`2m` 从"全图边权"缩成"跨社区边权"，模块度公式里
`γ·Σ_tot·k_i/(2m)` 这个惩罚项随分母一起塌缩，于是两个由单条桥边相连的稠密
社区会得到正的合并增益 —— 实测 4 个块（各 12 节点、内部密度 0.5）+ 3 条桥边
会被合成 1 团。保留自环后同样的图稳定得到 4 个社区。
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, Sequence

from viz.network import build_network_spec
from viz.spec import VizSpec

__all__ = [
    "DEFAULT_BUNDLE_STRENGTH",
    "DEFAULT_MAX_EDGES",
    "DEFAULT_MAX_NODES",
    "RESOLUTION_LADDER",
    "GraphFingerprint",
    "aggregate",
    "apply_lod",
    "build_large_graph_layers",
    "build_large_graph_spec",
    "detect_communities",
    "graph_fingerprint",
    "modularity",
    "select_resolution",
]

#: 视觉容量上限（与 §4.3 的"下采样上限 5000 点"配合，这里是可读上限）
DEFAULT_MAX_NODES = 150
#: 每条边平均保留数（沿用 retrieval_graph 的 3K 约定）
DEFAULT_MAX_EDGES = 450
#: 局部移动的工作量上限（按"节点访问次数 / 节点数"计）。原全量扫描实现是
#: "最多 30 轮 × 每轮 n 次访问"，队列调度下留同样的预算即可覆盖最坏情况，
#: 实测 5k 图只用掉 3 轮的量（15 000 / 5 000）
_MAX_PASSES = 30
#: Louvain 最大层数（每层都是一次"社区→超节点"的收缩；8 层足够任何现实图，
#: 真实数据通常 2–3 层就收敛，上限只为防病态图把请求拖死）
_MAX_LEVELS = 8
#: 残差社区标记（超出 max_nodes 时把小社区并入此组）
_OTHER_COMMUNITY = -1
#: 节点级视图的默认捆绑强度（§7.14：0.45 时同社区对连线中点离散度下降约一半，
#: 且端点仍逐位不动；调到 1.0 会挤成一束，读不出"哪条连到谁"）
DEFAULT_BUNDLE_STRENGTH = 0.45
#: γ 自动选择的候选阶梯（几何级数，覆盖 0.25–16，共 64 倍范围）。
#:
#: 为什么不是"二分逼近目标簇数"：**社区数对 γ 是阶梯函数，不是连续函数**。
#: 实测 5k/40 合成图在 γ ≤ 16 时恒为 40 个社区，γ = 40 时直接跳到 292 个；
#: 中间不存在"80 个社区"的 γ。任何"调 γ 直到 k 达标"的连续假设都会卡在台阶上。
#:
#: 为什么是 5 个点：宽平台判据只需要把平台**框住**，不需要测准边界。5 点已能
#: 区分环形团簇的两个候选（见 `select_resolution` 的说明），而每多一个点就多
#: 一次全图 Louvain（5k 图约 110ms，5 点合计约 0.55s）。
RESOLUTION_LADDER: tuple[float, ...] = (0.25, 0.5, 1.0, 4.0, 16.0)


def _coerce_weight(raw: Any, index: int) -> float:
    """把边的 weight 规整成有限非负数，越界就**硬失败**。

    三条规则，各有各的理由：

    * ``None``（JSON 里的 null）当作"没给"→ 1.0。pandas 的 NaN 序列化出来就是
      null，这条路径在真实调用方非常常见；旧代码在这里 ``float(None)`` 抛
      TypeError，被兜底成 HTTP 500 —— 一个数据清洗问题不该表现成服务故障。
    * ``inf`` / ``nan`` → 抛错。它们会让 modularity 变成 nan，最终在 JSON 里
      序列化成 null：图能画出来，但统计量全是空值，比直接报错难查得多。
    * 负数 → 抛错。Louvain 的模块度推导以"边权非负"为前提（``Σ_tot`` 与
      ``k_i`` 都按非负累加），负权会让 Q 的上界和"合并只增 Q"的单调性都失效。
    """
    if raw is None:
        return 1.0
    try:
        weight = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"第 {index} 条边的 weight 不是数值：{raw!r}") from exc
    if not math.isfinite(weight):
        raise ValueError(f"第 {index} 条边的 weight 必须是有限值，当前为 {raw!r}")
    if weight < 0:
        raise ValueError(f"第 {index} 条边的 weight 不能为负：{weight}")
    return weight


def _normalize_edges(edges: Sequence[Any]) -> list[tuple[str, str, float]]:
    """把 dict / tuple 边统一成 ``(source, target, weight)``，并去重。

    非法 weight 抛 ``ValueError``（路由层映射成 422），而不是让异常穿透成 500。
    缺 source/target 或自环的边继续**静默跳过** —— 它们是"脏数据里可以安全忽略
    的边"，而 weight 错了意味着整批数据的语义不明，必须让调用方知道。
    """
    result: list[tuple[str, str, float]] = []
    seen: set[tuple[str, str]] = set()
    for index, edge in enumerate(edges):
        if isinstance(edge, Mapping):
            source = str(edge.get("source", edge.get("src", "")))
            target = str(edge.get("target", edge.get("dst", "")))
            raw_weight = edge.get("weight", 1.0)
        elif isinstance(edge, (tuple, list)) and len(edge) >= 2:
            source, target = str(edge[0]), str(edge[1])
            raw_weight = edge[2] if len(edge) >= 3 else 1.0
        else:
            continue
        if not source or not target or source == target:
            continue
        key = (source, target) if source <= target else (target, source)
        if key in seen:
            continue
        seen.add(key)
        result.append((source, target, _coerce_weight(raw_weight, index)))
    return result


#: 影响渲染输出的节点字段，也是缓存指纹覆盖的字段集。
#:
#: 与 `viz.network._coerce_nodes` / `_node_hover` 实际读取的字段一一对应
#: （``id``/``entry_id``、``label``/``name``、``kind``/``node_type``、``x``/``y``、
#: ``score``）。那里读新字段时**必须同步这里**，否则"图变了但指纹没变"，缓存会
#: 静默返回上一张图的结果。
#:
#: 防漏的机制是测试而不是运行时降级：`tests/test_large_graph_cache.py` 里有一条
#: `test_real_payload_fingerprint_stays_canonical`，用真实形状的 payload 断言
#: `coverage == "canonical"`。节点上多出未知字段时它会失败，提醒作者确认该字段
#: 是否影响渲染。
_FINGERPRINT_NODE_FIELDS: tuple[str, ...] = (
    "id",
    "entry_id",
    "label",
    "name",
    "kind",
    "node_type",
    "x",
    "y",
    "score",
)
_FINGERPRINT_NODE_KEYS = frozenset(_FINGERPRINT_NODE_FIELDS)

#: 确实会出现在节点上、但**不参与渲染**的字段。
#:
#: ``genes`` 只用于调用方自己的展示，`viz.network` 从头到尾没读过它（hover 只有
#: label / kind / degree / score）。真实 payload（`demo/semantic_zoom.html` 与
#: `/api/viz/large-graph` 的调用方）几乎都带它，所以它必须被显式认领，否则每条
#: 请求都会被判成"节点有未知字段"。
_FINGERPRINT_BENIGN_FIELDS = frozenset({"genes"})

#: 白名单 ∪ 认领集：节点的键落在这里面就算正常。
_FINGERPRINT_KNOWN_FIELDS = _FINGERPRINT_NODE_KEYS | _FINGERPRINT_BENIGN_FIELDS


@dataclass(frozen=True, slots=True)
class GraphFingerprint:
    """图的稳定指纹，用作缓存 key 的"图"部分。

    ``coverage`` 是个诊断标记，**不改变哈希行为**：

    * ``canonical``：节点字段都在已知集合内（正常情况）；
    * ``extended``：出现了未知字段。指纹仍然只覆盖白名单字段 —— 也就是说这时
      缓存**可能漏看**那个新字段。它不是自动保护，而是给人看的信号：
      真出现了就说明该确认"这个字段影响渲染吗"，然后要么加进
      `_FINGERPRINT_NODE_FIELDS`，要么加进 `_FINGERPRINT_BENIGN_FIELDS`。
    """

    digest: str
    coverage: str
    n_nodes: int
    n_edges: int


def graph_fingerprint(
    nodes: Sequence[Any],
    edges: Sequence[Any] | None = None,
    *,
    normalized: Sequence[tuple[str, str, float]] | None = None,
) -> GraphFingerprint:
    """算图的 blake2b-128 指纹。

    为什么指纹能替代"哈希整个请求体"：请求体 3.8MB，序列化一遍再哈希要 40ms 以上；
    这里只遍历节点字段与**已经归一化好的**边，5k 图约 50ms，而且归一化是本来就要
    做的工作（传 `normalized` 即可复用）。

    **指纹对顺序敏感**：边或节点换个顺序会得到不同 digest，表现为缓存未命中。
    这是有意选的"宁可少命中，不可错命中"——按内容排序再哈希要多花约 15ms
    排序 29 636 条边，而顺序本身在真实调用链里是稳定的（SQL 有 ORDER BY，
    前端合成图是确定性的）。
    """
    normalized_edges = _normalize_edges(edges or []) if normalized is None else normalized

    coverage = "canonical"
    for node in nodes:
        if isinstance(node, Mapping) and not _FINGERPRINT_KNOWN_FIELDS.issuperset(node):
            coverage = "extended"
            break

    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(b"large-graph-fp/1\x00")

    for node in nodes:
        if not isinstance(node, Mapping):
            # 裸节点（只给了 id）走 str 化，与 `_node_ids` 的取值规则一致
            row = str(node)
        else:
            # 一整个节点拼成一行再 update：逐字段 update 在 5k × 9 上是 45 000 次
            # C 调用，光函数调用开销就占了指纹总耗时的一半以上。
            row = "\x1f".join(
                # 字段缺失与字段为 None 写同样的空串：渲染器对两者一视同仁
                # （都走 `_field` 的"取不到"分支），区分只会让缓存少命中。
                "" if (value := node.get(field)) is None else str(value)
                for field in _FINGERPRINT_NODE_FIELDS
            )
        hasher.update(row.encode())
        hasher.update(b"\x00")

    for source, target, weight in normalized_edges:
        # repr 而不是 str：1 与 1.0 归一化后都是 float，但 repr 能保住 1.0 与
        # 1.0001 的区别（大数量级下 str 的浮点格式化会丢精度）。
        hasher.update(f"{source}\x01{target}\x02{float(weight)!r}\x03".encode())

    return GraphFingerprint(
        digest=hasher.hexdigest(),
        coverage=coverage,
        n_nodes=len(nodes),
        n_edges=len(normalized_edges),
    )


def _modularity_gain(
    community: int,
    links: Mapping[int, float],
    community_degree: Mapping[int, float],
    degree_i: float,
    two_m: float,
    resolution: float,
) -> float:
    """把节点并入 `community` 的模块度增益：`k_in − γ·Σ_tot·k_i/(2m)`。

    提成模块级函数而非循环内闭包：5k 图每轮要对每个节点算几十次，闭包会在
    每次迭代重建函数对象（还触发 ruff B023 捕获循环变量）。
    """
    return (
        links.get(community, 0.0)
        - resolution * (community_degree.get(community, 0.0) * degree_i) / two_m
    )


# ---------------------------------------------------------------------------
# 参考实现（dict 版）：算法定义 + 差分测试基准
#
# 这三个函数是模块里公式推导的**可读版本**：邻接是 dict-of-dict，节点是字符串
# id。生产路径走下面的 CSR 内核（`_local_moving_fast` 等），快 3 倍以上。两者
# 都保留是有意的 —— `tests/test_louvain_fast_path.py` 用参考实现校验内核，任何
# 一边改错都会被抓到。文档里的 2m 守恒、自环继承等不变量也断言在这份实现上。
# ---------------------------------------------------------------------------


def _build_graph(
    node_ids: Sequence[str],
    edges: Sequence[tuple[str, str, float]],
    self_loops: Mapping[str, float] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, float]]:
    """邻接表 + 自环 + 加权度，返回 ``(adjacency, self_loops, degree)``。

    * ``adjacency`` 只放**跨节点**边，对称，邻居按键排序（确定性）；
    * ``self_loops`` 是聚合层留下的社区内部边权（每条边只计一次）；
    * ``degree`` 是按"成员度之和"算的度：``外部度 + 2 × 自环权重``。自环在
      无向图里对度的贡献是 2 倍，这是多层聚合能被正确归一化的关键 —— 见模块
      docstring。
    """
    adjacency: dict[str, dict[str, float]] = {node_id: {} for node_id in node_ids}
    degree: dict[str, float] = dict.fromkeys(node_ids, 0.0)
    for source, target, weight in edges:
        if source not in adjacency or target not in adjacency:
            continue
        adjacency[source][target] = adjacency[source].get(target, 0.0) + weight
        adjacency[target][source] = adjacency[target].get(source, 0.0) + weight
        degree[source] += weight
        degree[target] += weight
    loops = {node_id: float(weight) for node_id, weight in (self_loops or {}).items()}
    for node_id, weight in loops.items():
        if node_id in degree:
            degree[node_id] += 2.0 * weight
    for neighbors in adjacency.values():
        ordered = dict(sorted(neighbors.items()))
        neighbors.clear()
        neighbors.update(ordered)
    return adjacency, loops, degree


def _local_moving(
    node_ids: Sequence[str],
    adjacency: Mapping[str, Mapping[str, float]],
    self_loops: Mapping[str, float],
    degree: Mapping[str, float],
    resolution: float,
) -> dict[str, int]:
    """单层局部移动：反复把节点搬到增益最大的邻居社区，直到无人移动。

    `node_ids` 必须已排序（遍历顺序决定平局结果，P1.4 要求可复现）。
    """
    total_weight = sum(degree.values())
    community_of = {node_id: index for index, node_id in enumerate(node_ids)}
    if total_weight <= 0:
        return community_of

    # total_weight = Σ degree = 2 × 边权和（自环按 2 倍计入度），
    # 模块度公式里的 m 是边权和，故 2m = total_weight，不能再乘 2。
    two_m = total_weight
    for _pass in range(_MAX_PASSES):
        community_degree: dict[int, float] = defaultdict(float)
        for node_id, community in community_of.items():
            community_degree[community] += degree[node_id]

        moved = False
        for node_id in node_ids:
            current = community_of[node_id]
            degree_i = degree[node_id]
            # 先把本节点从当前社区账上移出，避免自影响
            community_degree[current] -= degree_i

            links_to: dict[int, float] = defaultdict(float)
            for neighbor, weight in adjacency[node_id].items():
                links_to[community_of[neighbor]] += weight

            # 标准 Louvain 模块度增益（Newman 2006）：
            #   ΔQ = k_in - γ · (Σ_tot · k_i) / (2m)
            # 其中 k_in 是节点到目标社区的边权和，Σ_tot 是目标社区总度
            # （节点已从原社区移出），2m = Σ degree = 总边权之和。
            # 已用双三角图验证：正确移动判据与真实模块度变化同号；
            # 分母写成 (2m)² 会让符号反转，导致错误合并（实测踩过）。
            # 基准是"移回原社区"的增益 —— 它连回原社区的边仍是真实收益，
            # 不能当作 0；否则节点被任意略正的邻居吸走，注入的 4 个社区
            # 会被打散成 28 个碎片。
            #
            # 自环项 self_loop_i 对每个候选社区都是同一个常数（内部权始终
            # 留在"当前社区内部"），加进所有候选不改变 argmax，但让增益与
            # 真实 ΔQ 同量纲，便于核对手算结果。
            self_loop_i = self_loops.get(node_id, 0.0)
            best_community = current
            best_gain = self_loop_i + _modularity_gain(
                current, links_to, community_degree, degree_i, two_m, resolution
            )
            for candidate in sorted(links_to):
                if candidate == current:
                    continue
                gain = self_loop_i + _modularity_gain(
                    candidate, links_to, community_degree, degree_i, two_m, resolution
                )
                # 严格大于才移动：平局保持原社区 → 可复现
                if gain > best_gain + 1e-12:
                    best_community, best_gain = candidate, gain

            community_degree[best_community] += degree_i
            if best_community != current:
                community_of[node_id] = best_community
                moved = True
        if not moved:
            break
    return community_of


def _aggregate_level(
    node_ids: Sequence[str],
    adjacency: Mapping[str, Mapping[str, float]],
    self_loops: Mapping[str, float],
    community_of: Mapping[str, int],
) -> tuple[list[tuple[str, str, float]], dict[str, float]]:
    """把当前层社区压成超节点，返回 ``(跨社区边, 社区自环)``。

    自环 = 社区内部边权和（每条无向边只计一次）**加上成员原有的自环**。
    两项都不能漏：

    * 漏掉本轮内部边 → 下一层看不见"这些节点本来就连在一起"；
    * 漏掉成员自环 → 上一层的全部内部权重凭空消失，`2m` 每层都在缩水。
      实测 5k 图在第二层就把 `2m` 从 59 272 掉到 3 316，于是 40 个社区被
      继续合并到 13 个。

    两者合起来才让 `2m` 逐层守恒（= 2 × 全图边权和），这也是模块度公式
    惩罚项不塌缩的前提。
    """
    self_weights: dict[str, float] = defaultdict(float)
    cross_weights: dict[tuple[int, int], float] = defaultdict(float)
    for node_id in node_ids:
        community = community_of[node_id]
        # 先把成员自环搬进新社区：它是"上一层的内部边"，现在成了这一层的内部边
        inherited = self_loops.get(node_id, 0.0)
        if inherited:
            self_weights[f"c{community:06d}"] += inherited
        for neighbor, weight in adjacency[node_id].items():
            # 邻接是对称的，只处理 id 较大的一端 → 每条无向边恰好算一次
            if neighbor <= node_id:
                continue
            other = community_of[neighbor]
            if other == community:
                self_weights[f"c{community:06d}"] += weight
            else:
                key = (community, other) if community < other else (other, community)
                cross_weights[key] += weight

    edges = [
        (f"c{left:06d}", f"c{right:06d}", weight)
        for (left, right), weight in sorted(cross_weights.items())
    ]
    return edges, dict(self_weights)


# ---------------------------------------------------------------------------
# 生产内核（CSR + 整数索引 + 队列调度）
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Graph:
    """CSR 形式的无向加权图；**不可变**，因此可被多个 γ 复用。

    * ``ids``：节点字符串 id，下标就是后续一切数组的下标；
    * ``offsets / nbrs / weights``：节点 ``i`` 的邻居是
      ``nbrs[offsets[i]:offsets[i + 1]]`` 与同下标的 ``weights``，邻居按 id
      升序排列（确定性）；
    * ``degree``：加权度，含 ``2 × loops``（无向图自环对度的贡献是 2）；
    * ``loops``：自环权重（每条无向边只计一次），只由多层聚合产生。

    不可变是性能的关键前提：``select_resolution`` 要在同一张图跑 5 个 γ，
    共享一份邻接就省掉 5 次重建（含 5 次边归一化）。
    """

    ids: tuple[str, ...]
    offsets: tuple[int, ...]
    nbrs: tuple[int, ...]
    weights: tuple[float, ...]
    degree: tuple[float, ...]
    loops: tuple[float, ...]


def _node_ids(nodes: Sequence[Any]) -> list[str]:
    """节点 id 去空、去重、排序 —— Louvain 的确定性前提（P1.4）。"""
    seen: set[str] = set()
    for node in nodes:
        node_id = str(node.get("id", "")) if isinstance(node, Mapping) else str(node)
        if node_id:
            seen.add(node_id)
    return sorted(seen)


def _build_csr(
    node_ids: Sequence[str],
    edges: Sequence[tuple[str, str, float]],
    loops: Mapping[int, float] | None = None,
) -> _Graph:
    """从**已归一化**的边构建 CSR；`loops` 的键是节点下标（聚合层传入）。"""
    index = {node_id: position for position, node_id in enumerate(node_ids)}
    count = len(index)
    buckets: list[list[tuple[int, float]]] = [[] for _ in range(count)]
    for source, target, weight in edges:
        left = index.get(source)
        right = index.get(target)
        if left is None or right is None:
            continue
        buckets[left].append((right, weight))
        buckets[right].append((left, weight))

    offsets = [0] * (count + 1)
    nbrs: list[int] = []
    weights: list[float] = []
    for position in range(count):
        row = sorted(buckets[position])
        offsets[position + 1] = offsets[position] + len(row)
        for neighbor, weight in row:
            nbrs.append(neighbor)
            weights.append(weight)

    degree = [0.0] * count
    for position in range(count):
        degree[position] = sum(weights[offsets[position] : offsets[position + 1]])
    loop_row = [0.0] * count
    for position, weight in (loops or {}).items():
        loop_row[position] = weight
        degree[position] += 2.0 * weight

    return _Graph(
        ids=tuple(node_ids),
        offsets=tuple(offsets),
        nbrs=tuple(nbrs),
        weights=tuple(weights),
        degree=tuple(degree),
        loops=tuple(loop_row),
    )


def _local_moving_fast(graph: _Graph, resolution: float) -> list[int]:
    """单层局部移动（队列调度），返回 ``节点下标 → 社区标签``。

    与全量扫描的差别只在**遍历顺序**：扫描是"每轮从头到尾过一遍"，这里是
    "节点移动后把它的邻居重新入队"。队列空时每个节点都满足"没有正增益"，
    与全量扫描收敛到的是同一类局部最优；实测在基准图上结论一致，且省掉
    2/3 的节点访问（45 000 → 15 000）。

    张量 ``link``（到各候选社区的边权和）用 `stamp`/`token` 做脏标记，避免每个
    节点都新分配一个 dict —— 这是 5k 节点下最贵的一次分配。

    工作量上限 ``_MAX_PASSES × n``：等价于原实现的"最多 30 轮"，防病态图在
    两个社区之间来回振荡把请求拖死。
    """
    count = len(graph.ids)
    offsets = graph.offsets
    nbrs = graph.nbrs
    weights = graph.weights
    degree = graph.degree
    loops = graph.loops

    two_m = sum(degree)
    community = list(range(count))
    if two_m <= 0:
        return community

    community_degree = list(degree)
    link = [0.0] * count
    stamp = [0] * count
    token = 0

    queue = deque(range(count))
    queued = [True] * count
    budget = _MAX_PASSES * count
    work = 0
    while queue and work < budget:
        node = queue.popleft()
        queued[node] = False
        work += 1

        current = community[node]
        degree_i = degree[node]
        # 先把本节点从当前社区账上移出，避免自影响
        community_degree[current] -= degree_i
        factor = resolution * degree_i / two_m

        token += 1
        link[current] = 0.0
        stamp[current] = token
        touched = [current]
        for slot in range(offsets[node], offsets[node + 1]):
            candidate = community[nbrs[slot]]
            if stamp[candidate] == token:
                link[candidate] += weights[slot]
            else:
                stamp[candidate] = token
                link[candidate] = weights[slot]
                touched.append(candidate)

        # 增益 = self_loop + k_in − γ·(Σ_tot · k_i)/(2m)；self_loop 对每个候选
        # 都是同一常数，加进去只为与真实 ΔQ 同量纲（不改变 argmax）。
        loop_i = loops[node]
        best = current
        best_gain = loop_i + link[current] - factor * community_degree[current]
        # sorted 只为复现"按社区编号升序比较、严格大于才移动"的平局规则
        for candidate in sorted(touched):
            if candidate == current:
                continue
            gain = loop_i + link[candidate] - factor * community_degree[candidate]
            if gain > best_gain + 1e-12:
                best, best_gain = candidate, gain

        community_degree[best] += degree_i
        if best != current:
            community[node] = best
            for slot in range(offsets[node], offsets[node + 1]):
                neighbor = nbrs[slot]
                if not queued[neighbor] and community[neighbor] != best:
                    queued[neighbor] = True
                    queue.append(neighbor)
    return community


def _aggregate_fast(graph: _Graph, community: Sequence[int]) -> tuple[_Graph, dict[int, int]]:
    """把当前层社区压成超节点，返回 ``(下一层图, 社区标签 → 新下标)``。

    自环 = 社区内部边权和（每条无向边计一次）**加上成员原有的自环** —— 两者
    都不能漏，理由见模块 docstring 的「多层聚合为什么要小心」。
    """
    count = len(graph.ids)
    offsets = graph.offsets
    nbrs = graph.nbrs
    weights = graph.weights
    loops = graph.loops

    internal: dict[int, float] = defaultdict(float)
    cross: dict[tuple[int, int], float] = defaultdict(float)
    for node in range(count):
        label = community[node]
        if loops[node]:
            internal[label] += loops[node]
        for slot in range(offsets[node], offsets[node + 1]):
            neighbor = nbrs[slot]
            # 邻接对称，只处理下标较大的一端 → 每条无向边恰好算一次
            if neighbor <= node:
                continue
            other = community[neighbor]
            if other == label:
                internal[label] += weights[slot]
            else:
                cross[(label, other) if label < other else (other, label)] += weights[slot]

    used = sorted(set(community))
    remap = {label: position for position, label in enumerate(used)}
    edges = [
        (f"c{left:06d}", f"c{right:06d}", weight) for (left, right), weight in sorted(cross.items())
    ]
    next_graph = _build_csr(
        [f"c{label:06d}" for label in used],
        edges,
        {remap[label]: weight for label, weight in internal.items()},
    )
    return next_graph, remap


def _louvain_positions(
    graph: _Graph, *, resolution: float, max_levels: int
) -> tuple[list[int], int]:
    """在 ``_Graph`` 上跑多层 Louvain，返回 ``(原始下标 → 社区编号, 层数)``。"""
    if resolution <= 0:
        raise ValueError(f"resolution 必须 > 0，当前为 {resolution}")
    if max_levels < 1:
        raise ValueError(f"max_levels 必须 ≥ 1，当前为 {max_levels}")

    count = len(graph.ids)
    if count == 0:
        return [], 0

    membership = list(range(count))
    current = graph
    final = list(range(count))
    levels = 0
    for level in range(max_levels):
        community = _local_moving_fast(current, resolution)
        levels = level + 1
        # 当前层划分展开到原始节点（membership 是"原始下标 → 当前层下标"）
        final = [community[position] for position in membership]
        size = len(current.ids)
        community_count = len(set(community))
        # 每节点一社区（无可聚合）或已合成一团 → 收敛
        if community_count == size or community_count <= 1 or level + 1 >= max_levels:
            break
        current, remap = _aggregate_fast(current, community)
        membership = [remap[label] for label in final]

    unique = sorted(set(final))
    renumber = {label: position for position, label in enumerate(unique)}
    return [renumber[label] for label in final], levels


def _louvain(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    *,
    resolution: float,
    max_levels: int,
) -> tuple[dict[str, int], int]:
    """多层 Louvain 主体，返回 ``(节点 id → 社区编号, 实际层数)``。"""
    node_ids = _node_ids(nodes)
    if not node_ids:
        return {}, 0
    graph = _build_csr(node_ids, _normalize_edges(edges))
    labels, levels = _louvain_positions(graph, resolution=resolution, max_levels=max_levels)
    return dict(zip(node_ids, labels, strict=True)), levels


def _partition_signature(communities: Mapping[str, int]) -> tuple[tuple[str, ...], ...]:
    """与标签无关的划分指纹：社区整体重编号不算"变了"。

    ``_louvain`` 每次返回的社区编号是按内部标签重排的，同一个划分两次运行可能
    拿到不同整数。直接比 ``dict`` 会把"同一划分"误判成"新划分"，平台宽度就被
    打碎成一堆单点。按成员集合排序后比较才是真的划分相等。
    """
    groups: dict[int, list[str]] = defaultdict(list)
    for node_id, community in communities.items():
        groups[community].append(node_id)
    return tuple(sorted(tuple(sorted(members)) for members in groups.values()))


@dataclass(frozen=True)
class _ResolutionChoice:
    """自动选 γ 的结果，连同「为什么选它」的证据。

    `plateau_width` 是该划分在候选阶梯上连续不变的对数跨度（``ln γ_hi / γ_lo``）。
    0 表示只有一个采样点命中它 —— 这说明划分对 γ 很敏感，当成分辨率不稳。
    """

    resolution: float
    communities: dict[str, int]
    levels: int
    plateau_width: float
    evaluated: tuple[tuple[float, int], ...]


@dataclass(frozen=True, slots=True)
class _Partition:
    """一次社区检测的全部结果，含"它是怎么被定下来的"。

    存在的理由：划分要进缓存、它的元数据要进 `stats`，两处需要**同一份**东西。
    改成五个平行局部变量后，加一个字段就要在缓存写入、缓存读取、stats 填充三处
    同步改，漏一处就是"缓存命中后 stats 少了字段"这种只在第二次请求才出现的问题。
    """

    communities: dict[str, int]
    levels: int
    resolution: float
    policy: str
    plateau_width: float | None
    candidates: int


class _LayerCache(Protocol):
    """`build_large_graph_layers` 需要的缓存能力（结构化类型，不强制继承）。

    实现在 `viz.large_graph_cache.LargeGraphCache`。用 Protocol 而不是直接 import
    那个类，是为了让缓存模块可以依赖本模块（拿 `_Partition` 的类型）而不产生循环
    import —— 也让"传个假缓存进测试"不需要构造完整实例。
    """

    def get_partition(self, key: Any) -> _Partition | None: ...

    def put_partition(self, key: Any, value: _Partition) -> None: ...

    def get_result(self, key: Any) -> tuple[VizSpec, list[dict[str, Any]]] | None: ...

    def put_result(self, key: Any, value: tuple[VizSpec, list[dict[str, Any]]]) -> None: ...


def select_resolution(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    *,
    ladder: Sequence[float] = RESOLUTION_LADDER,
    max_levels: int = _MAX_LEVELS,
) -> _ResolutionChoice:
    """在候选阶梯上选出**在 γ 上最稳定**的划分，返回它的 γ 与划分。

    判据是"平台最宽"：同一个划分能在一整段 γ 上被重复检出，说明它是图里真实
    存在的尺度，而不是某个 γ 下的偶然局部最优。

    为什么不用「Q 最大」选 γ —— 那正是分辨率极限本身。环形团簇（30 个 5-clique
    首尾相连）实测：

    ==========  =====  =========  ======
    γ           社区数  Q(γ=1)     纯度
    ==========  =====  =========  ======
    0.5 / 1.0   15     0.8879     0.500
    1.5–16      30     0.8758     1.000
    ==========  =====  =========  ======

    被错误合并成 15 个的划分 Q 反而更高（0.8879 > 0.8758）—— 这就是 Fortunato &
    Barthélemy 说的分辨率极限：γ=1 的零模型偏爱两两合并。argmax Q 会稳定地选错。
    而平台宽度在这张图上是 2.36（k=30）对 1.05（k=15），选对。

    **自动选 γ 不等于"找到了统计上正确的社区数"**。γ 是模型参数，没有无偏估计；
    这里选的只是"在候选阶梯上最稳的那个划分"，并把证据（γ、平台宽度、候选数）
    一起回传，让调用方能看出这个划分有多可信。

    成本：``len(ladder)`` 次全图 Louvain，但**共用同一份 CSR 邻接**（只归一化、
    建图一次）：5k 图合计约 0.6s。需要更低延迟时传固定 ``resolution`` 跳过扫描。
    """
    ordered = tuple(sorted({float(gamma) for gamma in ladder}))
    if not ordered:
        raise ValueError("ladder 不能为空")
    if ordered[0] <= 0:
        raise ValueError(f"ladder 里的 γ 必须 > 0，当前最小为 {ordered[0]}")
    node_ids = _node_ids(nodes)
    graph = _build_csr(node_ids, _normalize_edges(edges))
    return _select_from_graph(graph, ladder=ordered, max_levels=max_levels)


def _select_from_graph(
    graph: _Graph, *, ladder: Sequence[float], max_levels: int
) -> _ResolutionChoice:
    """`select_resolution` 的主体：图已建好，各 γ 共用同一份邻接。

    提出来是为了让 `build_large_graph_layers` 复用自己已经算过的归一化边，
    避免"归一化 29 636 条边"这件事在一次请求里做 8 遍。
    """
    # 连续命中同一划分的采样点合成一个"平台"
    runs: list[dict[str, Any]] = []
    evaluated: list[tuple[float, int]] = []
    for gamma in ladder:
        labels, levels = _louvain_positions(graph, resolution=gamma, max_levels=max_levels)
        communities = dict(zip(graph.ids, labels, strict=True))
        signature = _partition_signature(communities)
        evaluated.append((gamma, len(signature)))
        if runs and runs[-1]["signature"] == signature:
            runs[-1]["gammas"].append(gamma)
            continue
        runs.append(
            {
                "signature": signature,
                "gammas": [gamma],
                "communities": communities,
                "levels": levels,
            }
        )

    def width(run: Mapping[str, Any]) -> float:
        gammas: list[float] = run["gammas"]
        # 只有单点时宽度记 0：不知道平台边界在哪，不假装知道
        return math.log(gammas[-1] / gammas[0]) if len(gammas) > 1 else 0.0

    def rank(run: Mapping[str, Any]) -> tuple[float, int, float]:
        gammas: list[float] = run["gammas"]
        # 同宽时优先"平台跨过 γ=1"的那个：默认值是 1.0，跨过它说明选中的就是
        # 默认行为，切换代价最小（不会因为平局把结果推到 4 或 16 上去）。
        spans_default = 1 if gammas[0] <= 1.0 <= gammas[-1] else 0
        closest_to_default = min(abs(math.log(gamma)) for gamma in gammas)
        return (width(run), spans_default, -closest_to_default)

    # 候选池：排除「全塌」（只有 1 个社区）与「全散」（每个节点一个社区）的划分。
    #
    # 为什么必须排除：`rank` 的主键是平台宽度，而低 γ 一旦塌成 1 个社区，连续几档
    # 都会命中**同一个**划分 → 拼出一条最宽的平台，把 auto 骗到 Q=0 的解上。
    # 5k 随机图实测：γ=0.25 / 0.5 都是 1 社区、平台宽 0.693，于是胜出；而 γ=1.0
    # 明明能分出 10 个社区（Q=0.25），却因为是个"单点平台"（宽度 0）被淘汰。
    #
    # 全塌与全散本身不含"结构"这一信息：前者信息量为零（聚合后只剩一个点），
    # 后者等于没做聚类。两类都不该拿平台宽度去竞争。若所有候选都如此（完全图、
    # 无边图），退回全部候选 —— 这时确实没有更好的划分可选，如实返回即可。
    informative = [run for run in runs if 1 < len(run["signature"]) < len(graph.ids)]
    best = max(informative or runs, key=rank)  # max 取首个最大值，顺序由有序 ladder 决定 → 确定性
    gammas = best["gammas"]
    # 代表 γ 取平台内最靠近 1.0 的采样点：它一定被真实跑过（划分已被验证），
    # 不必再补跑一次；也避免把"平台中点"这种没跑过的值写进 stats 骗人。
    representative = min(gammas, key=lambda gamma: abs(math.log(gamma)))
    return _ResolutionChoice(
        resolution=representative,
        communities=best["communities"],
        levels=int(best["levels"]),
        plateau_width=round(width(best), 3),
        evaluated=tuple(evaluated),
    )


def detect_communities(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    *,
    resolution: float = 1.0,
    max_levels: int = _MAX_LEVELS,
) -> dict[str, int]:
    """多层 Louvain 社区检测，返回 ``节点 id → 社区编号`` 的确定性映射。

    标准两阶段循环，层数由模块度自行决定：

    1. **局部移动**：按 id 排序遍历节点，试把它并入邻居所在社区，取模块度增益
       最大的那个；没有正增益就留在原社区。重复到没有节点移动。
    2. **聚合**：每个社区压成一个超节点，跨社区边合并为超边（权重求和），
       **社区内部边压成自环**（权重求和），回到阶段 1 再跑一遍。

    增益用加权模块度的一阶形式：``k_in - γ · (sum_tot / 2m) · k_i``，其中
    ``k_in`` 是节点到目标社区的边权和，``sum_tot`` 是目标社区的总度，`m` 是
    全图边权和。分辨率 γ 越大社区越细。

    第 2 步的自环不是可选项：没有它，第二层的 `2m` 只剩跨社区边权和，惩罚项
    塌缩，`γ·Σ_tot·k_i/(2m)` 会小于 `k_in`，桥边相连的稠密社区被错误合并。

    Ω(n + E) 每轮，层内通常 2–5 轮收敛；层数上限 `max_levels` 防病态图。
    """
    communities, _levels = _louvain(nodes, edges, resolution=resolution, max_levels=max_levels)
    return communities


def modularity(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    communities: Mapping[str, int],
    *,
    resolution: float = 1.0,
) -> float:
    """给定划分的加权模块度 ``Q = Σ_c [ e_c/m − γ(a_c/2m)² ]``。

    ``e_c`` 是社区内部边权和（每条边计一次），``a_c`` 是社区成员度之和，
    ``m`` 是全图边权和。用「多层结果 vs 单层结果」比较时，Q 不能下降 —— 这
    正是多层聚合"没有为了合并而合并"的判据。

    只统计划分**覆盖到**的节点：`detect_communities` 一定覆盖全部合法 id，
    所以正常路径下不会有节点被漏掉；这里不 raise 是为了让"节点缺 id"这种
    上游脏数据不至于把整个聚合端点打成 500（Q 会变成部分图的 Q，调用方从
    `n_total` 与 `cluster_count` 能看出差异）。
    """
    if resolution <= 0:
        raise ValueError(f"resolution 必须 > 0，当前为 {resolution}")

    return _modularity_of(
        _build_csr(_node_ids(nodes), _normalize_edges(edges)), communities, resolution=resolution
    )


def _modularity_of(graph: _Graph, communities: Mapping[str, int], *, resolution: float) -> float:
    """`modularity` 的主体：图已建好（调用方可能已经有一份，别重建）。"""
    two_m = sum(graph.degree)
    if two_m <= 0:
        return 0.0
    labels = [communities.get(node_id) for node_id in graph.ids]
    if all(label is None for label in labels):
        return 0.0

    internal: dict[int, float] = defaultdict(float)
    community_degree: dict[int, float] = defaultdict(float)
    for position, label in enumerate(labels):
        if label is None:  # 未分配到社区的节点：不计度、不计内部边（见 docstring）
            continue
        community_degree[label] += graph.degree[position]
        for slot in range(graph.offsets[position], graph.offsets[position + 1]):
            neighbor = graph.nbrs[slot]
            # 邻接对称，只算下标较大的一端；ids 已排序，下标顺序 = id 顺序
            if neighbor > position and labels[neighbor] == label:
                internal[label] += graph.weights[slot]

    return sum(
        2.0 * internal[label] / two_m - resolution * (degree / two_m) ** 2
        for label, degree in community_degree.items()
    )


def _group_members(
    nodes: Sequence[Any],
    communities: Mapping[str, int],
    *,
    max_nodes: int,
) -> tuple[dict[int, list[dict[str, Any]]], int]:
    """按社区分组；社区数超过 `max_nodes` 时，小社区并入残差组 ``-1``。

    返回 ``(社区编号 → 成员节点, 被合并的社区数)``。

    ⚠️ 这份分组规则必须与 `aggregate` 共用一份实现：前端拿到的"可展开簇"
    是 `build_large_graph_layers` 按它算的，图上画的超节点是 `aggregate` 按它
    画的。两处各写一遍，一旦 `max_nodes` 边界条件（`max_nodes - 1` 还是
    `max_nodes`）对不上，用户点开的簇就会和画面上那个超节点不是同一批节点。
    """
    if max_nodes < 1:
        raise ValueError(f"max_nodes 必须 ≥ 1，当前为 {max_nodes}")

    members: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        node_id = str(node.get("id", "")) if isinstance(node, Mapping) else str(node)
        if node_id in communities:
            members[communities[node_id]].append(
                dict(node) if isinstance(node, Mapping) else {"id": node_id}
            )
    if not members:
        return {}, 0

    ranked = sorted(members, key=lambda c: (-len(members[c]), c))
    keep = ranked[: max_nodes - 1] if len(ranked) > max_nodes else ranked
    merged = [c for c in ranked if c not in keep]
    groups: dict[int, list[dict[str, Any]]] = {c: members[c] for c in keep}
    if merged:
        groups[_OTHER_COMMUNITY] = [node for c in merged for node in members[c]]
    return groups, len(merged)


def aggregate(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    communities: Mapping[str, int],
    *,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """把社区压成超节点，跨社区边合并为超边。

    社区数超过 `max_nodes` 时按规模降序取前 `max_nodes` 个，其余并入"其他"
    超节点（编号 -1），保证超节点数硬上限。返回 ``(超节点, 超边, 被合并的社区数)``。
    """
    return _aggregate_normalized(nodes, _normalize_edges(edges), communities, max_nodes=max_nodes)


def _aggregate_normalized(
    nodes: Sequence[Any],
    normalized: Sequence[tuple[str, str, float]],
    communities: Mapping[str, int],
    *,
    max_nodes: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """`aggregate` 的主体：边已归一化（大图路径上省掉一次 29 636 条的重新归一化）。"""
    groups, merged_count = _group_members(nodes, communities, max_nodes=max_nodes)
    if not groups:
        return [], [], 0

    super_nodes: list[dict[str, Any]] = []
    for community in sorted(groups):
        group = groups[community]
        scores = [float(node["score"]) for node in group if node.get("score") is not None]
        all_genes: set[str] = set()
        for node in group:
            raw_genes = node.get("genes") or ()
            all_genes.update(str(gene) for gene in raw_genes)
        label = (
            f"社区 {community}（{len(group)} 节点）"
            if community != _OTHER_COMMUNITY
            else f"其他社区（{merged_count} 个，{len(group)} 节点）"
        )
        super_nodes.append(
            {
                "id": f"cluster_{community}",
                "label": label,
                "kind": "cluster",
                "score": sum(scores) / len(scores) if scores else None,
                "genes": frozenset(all_genes),
                "member_count": len(group),
            }
        )

    def group_of(node_id: str) -> int | None:
        community = communities.get(node_id)
        if community is None:
            return None
        return community if community in groups else _OTHER_COMMUNITY

    weights: dict[tuple[int, int], float] = defaultdict(float)
    for source, target, weight in normalized:
        left, right = group_of(source), group_of(target)
        if left is None or right is None or left == right:
            continue
        key = (left, right) if left <= right else (right, left)
        weights[key] += weight

    super_edges: list[dict[str, Any]] = []
    for (left, right), weight in sorted(weights.items()):
        super_edges.append(
            {
                "source": f"cluster_{left}",
                "target": f"cluster_{right}",
                "relation": "aggregate",
                "subtype": f"{int(weight) if weight.is_integer() else round(weight, 2)} 条原始边",
                "weight": weight,
            }
        )
    return super_nodes, super_edges, merged_count


def apply_lod(
    edges: Sequence[dict[str, Any]], *, max_edges: int = DEFAULT_MAX_EDGES
) -> tuple[list[dict[str, Any]], int]:
    """按权重降序保留 top-`max_edges` 条边，返回 ``(保留的边, 丢弃数)``。

    同权重按两端 id 排序，保证可复现。LOD 只丢边不丢节点 —— 节点是"社区是否
    存在"的语义，丢了就不再是完整聚合视图。
    """
    if max_edges < 0:
        raise ValueError(f"max_edges 不能为负，当前为 {max_edges}")
    ordered = sorted(
        edges,
        key=lambda edge: (
            -float(edge.get("weight", 1.0)),
            str(edge.get("source", "")),
            str(edge.get("target", "")),
        ),
    )
    return ordered[:max_edges], max(0, len(ordered) - max_edges)


# ---------------------------------------------------------------------------
# 缓存 key
#
# 原则：**宁可放弃缓存，也不能拼出错误的 key**。两个不同参数撞到同一个 key，
# 症状是"改了参数结果没变"，比慢难查一个数量级。所以这里只接受语义明确的类型，
# 遇到自定义对象 / 回调 / 迭代器一律返回 None，由调用方跳过缓存（fail-open）。
# ---------------------------------------------------------------------------


#: 「这个参数没法安全比较」的哨兵。
#:
#: 不能用 `None` 当失败标记：`None` 本身是**合法参数值**（`bundle=None` 表示用
#: 默认强度，`title=None` 表示不设标题）。拿 None 当哨兵会让这类请求永远不缓存 ——
#: 而且看起来像"缓存没生效"，很难查到根因。
_UNHASHABLE = object()


def _hashable(value: Any) -> Any:
    """把参数压成可比较、可哈希的形式；无法安全比较时返回 :data:`_UNHASHABLE`。"""
    # bool 必须在 int 之前：`True == 1` 且 `hash(True) == hash(1)`，不分开就会让
    # `bundle=True` 与 `bundle=1` 共用一条缓存。
    if isinstance(value, bool):
        return ("bool", value)
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        # 也包一层：`1.0 == 1`，不分开会让 `max_nodes=150` 与 `150.0` 混同。
        # NaN 直接放弃（它不等于自身，作为 key 永远命不中，看起来像"缓存坏了"）。
        return ("float", value) if math.isfinite(value) else _UNHASHABLE
    if isinstance(value, Enum):
        inner = _hashable(value.value)
        return _UNHASHABLE if inner is _UNHASHABLE else ("enum", type(value).__name__, inner)
    if isinstance(value, Mapping):
        pairs: list[tuple[Any, Any]] = []
        for key, item in value.items():
            hashed_key, hashed_item = _hashable(key), _hashable(item)
            if hashed_key is _UNHASHABLE or hashed_item is _UNHASHABLE:
                return _UNHASHABLE
            pairs.append((hashed_key, hashed_item))
        # 排序让"同样的字典不同插入顺序"不算两个 key；repr 只用来定顺序，
        # 不进入比较语义（元素类型可能混杂，无法直接比大小）。
        return ("map", tuple(sorted(pairs, key=repr)))
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_hashable(item) for item in value]
        if any(item is _UNHASHABLE for item in items):
            return _UNHASHABLE
        if isinstance(value, (set, frozenset)):
            return ("set", tuple(sorted(items, key=repr)))
        return ("seq", tuple(items))
    return _UNHASHABLE


def _partition_key(digest: str, resolution: float | str) -> tuple[Any, ...]:
    """划分缓存的 key：**只有图和 γ 策略**。

    `max_nodes` / `zoom` / 标题 / 边捆绑都不进来 —— 它们不影响社区划分。
    这正是划分缓存比结果缓存命中面宽的原因：用户拖动"最多显示节点数"时，
    那 5 次 Louvain 不该白跑。
    """
    if isinstance(resolution, str):
        return ("partition", digest, "auto", RESOLUTION_LADDER, _MAX_LEVELS)
    return ("partition", digest, ("float", float(resolution)), _MAX_LEVELS)


def _result_key(
    digest: str,
    *,
    zoom: str,
    max_nodes: int,
    max_edges: int,
    resolution: float | str,
    kwargs: Mapping[str, Any],
) -> tuple[Any, ...] | None:
    """结果缓存的 key：图 + **全部**渲染参数。任一参数不可比较就返回 None。"""
    resolution_key = _hashable(resolution)
    extras = _hashable(kwargs)
    if resolution_key is _UNHASHABLE or extras is _UNHASHABLE:
        return None
    return (
        "result",
        digest,
        zoom,
        max_nodes,
        max_edges,
        resolution_key,
        extras,
    )


def _cache_status(cache: Any | None, *, partition_hit: bool) -> str:
    """写进 ``stats["cache_status"]``，让调用方看得出这次结果是怎么来的。

    ``hit``（整份结果复用）在命中点提前 return，不走到这里。
    """
    if cache is None:
        return "off"
    return "partial" if partition_hit else "miss"


def build_large_graph_layers(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    *,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_edges: int = DEFAULT_MAX_EDGES,
    zoom: str = "community",
    resolution: float | str = "auto",
    cache: _LayerCache | None = None,
    **kwargs: Any,
) -> tuple[VizSpec, list[dict[str, Any]]]:
    """大规模图的可读渲染 + 簇索引：小图直通，大图聚合 + LOD 后交给 ``build_network_spec``。

    返回 ``(spec, clusters)``。`clusters` 是语义缩放的"第二层入口"，每个元素：

    ``{id, community, label, member_count, member_ids, x, y}``

    * ``id`` 与 `spec.data.nodes` 里的超节点 id 同源（``cluster_{c}``），前端拿
      hover 到的点就能直接反查；
    * ``x`` / ``y`` 是超节点在**父图坐标系**里的像素位置 —— 展开动画的起点，
      没有它就只能瞬移，用户会失去"我从哪进来的"；
    * ``member_ids`` 而不是成员节点本体：前端已持有全量图，回传一份 5k 节点的
      副本只会让响应体翻几倍。

    `zoom` 取值：

    * ``community``（默认）：聚合为社区超节点，`clusters` 非空；
    * ``node``：不聚合，仍做 LOD 边抽样（适用于节点数 ≤ max_nodes 但边太密的图），
      `clusters` 为空 —— 节点级视图里"簇"就是节点自己，没有第二层。

    `resolution` 取值：

    * ``auto``（默认）：跑候选阶梯、取在 γ 上最稳定的划分（见 `select_resolution`）；
    * 正数：直接使用该 γ，跳过扫描 —— 需要低延迟或要复现某个历史划分时用。

    小图直通时 `clusters` 同样为空：没有聚合就没有可展开的东西。

    `cache` 传一个实现了 `_LayerCache` 的对象（生产用
    `viz.large_graph_cache.LargeGraphCache`）就会启用两级缓存；传 ``None``（默认）
    则完全不缓存，也不付指纹的 ~25ms。缓存与否**不影响输出**，只影响
    ``stats["cache_status"]``（``off`` / ``miss`` / ``partial`` / ``hit``）。

    `kwargs` 原样透传给 `build_network_spec`（title / layout / iterations 等）。
    """
    if zoom not in {"community", "node"}:
        raise ValueError(f"zoom 只能是 community / node，当前为 {zoom}")
    # γ 的合法性在**分流之前**校验：小图直通路径不跑 Louvain，如果等到了
    # 下面的 else 分支才检查，`resolution=0` 在小图上会静默通过、在大图上报错 ——
    # 同一份坏参数两种结果，是最难查的那种不一致。
    if isinstance(resolution, str):
        if resolution != "auto":
            raise ValueError(f'resolution 只能是 "auto" 或正数，当前为 {resolution!r}')
    elif not math.isfinite(resolution) or resolution <= 0:
        # inf / NaN 也要拒：`nan <= 0` 是 False，只判 `<= 0` 会让 NaN 一路进到
        # Louvain，那里所有比较都返回 False —— 不报错，但划分毫无意义。
        raise ValueError(f"resolution 必须 > 0 且为有限值，当前为 {resolution}")

    n_total = len(nodes)
    normalized = _normalize_edges(edges)
    n_edge_total = len(normalized)

    # 指纹只在真要缓存时才算（5k 图约 25ms）：不传 cache 的调用方不该为它付钱。
    fingerprint = graph_fingerprint(nodes, normalized=normalized) if cache is not None else None
    result_key = (
        _result_key(
            fingerprint.digest,
            zoom=zoom,
            max_nodes=max_nodes,
            max_edges=max_edges,
            resolution=resolution,
            kwargs=kwargs,
        )
        if fingerprint is not None
        else None
    )
    # 结果缓存：命中就直接返回，连归一化之后的所有步骤都省掉。
    if cache is not None and result_key is not None:
        cached = cache.get_result(result_key)
        if cached is not None:
            cached_spec, cached_clusters = cached
            # 缓存里存的是首次计算时的状态（miss / partial）。副本已深拷贝，
            # 改写它不会污染缓存条目。
            cached_spec.stats["cache_status"] = "hit"
            return cached_spec, cached_clusters

    if n_total <= max_nodes and n_edge_total <= max_edges:
        # build_network_spec 只接受 dict / Pydantic 边，不接受裸 tuple；
        # 这里把归一化后的边转回 dict，避免调用方传 tuple 时直通路径反而报错。
        passthrough_edges = [
            {"source": source, "target": target, "relation": "gene_overlap"}
            for source, target, _weight in normalized
        ]
        spec = build_network_spec(nodes, passthrough_edges, **kwargs)
        spec.stats.update(
            {
                "n_total": n_total,
                "n_shown": n_total,
                "n_edge_total": n_edge_total,
                "n_edge_shown": n_edge_total,
                "cluster_count": n_total,
                "aggregation_applied": False,
                "dropped_edges": 0,
                "zoom_level": zoom,
                # 直通路径没跑 Louvain，这几项显式写 None 而不是省略：
                # 省略会让调用方分不清"没聚合"和"字段被删了"。
                "louvain_resolution": None,
                "louvain_resolution_policy": "none",
                "louvain_plateau_width": None,
                "louvain_candidates": 0,
                "cache_status": _cache_status(cache, partition_hit=False),
            }
        )
        if cache is not None and result_key is not None:
            cache.put_result(result_key, (spec, []))
        return spec, []

    # 归一化与建图只做一次：5 个 γ 共享同一份不可变 CSR，modularity / aggregate
    # 也复用同一份归一化边（原先这一步在一次请求里被重复了 8 遍）。
    graph = _build_csr(_node_ids(nodes), normalized)

    # 划分缓存：key 只有"图 + γ 策略"，与 max_nodes / zoom / 标题无关。用户拖动
    # "最多显示节点数"时，那 5 次 Louvain 可以整段复用。
    partition_key = (
        _partition_key(fingerprint.digest, resolution) if fingerprint is not None else None
    )
    partition: _Partition | None = None
    if cache is not None and partition_key is not None:
        partition = cache.get_partition(partition_key)
    partition_hit = partition is not None
    if partition is None:
        if isinstance(resolution, str):
            choice = _select_from_graph(graph, ladder=RESOLUTION_LADDER, max_levels=_MAX_LEVELS)
            partition = _Partition(
                communities=choice.communities,
                levels=choice.levels,
                resolution=choice.resolution,
                policy="auto",
                plateau_width=choice.plateau_width,
                candidates=len(choice.evaluated),
            )
        else:
            labels, levels = _louvain_positions(
                graph, resolution=float(resolution), max_levels=_MAX_LEVELS
            )
            partition = _Partition(
                communities=dict(zip(graph.ids, labels, strict=True)),
                levels=levels,
                resolution=float(resolution),
                policy="fixed",
                plateau_width=None,  # 固定 γ 没扫阶梯，没有平台宽度可言
                candidates=1,
            )
        if cache is not None and partition_key is not None:
            cache.put_partition(partition_key, partition)
    communities = partition.communities
    community_count = len(set(communities.values()))

    # 聚合视图的存活条件：至少 2 个社区。只有 1 个时，`_aggregate_normalized`
    # 会产出一个超节点，而超节点之间的边原本是社区内部边 —— 全部退化成自环被丢弃，
    # 最终 stats 是 node_count=1 / edge_count=0。用户看到的是空白画布，会以为加载失败。
    #
    # 触发条件有两种：
    #   * auto 在所有候选里都找不到有结构的划分（完全图、纯随机图）；
    #   * 调用方显式指定了一个过低的 γ（如 0.5），把全图并成一团。
    # 后者虽然"尊重了参数"，但产出的图没有信息量 —— 宁可回退到节点级抽样并说清楚。
    effective_zoom = "community" if zoom == "community" and community_count > 1 else "node"

    if effective_zoom == "community":
        visible_nodes, visible_edges, merged = _aggregate_normalized(
            nodes, normalized, communities, max_nodes=max_nodes
        )
    else:
        # node 级缩放：在原图里挑最多 max_nodes 个**分数最高**的节点，而不是
        # 把 5k 全喂给力导向（那正是 P3 要消灭的 O(n²) 毛球，实测 56s）。
        # 为避免只显示一个社区，按社区轮转：每个社区先按分数排序，再逐个轮取。
        by_community: dict[int, list[tuple[float, str, Any]]] = defaultdict(list)
        for node in nodes:
            node_id = str(node.get("id", "")) if isinstance(node, Mapping) else str(node)
            if node_id not in communities:
                continue
            score = float(node.get("score", 0.0) or 0.0) if isinstance(node, Mapping) else 0.0
            by_community[communities[node_id]].append((-score, node_id, node))
        for group in by_community.values():
            group.sort()  # (-score, id) → 分数高、id 小者优先
        order = sorted(by_community)  # 社区编号升序，轮转确定性
        chosen: list[Any] = []
        cursor = 0
        while len(chosen) < max_nodes and any(cursor < len(g) for g in by_community.values()):
            for community in order:
                if cursor < len(by_community[community]):
                    chosen.append(by_community[community][cursor][2])
                    if len(chosen) >= max_nodes:
                        break
            cursor += 1
        visible_nodes = [
            dict(node) if isinstance(node, Mapping) else {"id": str(node)} for node in chosen
        ]
        visible_ids = {
            str(node.get("id", "")) if isinstance(node, Mapping) else str(node)
            for node in visible_nodes
        }
        visible_edges = [
            {
                "source": source,
                "target": target,
                "relation": "gene_overlap",
                "weight": weight,
            }
            for source, target, weight in normalized
            if source in visible_ids and target in visible_ids
        ]
        merged = 0

    kept_edges, dropped = apply_lod(visible_edges, max_edges=max_edges)
    # 边捆绑（P3.2）：只在**节点级**视图有意义。
    # 社区视图里的超节点本身就是"一束原始边"（weight = 原始边数），再捆绑一层
    # 只是把同一根线弯一下，没有信息增益 —— 所以那里显式关闭。
    bundle_strength = kwargs.pop("bundle", None)
    if bundle_strength is None:
        bundle_strength = DEFAULT_BUNDLE_STRENGTH if effective_zoom == "node" else 0.0
    bundle_groups = None
    if effective_zoom == "node" and bundle_strength > 0.0:
        # 复用刚算出来的社区：锚点落在社区质心上，跨社区的长边才会成束。
        bundle_groups = {
            str(node.get("id", "")) if isinstance(node, Mapping) else str(node): communities[
                str(node.get("id", "")) if isinstance(node, Mapping) else str(node)
            ]
            for node in visible_nodes
        }
    spec = build_network_spec(
        visible_nodes,
        kept_edges,
        bundle=bundle_strength,
        bundle_groups=bundle_groups,
        **kwargs,
    )

    spec.stats.update(
        {
            "n_total": n_total,
            "n_shown": len(visible_nodes),
            "n_edge_total": n_edge_total,
            "n_edge_shown": len(kept_edges),
            "cluster_count": len(set(communities.values())),
            # 社区划分质量：多层聚合的"没白干"证据。Q 越低社区越可疑，
            # 前端可以据此提示"当前划分结构很弱，聚合视图参考价值有限"。
            "community_modularity": round(_modularity_of(graph, communities, resolution=1.0), 4),
            "louvain_levels": partition.levels,
            # γ 是谁定的、凭什么定的。三个字段一起看才有意义：
            # γ 单独看毫无信息量，配上平台宽度才知道这个划分稳不稳。
            "louvain_resolution": partition.resolution,
            "louvain_resolution_policy": partition.policy,
            "louvain_plateau_width": partition.plateau_width,
            "louvain_candidates": partition.candidates,
            "aggregation_applied": effective_zoom == "community",
            "merged_communities": merged,
            "dropped_edges": dropped + (n_edge_total - len(visible_edges)),
            "zoom_level": effective_zoom,
            "cache_status": _cache_status(cache, partition_hit=partition_hit),
        }
    )
    if effective_zoom == "community":
        spec.warnings.insert(
            0,
            f"已把 {n_total} 个节点聚合成 {len(visible_nodes)} 个社区视图"
            f"（原始 {n_edge_total} 条边，显示 {len(kept_edges)} 条）；"
            "这是聚合后的概览，不是全部节点。放大到 node 级别可看个体。",
        )
    elif zoom == "community":
        # 走到这里说明调用方要的是社区视图，但划分把整张图并成了 1 个社区 ——
        # 聚合后只会剩一个点。如实说明"没有社区结构"这一事实，以及替它做了什么。
        spec.warnings.insert(
            0,
            f"没有检测到社区结构：γ={partition.resolution} 把 {n_total} 个节点并成了 "
            f"1 个社区（Q={spec.stats.get('community_modularity', 0):.3f}），"
            f"聚合后只剩一个点，没有信息量。已改为节点级视图，按相关性显示 "
            f"{len(visible_nodes)} 个节点；如需强制按该划分显示，请调高分辨率或改用 node 视图。",
        )
    else:
        spec.warnings.insert(
            0,
            f"节点数 {n_total} 超过视觉容量 {max_nodes}，当前为节点级视图；"
            f"仅显示 {len(kept_edges)}/{n_edge_total} 条最强边（LOD）。",
        )
    clusters = _cluster_index(spec, nodes, communities, max_nodes=max_nodes, zoom=effective_zoom)
    if cache is not None and result_key is not None:
        # 存的是"首次计算"的完整状态；命中时再由调用方把 cache_status 改成 hit。
        cache.put_result(result_key, (spec, clusters))
    return spec, clusters


def _cluster_index(
    spec: VizSpec,
    nodes: Sequence[Any],
    communities: Mapping[str, int],
    *,
    max_nodes: int,
    zoom: str,
) -> list[dict[str, Any]]:
    """从已渲染的 spec 里抽出可展开簇（超节点 id / 成员 / 父图坐标）。

    坐标取自 `spec.data.nodes` 而不是重算布局：用户点的是画面上那个点，
    展开动画的起点就必须是同一个像素位置；重算一遍等于赌两次布局一致。
    """
    if zoom != "community":
        return []
    groups, _merged = _group_members(nodes, communities, max_nodes=max_nodes)
    if not groups:
        return []
    rendered = {
        str(node.get("id", "")): node
        for node in spec.data.get("nodes", [])
        if isinstance(node, Mapping)
    }
    clusters: list[dict[str, Any]] = []
    for community in sorted(groups):
        cluster = rendered.get(f"cluster_{community}")
        if cluster is None:
            # 理论上不会发生（aggregate 与这里用同一份分组规则）；真发生了就跳过，
            # 编一个 x=0,y=0 的簇只会把用户带到画布角落。
            continue
        member_ids = sorted(
            str(member.get("id", "")) for member in groups[community] if member.get("id")
        )
        clusters.append(
            {
                "id": f"cluster_{community}",
                "community": community,
                "label": str(cluster.get("label") or f"cluster_{community}"),
                "member_count": len(member_ids),
                "member_ids": member_ids,
                "x": float(cluster.get("x", 0.0)),
                "y": float(cluster.get("y", 0.0)),
            }
        )
    return clusters


def build_large_graph_spec(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    *,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_edges: int = DEFAULT_MAX_EDGES,
    zoom: str = "community",
    **kwargs: Any,
) -> VizSpec:
    """只要 spec 的旧入口；需要簇索引（语义缩放）时用 `build_large_graph_layers`。"""
    spec, _clusters = build_large_graph_layers(
        nodes, edges, max_nodes=max_nodes, max_edges=max_edges, zoom=zoom, **kwargs
    )
    return spec
