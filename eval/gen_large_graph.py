"""eval/gen_large_graph.py — 合成大规模通路相似度图，用于 P3 验证。

为什么需要合成图：本库 91 条通路、单图最大 332 节点，天然达不到 P3 的 5k+
目标。真实数据无法验证"社区聚合是否会卡死/丢语义"，所以造一批**结构已知**的
图：每个社区是一个内部稠密的小世界团，社区间只留少量稀疏桥边。结构已知才能
断言"Louvain 检测出的社区数 ≈ 注入的社区数"，而不只是"跑完了没崩"。

固定 seed，可复现；图规模、社区数、密度都可配。

用法::

    python -m eval.gen_large_graph --nodes 5000 --communities 40
    python -m eval.gen_large_graph --nodes 5000 --json > big_graph.json
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

__all__ = ["generate", "main", "to_spec_input"]


@dataclass(frozen=True, slots=True)
class SyntheticGraph:
    """合成图及其"标准答案"，供聚合正确性断言。"""

    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    community_of: dict[str, int]
    community_count: int


def generate(
    *,
    node_count: int = 5000,
    community_count: int = 40,
    internal_density: float = 0.08,
    bridge_per_node: float = 0.02,
    seed: int = 20261204,
) -> SyntheticGraph:
    """造一个社区结构已知的稀疏图。

    * 节点均分到 `community_count` 个社区，余数摊到前几个社区；
    * 社区内按 `internal_density` 连边（小团稠密）；
    * 每个节点按 `bridge_per_node` 概率连一条跨社区边（稀疏桥）；
    * 节点 `score` 与 `genes` 随社区变化，使下游 Jaccard/相关性有区分度。
    """
    if node_count < community_count >= 1 or community_count < 1:
        raise ValueError("需要 node_count >= community_count >= 1")
    if not 0.0 <= internal_density <= 1.0 or bridge_per_node < 0:
        raise ValueError("density 越界")

    rng = random.Random(seed)
    genes = [f"G{index}" for index in range(300)]
    community_of: dict[str, int] = {}
    nodes: list[dict[str, Any]] = []

    # 先确定每个节点的社区归属（均匀分片，确定性）
    base, remainder = divmod(node_count, community_count)
    index = 0
    for community in range(community_count):
        size = base + (1 if community < remainder else 0)
        # 每个社区有自己的核心基因集，成员从中抽样 → 社区内 Jaccard 高
        core = rng.sample(genes, 40)
        for _ in range(size):
            node_id = f"n{index:05d}"
            community_of[node_id] = community
            nodes.append(
                {
                    "id": node_id,
                    "label": f"C{community:02d}-N{index}",
                    "kind": "pathway",
                    "score": round(1.0 - index / node_count, 6),
                    "genes": frozenset(rng.sample(core, rng.randint(10, 25))),
                }
            )
            index += 1

    by_community: dict[int, list[int]] = {c: [] for c in range(community_count)}
    for position, community in community_of.items():
        by_community[community].append(int(position[1:]))

    edges: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def add_edge(left: int, right: int, bridge: bool) -> None:
        if left == right:
            return
        key = (min(left, right), max(left, right))
        if key in seen:
            return
        seen.add(key)
        edges.append(
            {
                "source": f"n{left:05d}",
                "target": f"n{right:05d}",
                "relation": "gene_overlap",
                "subtype": "bridge" if bridge else "within",
            }
        )

    # 社区内：确定性抽样连边。遍历所有节点对，以 internal_density 概率保留，
    # 简单且 O(n²) 只在此处一次（5k 节点即 1250 万对，可接受）。
    for members in by_community.values():
        ordered = sorted(members)
        # 先补一条链保证连通（否则孤立点会让社区检测无意义）
        for left, right in pairwise(ordered):
            add_edge(left, right, bridge=False)
        for i, left in enumerate(ordered):
            for right in ordered[i + 2 :]:  # 相邻对已由链覆盖
                if rng.random() < internal_density:
                    add_edge(left, right, bridge=False)

    # 跨社区桥：每个节点少量概率连到别的社区
    for node_id, community in community_of.items():
        if rng.random() >= bridge_per_node:
            continue
        other = (community + rng.randint(1, community_count - 1)) % community_count
        if not by_community[other]:
            continue
        left = int(node_id[1:])
        right = rng.choice(by_community[other])
        add_edge(left, right, bridge=True)

    return SyntheticGraph(
        nodes=nodes,
        edges=edges,
        community_of=community_of,
        community_count=community_count,
    )


def to_spec_input(graph: SyntheticGraph) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """转成 `build_network_spec`/`aggregate` 可直接吃的 `(nodes, edges)`。"""
    return graph.nodes, graph.edges


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=5000)
    parser.add_argument("--communities", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--json", action="store_true", help="输出完整图 JSON（不入库）")
    args = parser.parse_args()

    graph = generate(node_count=args.nodes, community_count=args.communities, seed=args.seed)
    if args.json:
        payload = {
            "community_count": graph.community_count,
            "nodes": [{**node, "genes": sorted(node["genes"])} for node in graph.nodes],
            "edges": graph.edges,
        }
        print(json.dumps(payload, ensure_ascii=False))
        return
    print(
        f"生成 {len(graph.nodes)} 节点 / {len(graph.edges)} 边 / "
        f"{graph.community_count} 个注入社区（seed={args.seed}）"
    )


if __name__ == "__main__":
    main()
