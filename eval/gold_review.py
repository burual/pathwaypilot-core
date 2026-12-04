"""eval/gold_review.py — 20 条抽检的第二意见（**AI 复核，非人工金标**）。

⚠️ 来源声明（必须随数据一起读）：
- 复核方是 AI，不是人。``reviewer=ai-review``，``gold_manifest.json`` 明确标注。
- 判据是通路名的领域语义 + KGML 节点表的客观事实（基因通道两条），
  **不是**从 ``assistant_labels.py`` 的 GOLD 抄来的；抽样脚本也不读既有 qrels。
- 它可与代理标注并列作第二意见对照，但**不能**作为"人工金标上 NDCG 提升"
  的证据对外声明。要解除验收表 ⚠️，仍需真正的人工双盲复核。

等级：2=就是它，1=同机制家族/部分覆盖，0=不会点开。未列出的候选默认 0。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

__all__ = ["RATIONALES", "REVIEW", "REVIEWER", "main"]

REVIEWER = "ai-review"

#: 独立判定：qid -> {docid: grade}。只写正例（1/2），其余默认 0。
REVIEW: dict[str, dict[str, int]] = {
    # exact
    "q03": {"hsa03440": 2, "hsa03450": 1, "hsa03460": 1, "hsa03430": 1, "hsa03420": 1},
    "q06": {"hsa04216": 2, "hsa04217": 1, "hsa04215": 1, "hsa04210": 1},
    # alias
    "q11": {"hsa04064": 2},
    "q16": {"hsa04156": 2, "hsa04215": 1, "hsa04210": 1},
    # functional（全量 8 条）
    "q19": {
        "hsa04210": 2,
        "hsa04115": 2,
        "hsa04215": 1,
        "hsa04217": 1,
        "hsa04216": 1,
        "hsa04218": 1,
    },
    "q20": {"hsa03440": 2, "hsa03450": 2, "hsa03460": 1},
    "q21": {
        "hsa04012": 2,
        "hsa04014": 2,
        "hsa04010": 1,
        "hsa04015": 1,
        "hsa04370": 1,
        "hsa04630": 1,
    },
    "q22": {"hsa04110": 2, "hsa04218": 1},
    "q23": {"hsa04217": 2},
    "q24": {"hsa04370": 2},
    "q25": {"hsa04120": 2, "hsa03050": 2},
    "q26": {"hsa04130": 2},
    # zh
    "q32": {"hsa04216": 2, "hsa04217": 1, "hsa04215": 1, "hsa04210": 1},
    "q34": {"hsa00190": 2},
    # gene（KGML 节点表客观验证）
    "q35": {"hsa03440": 2, "hsa03460": 2, "hsa04120": 2},
    "q39": {"hsa04550": 2, "hsa04630": 2},
    # ambiguous
    "q42": {"hsa04390": 2, "hsa04392": 1},
    "q43": {
        "hsa01212": 2,
        "hsa00061": 1,
        "hsa00062": 1,
        "hsa00071": 1,
        "hsa01040": 1,
        "hsa00590": 1,
        "hsa00591": 1,
        "hsa00592": 1,
    },
    # noisy
    "q48": {
        "hsa04010": 1,
        "hsa04012": 1,
        "hsa04014": 1,
        "hsa04015": 1,
        "hsa04115": 1,
        "hsa04310": 1,
        "hsa04330": 1,
        "hsa04340": 1,
        "hsa04390": 1,
        "hsa04370": 1,
        "hsa04371": 1,
        "hsa04350": 1,
        "hsa04630": 1,
    },
    # unanswerable: q50 自噬语料无对应通路，全 0（REVIEW 里不列出）
}

#: 判据摘要，供审计；key 同 REVIEW
RATIONALES: dict[str, str] = {
    "q03": "HR=2；NHEJ/Fanconi 同为 DSB 修复=1；MMR/NER 属其他修复分支=1",
    "q06": "Ferroptosis=2；Necroptosis/Apoptosis 同属调节性细胞死亡=1",
    "q11": "NF-kappa B 通路即答案；其余 signaling 通路非同家族=0",
    "q16": "ISR=2；ISR 下游可致凋亡，Apoptosis=1",
    "q19": "DNA 损伤后命运决定=p53+Apoptosis=2；其他 RCD 与衰老=1",
    "q20": "DSB 修复=HR+NHEJ=2；Fanconi 参与 HR 修复=1；BER/MMR 非 DSB=0",
    "q21": "RTK 典型=ErbB/Ras=2；MAPK/Rap1/VEGF/JAK-STAT 为下游或同家族=1",
    "q22": "Cell cycle=2；Senescence 为周期停滞结局=1",
    "q23": "炎症性程序性坏死=Necroptosis=2；Apoptosis 机制不同=0",
    "q24": "低氧应答主通路=VEGF=2；语料无 HIF-1",
    "q25": "泛素标记+蛋白降解=Ubiquitin mediated proteolysis+Proteasome=2",
    "q26": "囊泡与质膜融合=SNARE=2",
    "q32": "铁死亡=Ferroptosis=2；其他 RCD=1",
    "q34": "氧化磷酸化=Oxidative phosphorylation=2",
    "q35": "KGML 节点表：BRCA1 位于 HR/Fanconi/Ubiquitin proteolysis",
    "q39": "KGML 节点表：STAT3 位于 JAK-STAT/多能性通路",
    "q42": "Hippo=2；multiple species 变体=1",
    "q43": "Fatty acid metabolism=2；biosynthesis/elongation/degradation 等子集=1",
    "q48": "拼写变体 signalng=signaling；所有 signaling 通路=1",
    "q50": "自噬语料无对应通路（无 Autophagy），全 0",
}

_EVAL_DIR = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 20 条抽检第二意见（AI 复核）")
    parser.add_argument("--sample", type=Path, default=_EVAL_DIR / "gold_sample.json")
    parser.add_argument("--out", type=Path, default=_EVAL_DIR / "gold.jsonl")
    parser.add_argument("--manifest", type=Path, default=_EVAL_DIR / "gold_manifest.json")
    args = parser.parse_args(argv)

    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    qids = [row["qid"] for row in sample["queries"]]
    unknown = set(REVIEW) - set(qids)
    if unknown:
        raise SystemExit(f"REVIEW 含非抽样 qid: {sorted(unknown)}")

    rows = [
        {"qid": qid, "docid": docid, "grade": grade}
        for qid in qids
        for docid, grade in sorted(REVIEW.get(qid, {}).items())
    ]
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )

    manifest = {
        "reviewer": REVIEWER,
        "is_human_gold": False,
        "sampled_at": sample["meta"]["sampled_at"],
        "reviewed_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "seed": sample["meta"]["seed"],
        "n_queries": len(qids),
        "n_labels": len(rows),
        "method": "通路名领域语义 + KGML 节点表客观验证（基因通道）",
        "disclaimer": (
            "AI 第二意见，非人工金标；不可用于'人工标注上指标提升'的对外声明。"
            "正式结论仍需至少 20 条 query 的真正人工双盲复核。"
        ),
        "rationales": RATIONALES,
    }
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"写入 {len(rows)} 条等级 / {len(qids)} 条 query -> {args.out}")
    print(f"来源声明 -> {args.manifest}（reviewer={REVIEWER}, is_human_gold=false）")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
