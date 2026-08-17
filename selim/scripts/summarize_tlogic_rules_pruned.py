#!/usr/bin/env python3
"""
Summarize the EXACT rule bank that TLogic apply.py would keep under the
standard OpenGap reference pruning thresholds.

Run from TLogic_official/mycode:
  poetry run python summarize_tlogic_rules_pruned.py \
      -d opengap_ad \
      -r <rules.json> \
      --min_conf 0.01 \
      --min_body_support 2 \
      --top 40
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from grapher import Grapher
from rule_learning import verbalize_rule


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", required=True)
    ap.add_argument("-r", "--rules", required=True)
    ap.add_argument("--min_conf", type=float, default=0.01)
    ap.add_argument("--min_body_support", type=int, default=2)
    ap.add_argument("--top", type=int, default=40)
    args = ap.parse_args()

    dataset_dir = Path("../data") / args.dataset
    output_dir = Path("../output") / args.dataset
    rules_path = output_dir / args.rules

    data = Grapher(str(dataset_dir) + "/")
    rules_raw = json.load(open(rules_path, encoding="utf-8"))
    rules = {int(k): v for k, v in rules_raw.items()}

    raw_total = sum(len(v) for v in rules.values())

    kept = {}
    dropped = []
    for rel_id, rel_rules in rules.items():
        kept_rules = []
        for rule in rel_rules:
            ok = (
                float(rule["conf"]) >= args.min_conf
                and int(rule["body_supp"]) >= args.min_body_support
            )
            if ok:
                kept_rules.append(rule)
            else:
                dropped.append((rel_id, rule))
        kept[rel_id] = kept_rules

    kept_total = sum(len(v) for v in kept.values())

    rows = []
    for head_rel_id, rel_rules in kept.items():
        for rule in rel_rules:
            head_name = data.id2relation[head_rel_id]
            body_names = [data.id2relation[int(x)] for x in rule["body_rels"]]
            length = len(body_names)
            persistence = (
                length == 1 and body_names[0] == head_name
            )
            rows.append({
                "head_relation_id": head_rel_id,
                "head_relation": head_name,
                "length": length,
                "confidence": float(rule["conf"]),
                "rule_support": int(rule["rule_supp"]),
                "body_support": int(rule["body_supp"]),
                "body_relations": " -> ".join(body_names),
                "persistence_rule": persistence,
                "verbalized_rule": verbalize_rule(rule.copy(), data.id2relation),
            })

    rows.sort(
        key=lambda r: (
            -r["confidence"],
            -r["rule_support"],
            -r["body_support"],
            r["head_relation"],
            r["length"],
        )
    )

    print(f"RAW RULES: {raw_total}")
    print(f"KEPT AFTER PRUNING: {kept_total}")
    print(f"DROPPED: {len(dropped)}")
    print(
        f"Thresholds: conf >= {args.min_conf}, "
        f"body_support >= {args.min_body_support}"
    )

    print("\nPRUNED RELATION COVERAGE")
    print("-" * 86)
    for rel_id in sorted(data.id2relation):
        rel_rules = kept.get(rel_id, [])
        by_len = Counter(len(r["body_rels"]) for r in rel_rules)
        print(
            f"{'YES' if rel_rules else 'NO ':<3} "
            f"{data.id2relation[rel_id]:<28} "
            f"rules={len(rel_rules):<3} "
            f"L1/L2/L3={by_len.get(1,0)}/{by_len.get(2,0)}/{by_len.get(3,0)} "
            f"max_conf={max((float(r['conf']) for r in rel_rules), default=0):.6f}"
        )

    print(f"\nTOP {min(args.top, len(rows))} APPLIED RULES")
    print("-" * 86)
    for i, r in enumerate(rows[:args.top], 1):
        flag = " [PERSISTENCE]" if r["persistence_rule"] else ""
        print(
            f"{i:>2}. conf={r['confidence']:.4f} "
            f"rule_supp={r['rule_support']} body_supp={r['body_support']} "
            f"L{r['length']} {r['head_relation']}{flag}"
        )
        print(f"    {r['verbalized_rule']}")

    out = output_dir / f"{rules_path.stem}_pruned_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        fn = list(rows[0].keys()) if rows else [
            "head_relation_id","head_relation","length","confidence",
            "rule_support","body_support","body_relations",
            "persistence_rule","verbalized_rule"
        ]
        w = csv.DictWriter(f, fieldnames=fn)
        w.writeheader()
        w.writerows(rows)

    print(f"\nWrote: {out}")


if __name__ == "__main__":
    main()
