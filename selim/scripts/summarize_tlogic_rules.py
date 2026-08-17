#!/usr/bin/env python3
"""
Summarize learned rules from the official TLogic repository.

Run from TLogic_official/mycode with Poetry:
  poetry run python summarize_tlogic_rules.py \
      -d opengap_ad \
      -r <rules.json>

Outputs:
  ../output/<dataset>/<rules_stem>_summary.csv
  ../output/<dataset>/<rules_stem>_relation_coverage.csv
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
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()

    dataset_dir = Path("../data") / args.dataset
    output_dir = Path("../output") / args.dataset
    rules_path = output_dir / args.rules

    data = Grapher(str(dataset_dir) + "/")
    rules_raw = json.load(open(rules_path, encoding="utf-8"))
    rules = {int(k): v for k, v in rules_raw.items()}

    rows = []
    for head_rel_id, rel_rules in rules.items():
        for rule in rel_rules:
            body_names = [data.id2relation[int(x)] for x in rule["body_rels"]]
            rows.append({
                "head_relation_id": head_rel_id,
                "head_relation": data.id2relation[head_rel_id],
                "length": len(rule["body_rels"]),
                "confidence": rule["conf"],
                "rule_support": rule["rule_supp"],
                "body_support": rule["body_supp"],
                "body_relations": " -> ".join(body_names),
                "var_constraints": json.dumps(rule["var_constraints"]),
                "verbalized_rule": verbalize_rule(rule.copy(), data.id2relation),
            })

    rows.sort(
        key=lambda r: (
            -float(r["confidence"]),
            -int(r["rule_support"]),
            -int(r["body_support"]),
            r["head_relation"],
            int(r["length"]),
        )
    )

    summary_path = output_dir / f"{rules_path.stem}_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "head_relation_id", "head_relation", "length", "confidence",
            "rule_support", "body_support", "body_relations",
            "var_constraints", "verbalized_rule"
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Coverage across ALL forward + inverse relations known to Grapher.
    coverage_rows = []
    for rel_id in sorted(data.id2relation):
        rel_rules = rules.get(rel_id, [])
        by_len = Counter(len(r["body_rels"]) for r in rel_rules)
        coverage_rows.append({
            "relation_id": rel_id,
            "relation": data.id2relation[rel_id],
            "has_rules": bool(rel_rules),
            "num_rules": len(rel_rules),
            "length1": by_len.get(1, 0),
            "length2": by_len.get(2, 0),
            "length3": by_len.get(3, 0),
            "max_confidence": max((r["conf"] for r in rel_rules), default=0),
            "max_rule_support": max((r["rule_supp"] for r in rel_rules), default=0),
        })

    coverage_path = output_dir / f"{rules_path.stem}_relation_coverage.csv"
    with open(coverage_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(coverage_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(coverage_rows)

    print("\nRELATION COVERAGE")
    print("-" * 78)
    for r in coverage_rows:
        status = "YES" if r["has_rules"] else "NO "
        print(
            f"{status}  {r['relation']:<28} "
            f"rules={r['num_rules']:<3} "
            f"L1/L2/L3={r['length1']}/{r['length2']}/{r['length3']} "
            f"max_conf={r['max_confidence']}"
        )

    print(f"\nTOP {min(args.top, len(rows))} LEARNED RULES")
    print("-" * 78)
    for i, r in enumerate(rows[:args.top], 1):
        print(
            f"{i:>2}. conf={float(r['confidence']):.4f} "
            f"rule_supp={r['rule_support']} body_supp={r['body_support']} "
            f"L{r['length']}  {r['head_relation']}"
        )
        print(f"    {r['verbalized_rule']}")

    print(f"\nWrote: {summary_path}")
    print(f"Wrote: {coverage_path}")


if __name__ == "__main__":
    main()
