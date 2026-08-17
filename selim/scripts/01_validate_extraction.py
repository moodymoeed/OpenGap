#!/usr/bin/env python3
"""
Step 1 quality-control report.

Run AFTER 01_extract_pubtator_relations.py.
It creates:
- outputs/manual_review_sample.csv
- outputs/step1_qc_report.txt
"""

from pathlib import Path
import json
import pandas as pd

PRIMARY = Path("outputs/relations_primary.csv")
QC = Path("outputs/extraction_qc.json")

df = pd.read_csv(PRIMARY)
with QC.open("r", encoding="utf-8") as f:
    qc = json.load(f)

lines = []
lines.append("STEP 1 — TEMPORAL RELATION EXTRACTION QC")
lines.append("=" * 48)
lines.append(f"Input papers: {qc['input_papers']}")
lines.append(f"Primary relations: {qc['primary_relations']}")
lines.append(f"Unique primary entities: {qc['unique_primary_entities']}")
lines.append(
    f"Papers with >=1 primary relation: "
    f"{qc['papers_with_at_least_one_primary_relation']} "
    f"({qc['primary_relation_coverage_pct']}%)"
)
lines.append("")
lines.append("Chronological split:")
for k, v in qc["split_counts"].items():
    lines.append(f"  {k}: {v}")

lines.append("")
lines.append("Relation counts:")
for k, v in sorted(qc["primary_relation_counts"].items(), key=lambda x: -x[1]):
    lines.append(f"  {k}: {v}")

if not df.empty:
    # Deterministic, stratified-ish manual review: up to 3 rows per relation,
    # then fill to 25 rows.
    picks = []
    for relation, group in df.groupby("relation", sort=True):
        picks.append(group.sort_values(["year", "pmid"]).head(3))
    sample = pd.concat(picks, ignore_index=True) if picks else df.head(0)
    if len(sample) < 25:
        remaining = df.drop(index=sample.index, errors="ignore")
        sample = pd.concat([sample, remaining.head(25-len(sample))], ignore_index=True)
    sample = sample.head(25).copy()
    sample["manual_valid_relation"] = ""
    sample["manual_direction_or_semantics_ok"] = ""
    sample["manual_comment"] = ""
    sample.to_csv("outputs/manual_review_sample.csv", index=False)

    lines.append("")
    lines.append("Manual review:")
    lines.append(
        "  Open outputs/manual_review_sample.csv and verify 20–25 examples."
    )
    lines.append(
        "  A high-quality PoC should report this review rather than assuming "
        "automatic extraction is perfect."
    )

Path("outputs/step1_qc_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
