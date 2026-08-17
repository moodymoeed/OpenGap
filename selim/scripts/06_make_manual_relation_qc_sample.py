#!/usr/bin/env python3
"""
Step 2D — Generate a deterministic, stratified manual relation-QC sample.

The sample intentionally spans:
- relation classes;
- confidence bands;
- chronological splits;
and always includes rare relations where possible.

Input:
    outputs/relations_primary.csv
    data/alzheimer_pubmed.csv

Output:
    outputs/manual_relation_qc_sample.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def score_band(x):
    if x < 0.60: return "<0.60"
    if x < 0.80: return "0.60-0.79"
    if x < 0.90: return "0.80-0.89"
    if x < 0.98: return "0.90-0.97"
    return ">=0.98"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relations", default="outputs/relations_primary.csv")
    ap.add_argument("--papers", default="data/alzheimer_pubmed.csv")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--output", default="outputs/manual_relation_qc_sample.csv")
    args = ap.parse_args()

    rel = pd.read_csv(args.relations)
    papers = pd.read_csv(args.papers)
    papers["pmid"] = papers["pmid"].astype(str).str.replace(r"\.0$", "", regex=True)
    rel["pmid"] = rel["pmid"].astype(str).str.replace(r"\.0$", "", regex=True)

    rel["score_band"] = rel["relation_score"].map(score_band)

    # Always include all examples of very rare relation types up to 5 each.
    counts = rel["relation"].value_counts()
    rare_relations = counts[counts <= 10].index.tolist()
    selected_parts = []
    for relation in rare_relations:
        g = rel[rel["relation"] == relation].sort_values(
            ["relation_score", "year", "pmid"]
        )
        selected_parts.append(g.head(min(5, len(g))))

    already = (
        pd.concat(selected_parts).index
        if selected_parts else pd.Index([], dtype=int)
    )

    remaining = rel.drop(index=already, errors="ignore").copy()
    remaining["stratum"] = (
        remaining["relation"].astype(str) + "|" +
        remaining["score_band"].astype(str) + "|" +
        remaining["split"].astype(str)
    )

    # Round-robin deterministic sampling across strata.
    strata = {
        k: g.sort_values(["relation_score", "year", "pmid"])
        for k, g in remaining.groupby("stratum")
    }
    chosen_idx = []
    position = 0
    while len(chosen_idx) < max(0, args.n - len(already)):
        added = False
        for key in sorted(strata):
            g = strata[key]
            if position < len(g):
                chosen_idx.append(g.index[position])
                added = True
                if len(chosen_idx) >= args.n - len(already):
                    break
        if not added:
            break
        position += 1

    selected = pd.concat(
        selected_parts + ([rel.loc[chosen_idx]] if chosen_idx else []),
        ignore_index=True,
    ).drop_duplicates(
        ["pmid", "head_key", "relation", "tail_key"]
    ).head(args.n)

    selected = selected.merge(
        papers[["pmid", "title", "abstract"]],
        on="pmid", how="left", suffixes=("", "_source")
    )

    cols = [
        "pmid", "year", "split", "relation_score", "score_band",
        "head_name", "head_type", "relation", "tail_name", "tail_type",
        "title", "abstract",
    ]
    selected = selected[[c for c in cols if c in selected.columns]]
    selected["both_entities_supported_by_text"] = ""
    selected["relation_semantics_supported"] = ""
    selected["manual_decision"] = ""  # VALID / INVALID / UNCERTAIN
    selected["manual_notes"] = ""

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output, index=False)

    print(f"Wrote {len(selected)} manual-QC rows to {args.output}")
    print(selected.groupby(["relation", "score_band"]).size().to_string())


if __name__ == "__main__":
    main()
