#!/usr/bin/env python3
"""
Audit provenance clustering for strict first-appearance validation queries.

Run from TLogic_official/mycode:

poetry run python audit_strict_validation_provenance.py \
  --query_table ../output/opengap_ad/170826080026_r[1,2,3]_n200_exp_s12_cands_r[1,2,3]_w0_score_12[0.1,0.5]_first_appearance_query_table_valid.csv \
  --evidence ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/evidence_occurrences.csv

What it does
------------
- keeps only strict_forecastable first-appearance queries
- joins each query back to source-level evidence using
  (head_key, relation, tail_key, year)
- reports PMID/title provenance
- shows whether multiple "successful queries" come from the same paper
- never changes the evaluation set or model outputs
"""

import argparse
import pandas as pd
from pathlib import Path


def pick(df, choices, label):
    for c in choices:
        if c in df.columns:
            return c
    raise ValueError(f"Could not find {label}. Tried: {choices}. Available: {list(df.columns)}")


def to_bool(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query_table", required=True)
    ap.add_argument("--evidence", required=True)
    args = ap.parse_args()

    qpath = Path(args.query_table).expanduser()
    epath = Path(args.evidence).expanduser()

    q = pd.read_csv(qpath)
    e = pd.read_csv(epath)

    strict_col = pick(q, ["strict_forecastable"], "strict flag")
    q = q[to_bool(q[strict_col])].copy()

    # Query-table schema
    qh = pick(q, ["head_key"], "query head key")
    qr = pick(q, ["relation"], "query relation")
    qt = pick(q, ["tail_key"], "query tail key")
    qy = pick(q, ["year"], "query year")

    # Evidence schema
    eh = pick(e, ["head_key", "head"], "evidence head key")
    er = pick(e, ["relation"], "evidence relation")
    et = pick(e, ["tail_key", "tail"], "evidence tail key")
    ey = pick(e, ["year", "timestamp"], "evidence year")
    epmid = pick(e, ["pmid", "source_pmid"], "PMID")
    etitle = pick(e, ["paper_title", "title"], "paper title")

    # Normalize join types.
    for df, cols in [(q, [qh, qr, qt]), (e, [eh, er, et])]:
        for c in cols:
            df[c] = df[c].astype(str)
    q[qy] = pd.to_numeric(q[qy], errors="coerce").astype("Int64")
    e[ey] = pd.to_numeric(e[ey], errors="coerce").astype("Int64")

    merged = q.merge(
        e,
        left_on=[qh, qr, qt, qy],
        right_on=[eh, er, et, ey],
        how="left",
        suffixes=("_query", "_evidence"),
    )

    # Build compact provenance per query.
    base_cols = [
        c for c in [
            "query_index", qy, "head_name", qh, qr, "tail_name", qt,
            "candidate_count", "target_present", "target_rank",
            "hits@1", "hits@3", "hits@5", "hits@10"
        ] if c in q.columns
    ]

    grouped = []
    for _, row in q.iterrows():
        mask = (
            (merged[qh].astype(str) == str(row[qh])) &
            (merged[qr].astype(str) == str(row[qr])) &
            (merged[qt].astype(str) == str(row[qt])) &
            (merged[qy] == row[qy])
        )
        m = merged[mask]
        pmids = sorted({str(x) for x in m[epmid].dropna().tolist()})
        titles = sorted({str(x) for x in m[etitle].dropna().tolist()})
        rec = {c: row[c] for c in base_cols}
        rec["supporting_pmids"] = "|".join(pmids)
        rec["supporting_pmid_count"] = len(pmids)
        rec["supporting_titles"] = " || ".join(titles)
        rec["provenance_found"] = len(pmids) > 0
        grouped.append(rec)

    out = pd.DataFrame(grouped)
    out_path = qpath.with_name(qpath.stem + "_provenance_audit.csv")
    out.to_csv(out_path, index=False)

    print(f"Strict queries: {len(out)}")
    print(f"Queries with provenance found: {int(out['provenance_found'].sum())}/{len(out)}")
    print()

    if "hits@10" in out.columns:
        hit = out[to_bool(out["hits@10"])]
        print(f"Strict Hits@10 queries: {len(hit)}")
        hit_pmids = set()
        for x in hit["supporting_pmids"].fillna(""):
            hit_pmids.update(p for p in str(x).split("|") if p)
        print(f"Distinct source PMIDs behind Hits@10 queries: {len(hit_pmids)}")
        if hit_pmids:
            print("PMIDs:", ", ".join(sorted(hit_pmids)))
        print()

    # Paper-level clustering table.
    exploded = out.copy()
    exploded["supporting_pmids"] = exploded["supporting_pmids"].fillna("").str.split("|")
    exploded = exploded.explode("supporting_pmids")
    exploded = exploded[exploded["supporting_pmids"] != ""]
    if len(exploded):
        paper = (
            exploded.groupby("supporting_pmids")
            .agg(
                strict_queries=("supporting_pmids", "size"),
                hits10=("hits@10", lambda s: int(to_bool(s).sum())) if "hits@10" in exploded.columns else ("supporting_pmids", "size"),
            )
            .sort_values(["hits10", "strict_queries"], ascending=False)
        )
        print("PAPER-LEVEL CLUSTERING")
        print(paper.to_string())
        paper_path = qpath.with_name(qpath.stem + "_paper_clustering.csv")
        paper.to_csv(paper_path)
        print(f"\nWrote: {paper_path}")

    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
