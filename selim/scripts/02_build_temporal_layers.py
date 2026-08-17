#!/usr/bin/env python3
"""
Step 2A — Build immutable temporal data layers from the audited PubTator relations.

Inputs
------
outputs/relations_primary.csv

Outputs
-------
outputs/evidence_occurrences.csv
    One normalized relation mention per PMID after primary entity/data QC.

outputs/temporal_facts.csv
    One UNIQUE (head, relation, tail, year) fact for TLogic-style temporal input.
    Multiple papers supporting the same fact/year are aggregated as evidence.

outputs/first_appearance.csv
    Earliest observed year of each (head, relation, tail) triple.
    This is for OpenGap emergence / Future Link Hit Rate analysis, NOT the
    primary TLogic training representation.

outputs/entities.csv
    Stable entity registry.

outputs/temporal_layer_manifest.json
    Counts, hashes and invariants for reproducibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_of(year: int) -> str:
    if year <= 2021:
        return "train"
    if year == 2022:
        return "validation"
    return "test"


def join_unique(values):
    return "|".join(sorted({str(x) for x in values if pd.notna(x) and str(x) != ""}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="outputs/relations_primary.csv")
    ap.add_argument("--output-dir", default="outputs")
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src)
    required = {
        "pmid", "year", "head_key", "head_name", "head_type",
        "relation", "tail_key", "tail_name", "tail_type", "relation_score"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["pmid"] = df["pmid"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)
    df["split"] = df["year"].map(split_of)

    # Layer 1: evidence occurrences. Keep source-level evidence.
    evidence_cols = [
        c for c in [
            "pmid", "year", "split", "paper_title",
            "head_key", "head_name", "head_type", "head_id",
            "relation_raw", "relation", "relation_vocab_status", "relation_score",
            "tail_key", "tail_name", "tail_type", "tail_id",
            "orientation_changed", "orientation_policy"
        ] if c in df.columns
    ]
    evidence = df[evidence_cols].copy()
    evidence = evidence.sort_values(
        ["year", "pmid", "head_key", "relation", "tail_key"]
    ).reset_index(drop=True)
    evidence.to_csv(out / "evidence_occurrences.csv", index=False)

    # Layer 2: unique temporal facts. Avoid counting the same fact multiple times
    # in the same year merely because several papers mention it.
    fact_keys = ["head_key", "relation", "tail_key", "year"]
    facts = (
        df.groupby(fact_keys, as_index=False)
        .agg(
            head_name=("head_name", "first"),
            head_type=("head_type", "first"),
            tail_name=("tail_name", "first"),
            tail_type=("tail_type", "first"),
            evidence_pmids=("pmid", join_unique),
            evidence_count=("pmid", "nunique"),
            extraction_score_mean=("relation_score", "mean"),
            extraction_score_max=("relation_score", "max"),
            extraction_score_min=("relation_score", "min"),
        )
    )
    facts["split"] = facts["year"].map(split_of)
    facts = facts[
        [
            "head_key", "head_name", "head_type",
            "relation",
            "tail_key", "tail_name", "tail_type",
            "year", "split",
            "evidence_count", "evidence_pmids",
            "extraction_score_mean", "extraction_score_max", "extraction_score_min",
        ]
    ].sort_values(["year", "relation", "head_key", "tail_key"])
    facts.to_csv(out / "temporal_facts.csv", index=False)

    # Layer 3: first appearance, used only for OpenGap emergence evaluation.
    first = (
        facts.sort_values(["year", "head_key", "relation", "tail_key"])
        .groupby(["head_key", "relation", "tail_key"], as_index=False)
        .first()
    )
    first = first.rename(columns={"year": "first_year", "split": "first_split"})
    first.to_csv(out / "first_appearance.csv", index=False)

    # Stable entity registry.
    heads = df[["head_key", "head_name", "head_type"]].rename(
        columns={"head_key": "entity_key", "head_name": "entity_name", "head_type": "entity_type"}
    )
    tails = df[["tail_key", "tail_name", "tail_type"]].rename(
        columns={"tail_key": "entity_key", "tail_name": "entity_name", "tail_type": "entity_type"}
    )
    entities = (
        pd.concat([heads, tails], ignore_index=True)
        .drop_duplicates("entity_key")
        .sort_values(["entity_type", "entity_key"])
    )
    entities.to_csv(out / "entities.csv", index=False)

    # Invariants.
    assert not facts.duplicated(fact_keys).any(), "Duplicate temporal fact survived aggregation."
    assert not first.duplicated(["head_key", "relation", "tail_key"]).any()
    assert (facts["evidence_count"] >= 1).all()
    assert set(facts["split"]) <= {"train", "validation", "test"}

    manifest = {
        "source_file": str(src),
        "source_sha256": sha256_file(src),
        "evidence_occurrences": int(len(evidence)),
        "unique_temporal_facts": int(len(facts)),
        "unique_typed_triples": int(len(first)),
        "unique_entities": int(len(entities)),
        "temporal_facts_by_split": facts["split"].value_counts().to_dict(),
        "first_appearances_by_split": first["first_split"].value_counts().to_dict(),
        "facts_with_multiple_pmid_support": int((facts["evidence_count"] >= 2).sum()),
        "max_papers_supporting_one_fact_year": int(facts["evidence_count"].max()) if len(facts) else 0,
    }

    for filename in [
        "evidence_occurrences.csv", "temporal_facts.csv",
        "first_appearance.csv", "entities.csv"
    ]:
        manifest[f"{filename}_sha256"] = sha256_file(out / filename)

    (out / "temporal_layer_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
