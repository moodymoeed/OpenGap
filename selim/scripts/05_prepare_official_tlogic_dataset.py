#!/usr/bin/env python3
"""
Step 3A — Prepare a dataset directory for the OFFICIAL TLogic repository.

Input:
    outputs/temporal_facts.csv

Output:
    tlogic_data/opengap_ad/
        train.txt
        valid.txt
        test.txt
        entity2id.json
        relation2id.json
        ts2id.json
        dataset_manifest.json

Important:
- DO NOT add inverse relations here. TLogic's Grapher adds them automatically.
- Timestamp IDs are the actual publication years, not ordinal positions.
  Therefore TLogic window=5 really means five calendar years in this PoC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="outputs/temporal_facts.csv")
    ap.add_argument("--dataset-name", default="opengap_ad")
    ap.add_argument("--out-root", default="tlogic_data")
    args = ap.parse_args()

    facts = pd.read_csv(args.facts)
    out = Path(args.out_root) / args.dataset_name
    out.mkdir(parents=True, exist_ok=True)

    # Stable deterministic mappings.
    entities = sorted(set(facts["head_key"]) | set(facts["tail_key"]))
    relations = sorted(facts["relation"].unique())
    years = sorted(int(x) for x in facts["year"].unique())

    entity2id = {e: i for i, e in enumerate(entities)}
    relation2id = {r: i for i, r in enumerate(relations)}

    # TLogic compares/subtracts timestamp IDs during rule application.
    # Actual year values preserve real calendar gaps.
    ts2id = {str(y): y for y in years}

    (out / "entity2id.json").write_text(
        json.dumps(entity2id, indent=2), encoding="utf-8"
    )
    (out / "relation2id.json").write_text(
        json.dumps(relation2id, indent=2), encoding="utf-8"
    )
    (out / "ts2id.json").write_text(
        json.dumps(ts2id, indent=2), encoding="utf-8"
    )

    split_map = {"train": "train.txt", "validation": "valid.txt", "test": "test.txt"}

    manifests = {}
    for split, filename in split_map.items():
        g = facts[facts["split"] == split].copy()
        g = g.sort_values(["year", "head_key", "relation", "tail_key"])

        lines = [
            f"{r.head_key}\t{r.relation}\t{r.tail_key}\t{int(r.year)}"
            for r in g.itertuples()
        ]
        path = out / filename
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        manifests[split] = {
            "facts": int(len(g)),
            "sha256": sha(path),
            "year_min": int(g["year"].min()) if len(g) else None,
            "year_max": int(g["year"].max()) if len(g) else None,
        }

    # Hard invariants.
    assert not facts.duplicated(["head_key", "relation", "tail_key", "year"]).any()
    assert facts[facts["split"] == "train"]["year"].max() <= 2021
    assert set(facts[facts["split"] == "validation"]["year"]) <= {2022}
    assert facts[facts["split"] == "test"]["year"].min() >= 2023
    assert len(entity2id) == len(set(entity2id.values()))
    assert len(relation2id) == len(set(relation2id.values()))
    assert years == sorted(ts2id.values())

    manifest = {
        "dataset_name": args.dataset_name,
        "format": "subject<TAB>predicate<TAB>object<TAB>timestamp",
        "inverse_relations_in_input": False,
        "note": "Official TLogic Grapher adds inverse relations automatically.",
        "timestamp_policy": "actual publication year used as timestamp ID",
        "entities": len(entity2id),
        "relations_before_tlogic_inverse_expansion": len(relation2id),
        "years": years,
        "splits": manifests,
    }
    (out / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
