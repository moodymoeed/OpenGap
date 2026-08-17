#!/usr/bin/env python3
"""
Supplementary type-constrained reranking for the already-generated autonomous
OpenGap predictions.

IMPORTANT
---------
This script DOES NOT retrain TLogic and DOES NOT change the frozen primary
result. It is a post-hoc structural diagnostic.

It uses ONLY pre-cutoff historical graph structure to derive admissible
relation-specific entity-type signatures.

Example:
  If ASSOCIATE was historically observed for Gene->Disease and Gene->Gene,
  only those signatures are retained for ASSOCIATE predictions.

It also removes self-loops (head == tail), which are invalid as OpenGap
candidate scientific gaps under the current entity-relation schema.

Inputs
------
- frozen canonical dataset
- autonomous prediction CSV produced by generate_autonomous_opengap_flhr.py

Outputs
-------
- filtered/reranked prediction CSV
- summary JSON
- Top-N FLHR before vs after structural filtering

Run from TLogic_official/mycode:

PYTHONHASHSEED=0 poetry run python filter_autonomous_predictions_by_schema.py \
  --dataset opengap_ad_final_frozen \
  --predictions_csv /path/to/*_AUTONOMOUS_GAP_PREDICTIONS.csv \
  --cutoff 2023 \
  --top_n 10 25 50 100
"""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from grapher import Grapher

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_ROOT = ROOT / "data"
OUTPUT_ROOT = ROOT / "output"


def original_half(arr):
    return arr[: len(arr) // 2]


def entity_type(key: str):
    if ":" not in key:
        return "UNKNOWN"
    return key.split(":", 1)[0]


def load_prediction_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["global_rank"] = int(row["global_rank"])
            row["head_id"] = int(row["head_id"])
            row["relation_id"] = int(row["relation_id"])
            row["tail_id"] = int(row["tail_id"])
            row["tlogic_score"] = float(row["tlogic_score"])
            row["future_hit_2023plus"] = str(
                row["future_hit_2023plus"]
            ).lower() in {"true", "1", "yes"}
            row["future_hit_2023_2025"] = str(
                row["future_hit_2023_2025"]
            ).lower() in {"true", "1", "yes"}
            rows.append(row)
    return rows


def historical_type_signatures(data, cutoff):
    train = original_half(data.train_idx)
    valid = original_half(data.valid_idx)
    test = original_half(data.test_idx)

    sigs = defaultdict(set)
    counts = defaultdict(lambda: defaultdict(int))

    for q in list(train) + list(valid) + list(test):
        s, r, o, t = map(int, q)
        if t >= cutoff:
            continue

        rel_name = str(data.id2relation[r])
        if rel_name.startswith("_"):
            continue

        hs = str(data.id2entity[s])
        ts = str(data.id2entity[o])
        sig = (entity_type(hs), entity_type(ts))
        sigs[rel_name].add(sig)
        counts[rel_name][sig] += 1

    return sigs, counts


def summarize(rows, top_n):
    out = []
    for n in top_n:
        subset = rows[:n]
        denom = len(subset)
        hits_all = sum(x["future_hit_2023plus"] for x in subset)
        hits_complete = sum(x["future_hit_2023_2025"] for x in subset)
        out.append({
            "N": n,
            "actual_predictions_available": denom,
            "future_hits_2023plus": hits_all,
            "flhr_2023plus": hits_all / denom if denom else None,
            "future_hits_2023_2025": hits_complete,
            "flhr_2023_2025": hits_complete / denom if denom else None,
            "distinct_heads": len({x["head_id"] for x in subset}),
            "distinct_relations": len({x["relation_id"] for x in subset}),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="opengap_ad_final_frozen")
    ap.add_argument("--predictions_csv", required=True)
    ap.add_argument("--cutoff", type=int, default=2023)
    ap.add_argument("--top_n", nargs="+", type=int, default=[10,25,50,100])
    ap.add_argument(
        "--min_signature_support",
        type=int,
        default=1,
        help=(
            "Minimum number of pre-cutoff historical facts required for an "
            "(head_type, tail_type) signature to be admissible for a relation."
        ),
    )
    args = ap.parse_args()

    data_dir = DATA_ROOT / args.dataset
    if not data_dir.exists():
        raise FileNotFoundError(data_dir)

    pred_path = Path(args.predictions_csv).expanduser()
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)

    data = Grapher(str(data_dir) + "/")
    rows = load_prediction_rows(pred_path)
    sigs, counts = historical_type_signatures(data, args.cutoff)

    before = sorted(rows, key=lambda x: x["global_rank"])

    kept = []
    removed_self = 0
    removed_signature = 0

    for row in before:
        h_key = row["head_key"]
        t_key = row["tail_key"]
        rel = row["relation"]

        if row["head_id"] == row["tail_id"]:
            removed_self += 1
            continue

        sig = (entity_type(h_key), entity_type(t_key))
        support = counts.get(rel, {}).get(sig, 0)

        if support < args.min_signature_support:
            removed_signature += 1
            continue

        row = dict(row)
        row["head_type"] = sig[0]
        row["tail_type"] = sig[1]
        row["historical_signature_support"] = support
        kept.append(row)

    # Preserve original TLogic score ordering after structural filtering.
    kept.sort(
        key=lambda x: (-x["tlogic_score"], x["relation_id"], x["head_id"], x["tail_id"])
    )

    for i, row in enumerate(kept, 1):
        row["schema_filtered_rank"] = i

    before_summary = summarize(before, args.top_n)
    after_summary = summarize(kept, args.top_n)

    out_dir = OUTPUT_ROOT / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    out_csv = out_dir / f"{run_id}_AUTONOMOUS_SCHEMA_FILTERED_PREDICTIONS.csv"
    out_json = out_dir / f"{run_id}_AUTONOMOUS_SCHEMA_FILTERED_REPORT.json"

    if kept:
        fields = [
            "schema_filtered_rank",
            "global_rank",
            "head_id",
            "head_key",
            "head_type",
            "relation_id",
            "relation",
            "tail_id",
            "tail_key",
            "tail_type",
            "historical_signature_support",
            "tlogic_score",
            "known_before_cutoff",
            "first_observed_year",
            "future_hit_2023plus",
            "future_hit_2023_2025",
            "earliest_future_pmid",
            "earliest_future_title",
        ]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in kept:
                w.writerow({k: row.get(k, "") for k in fields})

    serializable_sigs = {
        rel: [
            {
                "head_type": h,
                "tail_type": t,
                "historical_support": counts[rel][(h,t)],
            }
            for h, t in sorted(sigset)
            if counts[rel][(h,t)] >= args.min_signature_support
        ]
        for rel, sigset in sorted(sigs.items())
    }

    report = {
        "purpose": (
            "Post-hoc structural/type sensitivity diagnostic. "
            "Frozen TLogic scores are not retrained or altered."
        ),
        "dataset": args.dataset,
        "source_predictions": str(pred_path),
        "cutoff": args.cutoff,
        "rules": {
            "remove_self_loops": True,
            "relation_type_signature_source": f"historical facts with year < {args.cutoff}",
            "min_signature_support": args.min_signature_support,
        },
        "counts": {
            "input_predictions": len(before),
            "removed_self_loops": removed_self,
            "removed_unsupported_type_signatures": removed_signature,
            "kept_predictions": len(kept),
        },
        "historical_relation_type_signatures": serializable_sigs,
        "topn_before_filter": before_summary,
        "topn_after_filter": after_summary,
    }

    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 120)
    print("AUTONOMOUS SCHEMA / TYPE SENSITIVITY COMPLETE")
    print("=" * 120)
    print(
        f"input={len(before)} | "
        f"removed_self_loops={removed_self} | "
        f"removed_bad_type_signature={removed_signature} | "
        f"kept={len(kept)}"
    )

    print("\nTOP-N BEFORE -> AFTER")
    for b, a in zip(before_summary, after_summary):
        print(
            f"TOP {b['N']:<3} | "
            f"before hits={b['future_hits_2023plus']:<2} "
            f"FLHR={b['flhr_2023plus']:.4f} | "
            f"after hits={a['future_hits_2023plus']:<2} "
            f"FLHR={a['flhr_2023plus']:.4f}"
        )

    print("\nTOP 10 AFTER STRUCTURAL FILTER")
    print("-" * 120)
    for row in kept[:10]:
        hit = "HIT" if row["future_hit_2023plus"] else "MISS"
        print(
            f"#{row['schema_filtered_rank']:02d} | "
            f"{row['head_key']} --{row['relation']}--> {row['tail_key']} | "
            f"{row['head_type']}->{row['tail_type']} | "
            f"hist_sig_support={row['historical_signature_support']} | "
            f"score={row['tlogic_score']:.6f} | {hit} | "
            f"first={row['first_observed_year']} | "
            f"PMID={row['earliest_future_pmid']}"
        )

    print("\nWrote:", out_csv if kept else "(no filtered predictions)")
    print("Wrote:", out_json)


if __name__ == "__main__":
    main()
