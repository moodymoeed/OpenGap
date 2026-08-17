#!/usr/bin/env python3
"""
OpenGap hub-history sensitivity diagnostic for official TLogic.

Question
--------
How much of the strict first-appearance forecasting signal depends on the
dominant Alzheimer Disease hub as a historical reasoning node?

Design
------
For each rolling year (default 2018-2022), run the frozen primary TLogic config
under two conditions:

  FULL_GRAPH:
      normal historical training graph

  NO_HUB_HISTORY:
      remove every TRAIN edge incident to the specified hub entity
      (default Disease:D000544 = Alzheimer Disease)
      while keeping validation/test query files unchanged.

Evaluation uses a FIXED query universe defined from the original unfiltered
base temporal graph. This avoids redefining "strict forecastable" after hub
removal.

Two evaluation subsets are reported:
  1) all fixed strict first-appearance queries
  2) fixed strict queries whose head and tail are NOT the hub

Subset (2) is the cleaner intermediate-hub diagnostic: the query itself does
not ask about the hub, but historical paths through the hub have been removed.

This is a sensitivity diagnostic, NOT a new hyperparameter search.

Run from TLogic_official/mycode:

PYTHONHASHSEED=0 poetry run python run_opengap_hub_sensitivity.py \
  --base_dataset opengap_ad \
  --years 2018 2019 2020 2021 2022 \
  --hub_entity 'Disease:D000544' \
  --walks 1000 \
  --seed 12 \
  --lengths 1 2 3 \
  --transition exp \
  --window 0 \
  --processes 1
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from grapher import Grapher

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_ROOT = ROOT / "data"
OUTPUT_ROOT = ROOT / "output"


def read_quads(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            p = line.split("\t")
            if len(p) != 4:
                raise ValueError(f"{path}:{line_no}: expected 4 tab-separated fields")
            s, r, o, t = p
            rows.append((s, r, o, int(t)))
    return rows


def write_quads(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for s, r, o, t in rows:
            f.write(f"{s}\t{r}\t{o}\t{t}\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_all_rows(base_dir):
    rows = []
    for name in ["train.txt", "valid.txt", "test.txt"]:
        rows += read_quads(base_dir / name)
    return sorted(set(rows), key=lambda x: (x[3], x[1], x[0], x[2]))


def first_seen(rows):
    triple, ent, rel = {}, {}, {}
    for s, r, o, y in rows:
        triple[(s, r, o)] = min(triple.get((s, r, o), y), y)
        ent[s] = min(ent.get(s, y), y)
        ent[o] = min(ent.get(o, y), y)
        rel[r] = min(rel.get(r, y), y)
    return triple, ent, rel


def fixed_strict_queries(all_rows, year):
    triple, ent, rel = first_seen(all_rows)
    out = []
    for s, r, o, y in all_rows:
        if y != year:
            continue
        if triple[(s, r, o)] != y:
            continue
        if ent[s] < y and ent[o] < y and rel[r] < y:
            out.append((s, r, o, y))
    return out


def load_mapping(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    # Official datasets normally store name -> integer id.
    if all(isinstance(v, int) for v in d.values()):
        return d
    # Fail-safe for accidental reversed mapping.
    if all(str(k).isdigit() for k in d):
        return {str(v): int(k) for k, v in d.items()}
    raise ValueError(f"Could not interpret mapping file: {path}")


def copy_mappings(base_dir, fold_dir):
    for name in ["entity2id.json", "relation2id.json", "ts2id.json"]:
        shutil.copy2(base_dir / name, fold_dir / name)


def make_fold(base_dir, all_rows, year, condition, hub_entity):
    fold_name = f"{base_dir.name}_hubsens_{condition.lower()}_{year}"
    fold_dir = DATA_ROOT / fold_name
    fold_dir.mkdir(parents=True, exist_ok=True)

    train_full = [q for q in all_rows if q[3] < year]
    valid = [q for q in all_rows if q[3] == year]
    test = [q for q in all_rows if q[3] > year]

    if condition == "FULL_GRAPH":
        train = train_full
    elif condition == "NO_HUB_HISTORY":
        train = [
            q for q in train_full
            if q[0] != hub_entity and q[2] != hub_entity
        ]
    else:
        raise ValueError(condition)

    if not train or not valid or not test:
        raise ValueError(
            f"Invalid fold {year}/{condition}: "
            f"train={len(train)}, valid={len(valid)}, test={len(test)}"
        )

    write_quads(fold_dir / "train.txt", train)
    write_quads(fold_dir / "valid.txt", valid)
    write_quads(fold_dir / "test.txt", test)
    copy_mappings(base_dir, fold_dir)

    manifest = {
        "condition": condition,
        "year": year,
        "hub_entity": hub_entity,
        "train_full_facts": len(train_full),
        "train_kept_facts": len(train),
        "train_removed_hub_incident_facts": len(train_full) - len(train),
        "valid_facts": len(valid),
        "hashes": {
            "train": sha256(fold_dir / "train.txt"),
            "valid": sha256(fold_dir / "valid.txt"),
            "test": sha256(fold_dir / "test.txt"),
        },
    }
    (fold_dir / "hub_sensitivity_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return fold_name, manifest


def newest_new_file(directory, pattern, before):
    after = set(directory.glob(pattern))
    new = sorted(after - before, key=lambda p: p.stat().st_mtime)
    if len(new) != 1:
        raise RuntimeError(
            f"Expected exactly one new {pattern} in {directory}, "
            f"found {[x.name for x in new]}"
        )
    return new[0]


def run_official(args, fold_name):
    out_dir = OUTPUT_ROOT / fold_name
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(args.pythonhashseed)

    before_rules = set(out_dir.glob("*_rules.json"))
    cmd = [
        sys.executable, "learn.py",
        "-d", fold_name,
        "-l", *map(str, args.lengths),
        "-n", str(args.walks),
        "--transition_distr", args.transition,
        "-p", str(args.processes),
        "-s", str(args.seed),
    ]
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, cwd=HERE, check=True, env=env)
    rules = newest_new_file(out_dir, "*_rules.json", before_rules)

    before_cands = set(out_dir.glob("*_cands_*.json"))
    cmd = [
        sys.executable, "apply.py",
        "-d", fold_name,
        "--test_data", "valid",
        "-r", rules.name,
        "-l", *map(str, args.lengths),
        "-w", str(args.window),
        "-p", str(args.processes),
    ]
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, cwd=HERE, check=True, env=env)
    cands = newest_new_file(out_dir, "*_cands_*.json", before_cands)

    return rules, cands


def filter_other_true_answers(query, candidates, original_valid):
    s, r, o, t = map(int, query)
    out = dict(candidates)
    for q in original_valid:
        qs, qr, qo, qt = map(int, q)
        if qs == s and qr == r and qt == t and qo != o:
            out.pop(qo, None)
    return out


def rank_target(target, candidates, num_entities):
    if target not in candidates:
        return num_entities
    target_score = candidates[target]
    ordered = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)
    for idx, (_, score) in enumerate(ordered, 1):
        if score == target_score:
            return idx
    raise RuntimeError("Target score missing")


def summarize(records):
    n = len(records)
    if n == 0:
        return {
            "queries": 0,
            "candidate_coverage": None,
            "target_coverage": None,
            "hits1": None,
            "hits5": None,
            "hits10": None,
            "mrr": None,
        }

    no_cands = sum(r["candidate_count"] == 0 for r in records)
    target_present = sum(r["target_present"] for r in records)
    ranks = [r["rank"] for r in records]

    return {
        "queries": n,
        "candidate_coverage": (n - no_cands) / n,
        "target_coverage": target_present / n,
        "hits1": sum(x <= 1 for x in ranks) / n,
        "hits5": sum(x <= 5 for x in ranks) / n,
        "hits10": sum(x <= 10 for x in ranks) / n,
        "mrr": sum(1.0 / x for x in ranks) / n,
    }


def evaluate_fixed(fold_name, cands_path, strict_keys, hub_entity):
    data = Grapher(str(DATA_ROOT / fold_name) + "/")
    original_valid = data.valid_idx[:len(data.valid_idx)//2]
    num_entities = len(data.id2entity)

    raw = json.loads(cands_path.read_text(encoding="utf-8"))
    all_cands = {
        int(k): {int(c): score for c, score in v.items()}
        for k, v in raw.items()
    }

    entity2id = load_mapping(DATA_ROOT / fold_name / "entity2id.json")
    rel2id = load_mapping(DATA_ROOT / fold_name / "relation2id.json")

    strict_id_keys = {
        (entity2id[s], rel2id[r], entity2id[o], y)
        for s, r, o, y in strict_keys
    }
    hub_id = entity2id[hub_entity]

    records = []
    for i, q in enumerate(original_valid):
        s, r, o, y = map(int, q)
        if (s, r, o, y) not in strict_id_keys:
            continue

        raw_c = all_cands.get(i, {})
        filt = filter_other_true_answers(q, raw_c, original_valid)
        rank = rank_target(o, filt, num_entities)

        records.append({
            "query_index": i,
            "s": s,
            "r": r,
            "o": o,
            "y": y,
            "candidate_count": len(filt),
            "target_present": o in filt,
            "rank": rank,
            "hub_endpoint": (s == hub_id or o == hub_id),
        })

    if len(records) != len(strict_keys):
        raise RuntimeError(
            f"Fixed strict query mismatch for {fold_name}: "
            f"expected {len(strict_keys)}, found {len(records)}"
        )

    all_metrics = summarize(records)
    nonhub = [r for r in records if not r["hub_endpoint"]]
    nonhub_metrics = summarize(nonhub)
    return all_metrics, nonhub_metrics, records


def mean_or_none(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def weighted_mean(rows, metric, qfield):
    denom = sum(r[qfield] for r in rows if r[metric] is not None)
    if denom == 0:
        return None
    return sum(r[metric] * r[qfield] for r in rows if r[metric] is not None) / denom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dataset", default="opengap_ad")
    ap.add_argument("--years", nargs="+", type=int, default=[2018,2019,2020,2021,2022])
    ap.add_argument("--hub_entity", default="Disease:D000544")
    ap.add_argument("--walks", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--lengths", nargs="+", type=int, default=[1,2,3])
    ap.add_argument("--transition", default="exp")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--pythonhashseed", type=int, default=0)
    args = ap.parse_args()

    base_dir = DATA_ROOT / args.base_dataset
    if not base_dir.exists():
        raise FileNotFoundError(base_dir)

    entity2id = load_mapping(base_dir / "entity2id.json")
    if args.hub_entity not in entity2id:
        raise ValueError(
            f"Hub entity '{args.hub_entity}' not found. "
            f"Check entity2id.json or pass --hub_entity explicitly."
        )

    all_rows = canonical_all_rows(base_dir)
    conditions = ["FULL_GRAPH", "NO_HUB_HISTORY"]

    fold_rows = []
    detail_rows = []
    expected_total_strict = None

    for condition in conditions:
        for year in args.years:
            strict = fixed_strict_queries(all_rows, year)
            if expected_total_strict is None:
                pass

            fold_name, manifest = make_fold(
                base_dir, all_rows, year, condition, args.hub_entity
            )

            print("\n" + "=" * 100)
            print(f"{condition} | year={year} | fixed strict queries={len(strict)}")
            print(
                f"historical facts removed due hub="
                f"{manifest['train_removed_hub_incident_facts']}"
            )
            print("=" * 100)

            rules, cands = run_official(args, fold_name)
            all_m, nonhub_m, recs = evaluate_fixed(
                fold_name, cands, strict, args.hub_entity
            )

            row = {
                "condition": condition,
                "year": year,
                "removed_hub_history_facts":
                    manifest["train_removed_hub_incident_facts"],

                "all_queries": all_m["queries"],
                "all_candidate_coverage": all_m["candidate_coverage"],
                "all_target_coverage": all_m["target_coverage"],
                "all_hits1": all_m["hits1"],
                "all_hits5": all_m["hits5"],
                "all_hits10": all_m["hits10"],
                "all_mrr": all_m["mrr"],

                "nonhub_queries": nonhub_m["queries"],
                "nonhub_candidate_coverage": nonhub_m["candidate_coverage"],
                "nonhub_target_coverage": nonhub_m["target_coverage"],
                "nonhub_hits1": nonhub_m["hits1"],
                "nonhub_hits5": nonhub_m["hits5"],
                "nonhub_hits10": nonhub_m["hits10"],
                "nonhub_mrr": nonhub_m["mrr"],

                "rules_file": rules.name,
                "candidates_file": cands.name,
            }
            fold_rows.append(row)

            for rec in recs:
                detail_rows.append({
                    "condition": condition,
                    "year": year,
                    **rec,
                })

    # Aggregate by condition.
    aggregates = []
    metrics = [
        "all_candidate_coverage", "all_target_coverage",
        "all_hits5", "all_hits10", "all_mrr",
        "nonhub_candidate_coverage", "nonhub_target_coverage",
        "nonhub_hits5", "nonhub_hits10", "nonhub_mrr",
    ]

    for condition in conditions:
        rows = [r for r in fold_rows if r["condition"] == condition]
        agg = {"condition": condition}
        for metric in metrics:
            agg[f"macro_{metric}"] = mean_or_none([r[metric] for r in rows])

        for metric in [
            "all_candidate_coverage", "all_target_coverage",
            "all_hits5", "all_hits10", "all_mrr"
        ]:
            agg[f"weighted_{metric}"] = weighted_mean(rows, metric, "all_queries")

        for metric in [
            "nonhub_candidate_coverage", "nonhub_target_coverage",
            "nonhub_hits5", "nonhub_hits10", "nonhub_mrr"
        ]:
            agg[f"weighted_{metric}"] = weighted_mean(
                rows, metric, "nonhub_queries"
            )

        agg["total_all_queries"] = sum(r["all_queries"] for r in rows)
        agg["total_nonhub_queries"] = sum(r["nonhub_queries"] for r in rows)
        agg["mean_removed_hub_history_facts"] = statistics.mean(
            r["removed_hub_history_facts"] for r in rows
        )
        aggregates.append(agg)

    full = next(a for a in aggregates if a["condition"] == "FULL_GRAPH")
    nohub = next(a for a in aggregates if a["condition"] == "NO_HUB_HISTORY")

    deltas = {}
    for metric in [
        "macro_nonhub_candidate_coverage",
        "macro_nonhub_target_coverage",
        "macro_nonhub_hits5",
        "macro_nonhub_hits10",
        "macro_nonhub_mrr",
        "weighted_nonhub_target_coverage",
        "weighted_nonhub_hits10",
        "weighted_nonhub_mrr",
    ]:
        deltas[f"delta_nohub_vs_full_{metric}"] = nohub[metric] - full[metric]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = OUTPUT_ROOT / args.base_dataset / "rolling_backtests"
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_csv = out_dir / f"{run_id}_hub_sensitivity_folds.csv"
    agg_csv = out_dir / f"{run_id}_hub_sensitivity_summary.csv"
    detail_csv = out_dir / f"{run_id}_hub_sensitivity_queries.csv"
    out_json = out_dir / f"{run_id}_hub_sensitivity.json"

    with open(fold_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_rows)

    with open(agg_csv, "w", newline="", encoding="utf-8") as f:
        fields = list(aggregates[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(aggregates)

    with open(detail_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader()
        w.writerows(detail_rows)

    out_json.write_text(
        json.dumps(
            {
                "purpose": "Dominant-hub historical path sensitivity diagnostic",
                "hub_entity": args.hub_entity,
                "frozen_configuration": {
                    "walks": args.walks,
                    "seed": args.seed,
                    "lengths": args.lengths,
                    "transition": args.transition,
                    "window": args.window,
                    "PYTHONHASHSEED": args.pythonhashseed,
                },
                "aggregates": aggregates,
                "nonhub_endpoint_deltas": deltas,
                "folds": fold_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("HUB SENSITIVITY COMPLETE")
    print("=" * 120)
    for a in aggregates:
        print(
            f"{a['condition']:<16} | "
            f"nonhub N={a['total_nonhub_queries']} | "
            f"macro target={a['macro_nonhub_target_coverage']:.4f} | "
            f"H@5={a['macro_nonhub_hits5']:.4f} | "
            f"H@10={a['macro_nonhub_hits10']:.4f} | "
            f"MRR={a['macro_nonhub_mrr']:.4f} | "
            f"weighted H@10={a['weighted_nonhub_hits10']:.4f}"
        )

    print("\nNO_HUB_HISTORY changes vs FULL_GRAPH on NON-HUB-ENDPOINT queries:")
    print(
        f"Δtarget={deltas['delta_nohub_vs_full_macro_nonhub_target_coverage']:+.4f} | "
        f"ΔH@5={deltas['delta_nohub_vs_full_macro_nonhub_hits5']:+.4f} | "
        f"ΔH@10={deltas['delta_nohub_vs_full_macro_nonhub_hits10']:+.4f} | "
        f"ΔMRR={deltas['delta_nohub_vs_full_macro_nonhub_mrr']:+.4f}"
    )

    print("\nWrote:", fold_csv)
    print("Wrote:", agg_csv)
    print("Wrote:", detail_csv)
    print("Wrote:", out_json)


if __name__ == "__main__":
    main()
