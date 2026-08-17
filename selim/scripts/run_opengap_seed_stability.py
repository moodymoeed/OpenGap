#!/usr/bin/env python3
"""
Seed-stability study for the OpenGap rolling TLogic backtest.

Design
------
Compare candidate walk budgets across multiple random seeds while keeping
everything else fixed.

Default:
  walks: 200, 1000
  seeds: 12, 42, 2026, 7, 123
  lengths: 1 2 3
  transition: exp
  window: 0
  processes: 1
  rolling years: 2018-2022

For every (walks, seed) pair, this script calls:
  run_opengap_rolling_backtest.py

It then reports mean/std/min/max across seeds for:
  target coverage, Hits@5, Hits@10, MRR
for both macro-across-year and query-weighted metrics.

Run from TLogic_official/mycode:

PYTHONHASHSEED=0 poetry run python run_opengap_seed_stability.py \
  --base_dataset opengap_ad \
  --years 2018 2019 2020 2021 2022 \
  --walks 200 1000 \
  --seeds 12 42 2026 7 123 \
  --lengths 1 2 3 \
  --transition exp \
  --window 0 \
  --processes 1 \
  --entities_csv ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/entities.csv \
  --evidence_occurrences ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/evidence_occurrences.csv
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROLLING = HERE / "run_opengap_rolling_backtest.py"


def newest_summary(folder: Path, before):
    after = set(folder.glob("*_rolling_reference_summary.json"))
    new = sorted(after - before, key=lambda p: p.stat().st_mtime)
    if len(new) != 1:
        raise RuntimeError(
            f"Expected exactly one new rolling summary, found {len(new)}: "
            f"{[p.name for p in new]}"
        )
    return new[0]


def run_one(args, walks, seed, summary_dir):
    before = set(summary_dir.glob("*_rolling_reference_summary.json"))

    cmd = [
        sys.executable, str(ROLLING),
        "--base_dataset", args.base_dataset,
        "--years", *map(str, args.years),
        "--walks", str(walks),
        "--seed", str(seed),
        "--lengths", *map(str, args.lengths),
        "--transition", args.transition,
        "--window", str(args.window),
        "--processes", str(args.processes),
    ]

    if args.entities_csv:
        cmd += ["--entities_csv", str(Path(args.entities_csv).expanduser())]
    if args.evidence_occurrences:
        cmd += [
            "--evidence_occurrences",
            str(Path(args.evidence_occurrences).expanduser()),
        ]

    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(args.pythonhashseed)

    print("\n" + "#" * 100)
    print(f"SEED STABILITY | walks={walks} | seed={seed}")
    print("#" * 100)
    subprocess.run(cmd, cwd=HERE, check=True, env=env)

    path = newest_summary(summary_dir, before)
    data = json.loads(path.read_text(encoding="utf-8"))
    return path, data


def f(d, key):
    v = d.get(key)
    return None if v is None else float(v)


def summarize(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return {"mean": None, "std": None, "min": None, "max": None}
    return {
        "mean": statistics.mean(vals),
        "std": statistics.stdev(vals) if len(vals) >= 2 else 0.0,
        "min": min(vals),
        "max": max(vals),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dataset", default="opengap_ad")
    ap.add_argument("--years", nargs="+", type=int, default=[2018,2019,2020,2021,2022])
    ap.add_argument("--walks", nargs="+", type=int, default=[200,1000])
    ap.add_argument("--seeds", nargs="+", type=int, default=[12,42,2026,7,123])
    ap.add_argument("--lengths", nargs="+", type=int, default=[1,2,3])
    ap.add_argument("--transition", default="exp")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--pythonhashseed", type=int, default=0)
    ap.add_argument("--entities_csv", default=None)
    ap.add_argument("--evidence_occurrences", default=None)
    args = ap.parse_args()

    if not ROLLING.exists():
        raise FileNotFoundError(
            f"Missing {ROLLING}. Put run_opengap_rolling_backtest.py in mycode first."
        )

    summary_dir = ROOT / "output" / args.base_dataset / "rolling_backtests"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    details = {}

    expected_q = None

    for walks in args.walks:
        for seed in args.seeds:
            path, data = run_one(args, walks, seed, summary_dir)

            total_q = data.get("total_strict_first_appearance_queries")
            if expected_q is None:
                expected_q = total_q
            elif total_q != expected_q:
                raise RuntimeError(
                    f"Strict query universe changed: expected {expected_q}, got {total_q}"
                )

            macro = data["macro_mean_across_years"]
            weighted = data["query_weighted_across_years"]

            row = {
                "walks": walks,
                "seed": seed,
                "total_strict_queries": total_q,

                "macro_candidate_coverage":
                    f(macro, "strict_first_appearance_candidate_coverage"),
                "macro_target_coverage":
                    f(macro, "strict_first_appearance_target_coverage"),
                "macro_hits1":
                    f(macro, "strict_first_appearance_hits1"),
                "macro_hits5":
                    f(macro, "strict_first_appearance_hits5"),
                "macro_hits10":
                    f(macro, "strict_first_appearance_hits10"),
                "macro_mrr":
                    f(macro, "strict_first_appearance_mrr"),

                "weighted_candidate_coverage":
                    f(weighted, "strict_first_appearance_candidate_coverage"),
                "weighted_target_coverage":
                    f(weighted, "strict_first_appearance_target_coverage"),
                "weighted_hits1":
                    f(weighted, "strict_first_appearance_hits1"),
                "weighted_hits5":
                    f(weighted, "strict_first_appearance_hits5"),
                "weighted_hits10":
                    f(weighted, "strict_first_appearance_hits10"),
                "weighted_mrr":
                    f(weighted, "strict_first_appearance_mrr"),

                "summary_json": str(path),
            }
            rows.append(row)
            details[f"{walks}_{seed}"] = data

    metric_names = [
        "macro_target_coverage",
        "macro_hits5",
        "macro_hits10",
        "macro_mrr",
        "weighted_target_coverage",
        "weighted_hits5",
        "weighted_hits10",
        "weighted_mrr",
    ]

    aggregate_rows = []
    for walks in args.walks:
        subset = [r for r in rows if r["walks"] == walks]
        agg = {
            "walks": walks,
            "num_seeds": len(subset),
            "total_strict_queries_per_run": expected_q,
        }
        for m in metric_names:
            s = summarize([r[m] for r in subset])
            for stat, value in s.items():
                agg[f"{m}_{stat}"] = value
        aggregate_rows.append(agg)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_csv = summary_dir / f"{run_id}_seed_stability_runs.csv"
    agg_csv = summary_dir / f"{run_id}_seed_stability_summary.csv"
    out_json = summary_dir / f"{run_id}_seed_stability_summary.json"

    with raw_csv.open("w", newline="", encoding="utf-8") as fobj:
        w = csv.DictWriter(fobj, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with agg_csv.open("w", newline="", encoding="utf-8") as fobj:
        w = csv.DictWriter(fobj, fieldnames=list(aggregate_rows[0].keys()))
        w.writeheader()
        w.writerows(aggregate_rows)

    out_json.write_text(
        json.dumps(
            {
                "design": "walk-budget x random-seed stability study",
                "configuration": {
                    "years": args.years,
                    "walks": args.walks,
                    "seeds": args.seeds,
                    "lengths": args.lengths,
                    "transition": args.transition,
                    "window": args.window,
                    "processes": args.processes,
                    "PYTHONHASHSEED": args.pythonhashseed,
                },
                "runs": rows,
                "aggregate_by_walk_budget": aggregate_rows,
                "details": details,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 116)
    print("SEED STABILITY COMPLETE")
    print("=" * 116)

    for a in aggregate_rows:
        print(
            f"walks={a['walks']:<5} | "
            f"macro target={a['macro_target_coverage_mean']:.4f}±{a['macro_target_coverage_std']:.4f} | "
            f"macro H@5={a['macro_hits5_mean']:.4f}±{a['macro_hits5_std']:.4f} | "
            f"macro H@10={a['macro_hits10_mean']:.4f}±{a['macro_hits10_std']:.4f} | "
            f"macro MRR={a['macro_mrr_mean']:.4f}±{a['macro_mrr_std']:.4f} | "
            f"weighted H@10={a['weighted_hits10_mean']:.4f}±{a['weighted_hits10_std']:.4f} | "
            f"weighted MRR={a['weighted_mrr_mean']:.4f}±{a['weighted_mrr_std']:.4f}"
        )

    print("\nWrote:", raw_csv)
    print("Wrote:", agg_csv)
    print("Wrote:", out_json)


if __name__ == "__main__":
    main()
