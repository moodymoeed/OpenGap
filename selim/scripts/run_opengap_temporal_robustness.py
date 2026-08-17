#!/usr/bin/env python3
"""
OpenGap compact temporal robustness audit.

Primary configuration is assumed to be FROZEN before this script:
  walks=1000
  seed=12 (single reference seed for sensitivity diagnostics)
  lengths=1 2 3
  transition=exp
  window=0

This script does NOT search for a new best configuration.
It runs a small, pre-specified sensitivity panel around the frozen primary:

  PRIMARY      exp,  window=0   (all prior history)
  UNIFORM      unif, window=0
  RECENT_5Y    exp,  window=5
  RECENT_10Y   exp,  window=10
  RECENT_20Y   exp,  window=20

The purpose is diagnostic robustness, not tuning.

Run from TLogic_official/mycode:

PYTHONHASHSEED=0 poetry run python run_opengap_temporal_robustness.py \
  --base_dataset opengap_ad \
  --years 2018 2019 2020 2021 2022 \
  --walks 1000 \
  --seed 12 \
  --lengths 1 2 3 \
  --processes 1 \
  --entities_csv ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/entities.csv \
  --evidence_occurrences ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/evidence_occurrences.csv
"""

import argparse
import csv
import json
import os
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


def run_condition(args, label, transition, window, summary_dir):
    before = set(summary_dir.glob("*_rolling_reference_summary.json"))

    cmd = [
        sys.executable, str(ROLLING),
        "--base_dataset", args.base_dataset,
        "--years", *map(str, args.years),
        "--walks", str(args.walks),
        "--seed", str(args.seed),
        "--lengths", *map(str, args.lengths),
        "--transition", transition,
        "--window", str(window),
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
    print(f"ROBUSTNESS CONDITION {label} | transition={transition} | window={window}")
    print("#" * 100)
    subprocess.run(cmd, cwd=HERE, check=True, env=env)

    path = newest_summary(summary_dir, before)
    data = json.loads(path.read_text(encoding="utf-8"))
    return path, data


def get(d, key):
    v = d.get(key)
    return None if v is None else float(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dataset", default="opengap_ad")
    ap.add_argument("--years", nargs="+", type=int, default=[2018,2019,2020,2021,2022])
    ap.add_argument("--walks", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--lengths", nargs="+", type=int, default=[1,2,3])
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

    # Pre-specified panel. Do not alter after seeing results if this is used
    # as a reported robustness analysis.
    conditions = [
        ("PRIMARY",   "exp",  0),
        ("UNIFORM",   "unif", 0),
        ("RECENT_5Y", "exp",  5),
        ("RECENT_10Y","exp", 10),
        ("RECENT_20Y","exp", 20),
    ]

    rows = []
    details = {}
    expected_q = None

    for label, transition, window in conditions:
        path, data = run_condition(
            args, label, transition, window, summary_dir
        )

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
            "label": label,
            "transition": transition,
            "window": window,
            "walks": args.walks,
            "seed": args.seed,
            "total_strict_queries": total_q,

            "macro_candidate_coverage":
                get(macro, "strict_first_appearance_candidate_coverage"),
            "macro_target_coverage":
                get(macro, "strict_first_appearance_target_coverage"),
            "macro_hits1":
                get(macro, "strict_first_appearance_hits1"),
            "macro_hits5":
                get(macro, "strict_first_appearance_hits5"),
            "macro_hits10":
                get(macro, "strict_first_appearance_hits10"),
            "macro_mrr":
                get(macro, "strict_first_appearance_mrr"),

            "weighted_candidate_coverage":
                get(weighted, "strict_first_appearance_candidate_coverage"),
            "weighted_target_coverage":
                get(weighted, "strict_first_appearance_target_coverage"),
            "weighted_hits1":
                get(weighted, "strict_first_appearance_hits1"),
            "weighted_hits5":
                get(weighted, "strict_first_appearance_hits5"),
            "weighted_hits10":
                get(weighted, "strict_first_appearance_hits10"),
            "weighted_mrr":
                get(weighted, "strict_first_appearance_mrr"),

            "summary_json": str(path),
        }
        rows.append(row)
        details[label] = data

    primary = next(r for r in rows if r["label"] == "PRIMARY")
    compare_metrics = [
        "macro_candidate_coverage",
        "macro_target_coverage",
        "macro_hits5",
        "macro_hits10",
        "macro_mrr",
        "weighted_target_coverage",
        "weighted_hits5",
        "weighted_hits10",
        "weighted_mrr",
    ]

    for r in rows:
        for metric in compare_metrics:
            pv = primary[metric]
            rv = r[metric]
            r[f"delta_vs_primary_{metric}"] = (
                None if pv is None or rv is None else rv - pv
            )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = summary_dir / f"{run_id}_temporal_robustness.csv"
    json_path = summary_dir / f"{run_id}_temporal_robustness.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    json_path.write_text(
        json.dumps(
            {
                "purpose": (
                    "Sensitivity diagnostics around a frozen primary configuration; "
                    "not a hyperparameter search."
                ),
                "frozen_primary": {
                    "walks": args.walks,
                    "seed": args.seed,
                    "lengths": args.lengths,
                    "transition": "exp",
                    "window": 0,
                    "PYTHONHASHSEED": args.pythonhashseed,
                },
                "conditions": rows,
                "details": details,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("TEMPORAL ROBUSTNESS COMPLETE")
    print("=" * 120)
    for r in rows:
        print(
            f"{r['label']:<10} | trans={r['transition']:<4} | window={r['window']:<2} | "
            f"macro target={r['macro_target_coverage']:.4f} | "
            f"H@5={r['macro_hits5']:.4f} | "
            f"H@10={r['macro_hits10']:.4f} | "
            f"MRR={r['macro_mrr']:.4f} | "
            f"weighted H@10={r['weighted_hits10']:.4f}"
        )

    print("\nChanges vs frozen PRIMARY:")
    for r in rows[1:]:
        print(
            f"{r['label']:<10} | "
            f"Δtarget={r['delta_vs_primary_macro_target_coverage']:+.4f} | "
            f"ΔH@5={r['delta_vs_primary_macro_hits5']:+.4f} | "
            f"ΔH@10={r['delta_vs_primary_macro_hits10']:+.4f} | "
            f"ΔMRR={r['delta_vs_primary_macro_mrr']:+.4f}"
        )

    print("\nWrote:", csv_path)
    print("Wrote:", json_path)


if __name__ == "__main__":
    main()
