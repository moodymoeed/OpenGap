#!/usr/bin/env python3
"""
OpenGap walk-budget convergence study for the rolling TLogic backtest.

Purpose
-------
Keep everything fixed except num_walks:
  lengths    = 1 2 3
  seed       = 12
  transition = exp
  window     = 0
  processes  = 1

Default budgets:
  200, 1000, 5000

For each budget this script calls the existing:
  run_opengap_rolling_backtest.py

It then collects:
- macro metrics across rolling years
- query-weighted metrics across all strict first-appearance queries
- fold-level metrics for 2018-2022
- absolute changes from the previous walk budget

Run from TLogic_official/mycode:

PYTHONHASHSEED=0 poetry run python run_opengap_walk_convergence.py \
  --base_dataset opengap_ad \
  --years 2018 2019 2020 2021 2022 \
  --walks 200 1000 5000 \
  --seed 12 \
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


def run_budget(args, walks, summary_dir):
    before = set(summary_dir.glob("*_rolling_reference_summary.json"))

    cmd = [
        sys.executable, str(ROLLING),
        "--base_dataset", args.base_dataset,
        "--years", *map(str, args.years),
        "--walks", str(walks),
        "--seed", str(args.seed),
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
    print(f"WALK BUDGET = {walks}")
    print("#" * 100)
    subprocess.run(cmd, cwd=HERE, check=True, env=env)

    summary_path = newest_summary(summary_dir, before)
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    return summary_path, data


def get(d, key):
    v = d.get(key)
    return None if v is None else float(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dataset", default="opengap_ad")
    ap.add_argument(
        "--years", nargs="+", type=int,
        default=[2018, 2019, 2020, 2021, 2022]
    )
    ap.add_argument(
        "--walks", nargs="+", type=int,
        default=[200, 1000, 5000]
    )
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--lengths", nargs="+", type=int, default=[1, 2, 3])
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

    if len(set(args.walks)) != len(args.walks):
        raise ValueError("--walks contains duplicate values")

    if args.walks != sorted(args.walks):
        raise ValueError("Provide --walks in ascending order, e.g. 200 1000 5000")

    summary_dir = ROOT / "output" / args.base_dataset / "rolling_backtests"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    details = {}

    for walks in args.walks:
        path, data = run_budget(args, walks, summary_dir)

        # Fail-fast: every budget must evaluate exactly the same query universe.
        total_q = data.get("total_strict_first_appearance_queries")
        if rows and total_q != rows[0]["total_strict_queries"]:
            raise RuntimeError(
                f"Strict-query universe changed: first run had "
                f"{rows[0]['total_strict_queries']} but walks={walks} has {total_q}"
            )

        macro = data["macro_mean_across_years"]
        weighted = data["query_weighted_across_years"]

        row = {
            "walks": walks,
            "seed": args.seed,
            "lengths": ",".join(map(str, args.lengths)),
            "transition": args.transition,
            "window": args.window,
            "pythonhashseed": args.pythonhashseed,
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

        if rows:
            prev = rows[-1]
            for metric in [
                "macro_target_coverage",
                "macro_hits5",
                "macro_hits10",
                "macro_mrr",
                "weighted_target_coverage",
                "weighted_hits5",
                "weighted_hits10",
                "weighted_mrr",
            ]:
                cur_v = row[metric]
                prev_v = prev[metric]
                row[f"delta_vs_prev_{metric}"] = (
                    None if cur_v is None or prev_v is None else cur_v - prev_v
                )
        else:
            for metric in [
                "macro_target_coverage",
                "macro_hits5",
                "macro_hits10",
                "macro_mrr",
                "weighted_target_coverage",
                "weighted_hits5",
                "weighted_hits10",
                "weighted_mrr",
            ]:
                row[f"delta_vs_prev_{metric}"] = None

        rows.append(row)
        details[str(walks)] = data

    # Fold-level comparison: one row per budget x target year.
    fold_rows = []
    for walks, data in [(r["walks"], details[str(r["walks"])]) for r in rows]:
        for fold in data["folds"]:
            fold_rows.append({
                "walks": walks,
                "target_year": fold["target_year"],
                "strict_queries": fold["strict_first_appearance_queries"],
                "candidate_coverage":
                    fold["strict_first_appearance_candidate_coverage"],
                "target_coverage":
                    fold["strict_first_appearance_target_coverage"],
                "hits1":
                    fold["strict_first_appearance_hits1"],
                "hits5":
                    fold["strict_first_appearance_hits5"],
                "hits10":
                    fold["strict_first_appearance_hits10"],
                "mrr":
                    fold["strict_first_appearance_mrr"],
                "strict_source_pmids":
                    fold.get("audit_strict_source_pmids"),
            })

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    comparison_csv = summary_dir / f"{run_id}_walk_convergence_comparison.csv"
    fold_csv = summary_dir / f"{run_id}_walk_convergence_folds.csv"
    comparison_json = summary_dir / f"{run_id}_walk_convergence_comparison.json"

    with comparison_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with fold_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_rows)

    comparison_json.write_text(
        json.dumps(
            {
                "design": "walk-budget convergence; all else fixed",
                "configuration": {
                    "years": args.years,
                    "seed": args.seed,
                    "lengths": args.lengths,
                    "transition": args.transition,
                    "window": args.window,
                    "processes": args.processes,
                    "PYTHONHASHSEED": args.pythonhashseed,
                },
                "rows": rows,
                "fold_rows": fold_rows,
                "details": details,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 110)
    print("WALK CONVERGENCE COMPLETE")
    print("=" * 110)

    for r in rows:
        print(
            f"walks={r['walks']:<6} | "
            f"macro target_cov={r['macro_target_coverage']:.4f} | "
            f"macro H@5={r['macro_hits5']:.4f} | "
            f"macro H@10={r['macro_hits10']:.4f} | "
            f"macro MRR={r['macro_mrr']:.4f} | "
            f"weighted H@10={r['weighted_hits10']:.4f} | "
            f"weighted MRR={r['weighted_mrr']:.4f}"
        )

    print("\nAbsolute changes from previous budget:")
    for r in rows[1:]:
        print(
            f"{rows[rows.index(r)-1]['walks']} -> {r['walks']}: "
            f"Δmacro_target={r['delta_vs_prev_macro_target_coverage']:+.4f}, "
            f"Δmacro_H@10={r['delta_vs_prev_macro_hits10']:+.4f}, "
            f"Δmacro_MRR={r['delta_vs_prev_macro_mrr']:+.4f}"
        )

    print("\nWrote:", comparison_csv)
    print("Wrote:", fold_csv)
    print("Wrote:", comparison_json)


if __name__ == "__main__":
    main()
