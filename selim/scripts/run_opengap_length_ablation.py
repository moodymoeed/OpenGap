#!/usr/bin/env python3
"""
Run the four pre-specified rule-length ablations for the OpenGap rolling backtest.

This intentionally does NOT search over arbitrary combinations.
It compares the paper-style ablations:
  L1 only, L2 only, L3 only, and L1+L2+L3.

Run from TLogic_official/mycode:

PYTHONHASHSEED=0 poetry run python run_opengap_length_ablation.py \
  --base_dataset opengap_ad \
  --years 2018 2019 2020 2021 2022 \
  --walks 200 \
  --seed 12 \
  --entities_csv ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/entities.csv \
  --evidence_occurrences ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/evidence_occurrences.csv

It calls the existing run_opengap_rolling_backtest.py once per configuration,
then collects the newly-created rolling summary JSONs into one comparison CSV/JSON.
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


def newest_summary(folder, before):
    after = set(folder.glob("*_rolling_reference_summary.json"))
    new = sorted(after - before, key=lambda p: p.stat().st_mtime)
    if len(new) != 1:
        raise RuntimeError(
            f"Expected exactly one new rolling summary, found {len(new)}: "
            f"{[p.name for p in new]}"
        )
    return new[0]


def run_config(args, lengths, label, summary_dir):
    before = set(summary_dir.glob("*_rolling_reference_summary.json"))
    cmd = [
        sys.executable, str(ROLLING),
        "--base_dataset", args.base_dataset,
        "--years", *map(str, args.years),
        "--walks", str(args.walks),
        "--seed", str(args.seed),
        "--lengths", *map(str, lengths),
        "--transition", args.transition,
        "--window", str(args.window),
        "--processes", str(args.processes),
    ]
    if args.entities_csv:
        cmd += ["--entities_csv", str(Path(args.entities_csv).expanduser())]
    if args.evidence_occurrences:
        cmd += [
            "--evidence_occurrences",
            str(Path(args.evidence_occurrences).expanduser())
        ]

    env = dict(os.environ)
    env.setdefault("PYTHONHASHSEED", "0")

    print("\n" + "#" * 100)
    print(f"ABLATION {label}: lengths={lengths}")
    print("#" * 100)
    subprocess.run(cmd, cwd=HERE, check=True, env=env)

    path = newest_summary(summary_dir, before)
    data = json.loads(path.read_text(encoding="utf-8"))
    return path, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dataset", default="opengap_ad")
    ap.add_argument("--years", nargs="+", type=int, default=[2018,2019,2020,2021,2022])
    ap.add_argument("--walks", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--transition", default="exp")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--entities_csv", default=None)
    ap.add_argument("--evidence_occurrences", default=None)
    args = ap.parse_args()

    if not ROLLING.exists():
        raise FileNotFoundError(
            f"Missing {ROLLING}. Put run_opengap_rolling_backtest.py in mycode first."
        )

    summary_dir = ROOT / "output" / args.base_dataset / "rolling_backtests"
    summary_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("L1", [1]),
        ("L2", [2]),
        ("L3", [3]),
        ("ALL", [1,2,3]),
    ]

    rows = []
    details = {}

    for label, lengths in configs:
        path, data = run_config(args, lengths, label, summary_dir)
        macro = data["macro_mean_across_years"]
        weighted = data["query_weighted_across_years"]

        row = {
            "label": label,
            "lengths": ",".join(map(str, lengths)),
            "walks": args.walks,
            "seed": args.seed,
            "total_strict_queries": data.get("total_strict_first_appearance_queries"),
            "macro_candidate_coverage": macro.get("strict_first_appearance_candidate_coverage"),
            "macro_target_coverage": macro.get("strict_first_appearance_target_coverage"),
            "macro_hits1": macro.get("strict_first_appearance_hits1"),
            "macro_hits5": macro.get("strict_first_appearance_hits5"),
            "macro_hits10": macro.get("strict_first_appearance_hits10"),
            "macro_mrr": macro.get("strict_first_appearance_mrr"),
            "weighted_candidate_coverage": weighted.get("strict_first_appearance_candidate_coverage"),
            "weighted_target_coverage": weighted.get("strict_first_appearance_target_coverage"),
            "weighted_hits1": weighted.get("strict_first_appearance_hits1"),
            "weighted_hits5": weighted.get("strict_first_appearance_hits5"),
            "weighted_hits10": weighted.get("strict_first_appearance_hits10"),
            "weighted_mrr": weighted.get("strict_first_appearance_mrr"),
            "summary_json": str(path),
        }
        rows.append(row)
        details[label] = data

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = summary_dir / f"{run_id}_length_ablation_comparison.csv"
    json_path = summary_dir / f"{run_id}_length_ablation_comparison.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    json_path.write_text(
        json.dumps(
            {
                "design": "pre-specified L1 vs L2 vs L3 vs ALL ablation",
                "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "0"),
                "rows": rows,
                "details": details,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 100)
    print("LENGTH ABLATION COMPLETE")
    print("=" * 100)
    cols = [
        "label", "total_strict_queries", "macro_target_coverage",
        "macro_hits5", "macro_hits10", "macro_mrr",
        "weighted_hits10", "weighted_mrr"
    ]
    for r in rows:
        print(" | ".join(f"{c}={r[c]}" for c in cols))
    print("\nWrote:", csv_path)
    print("Wrote:", json_path)


if __name__ == "__main__":
    main()
