#!/usr/bin/env python3
"""
OpenGap rolling historical backtest orchestrator for the OFFICIAL TLogic code.

Run from TLogic_official/mycode inside the Poetry environment, e.g.:

poetry run python run_opengap_rolling_backtest.py \
  --base_dataset opengap_ad \
  --years 2018 2019 2020 2021 2022 \
  --walks 200 \
  --seed 12 \
  --lengths 1 2 3 \
  --transition exp \
  --window 0 \
  --processes 1 \
  --entities_csv ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/entities.csv \
  --evidence_occurrences ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/evidence_occurrences.csv

What this script does for every target year Y:
  train = all temporal facts with year < Y
  valid = all temporal facts with year == Y
  test  = all temporal facts with year > Y

Then it runs the official:
  learn.py -> apply.py -> evaluate.py

and the OpenGap audit scripts:
  evaluate_strict_opengap.py
  evaluate_opengap_first_appearance.py
  inspect_opengap_first_appearance_queries.py
  audit_strict_validation_provenance.py  (if evidence file supplied)

Important:
- 2023+ is NOT touched if --years ends at 2022.
- Official TLogic source files are not modified.
- Each fold learns its own rules only from that fold's train.txt.
- window=0 application uses all facts strictly before the query timestamp.
- p=1 is recommended for the reference deterministic run.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
TLOGIC_ROOT = HERE.parent
DATA_ROOT = TLOGIC_ROOT / "data"
OUTPUT_ROOT = TLOGIC_ROOT / "output"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, cwd=HERE):
    print("\n$", " ".join(map(str, cmd)))
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=TLOGIC_ROOT, text=True
        ).strip()
    except Exception:
        return "UNKNOWN"


def read_quads(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 4:
                raise ValueError(f"{path}:{line_no}: expected 4 tab-separated fields")
            s, r, o, ts = parts
            try:
                year = int(ts)
            except ValueError:
                raise ValueError(
                    f"{path}:{line_no}: timestamp '{ts}' is not an integer year. "
                    "This rolling script is intentionally year-based."
                )
            rows.append((s, r, o, year))
    return rows


def write_quads(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for s, r, o, year in rows:
            f.write(f"{s}\t{r}\t{o}\t{year}\n")


def unique_sorted(rows):
    # temporal_facts should already be unique; this also fail-safely removes
    # accidental exact duplicates across base split files.
    return sorted(set(rows), key=lambda x: (x[3], x[1], x[0], x[2]))


def first_seen_maps(rows):
    triple_first, entity_first, relation_first = {}, {}, {}
    for s, r, o, y in rows:
        triple_first[(s, r, o)] = min(triple_first.get((s, r, o), y), y)
        entity_first[s] = min(entity_first.get(s, y), y)
        entity_first[o] = min(entity_first.get(o, y), y)
        relation_first[r] = min(relation_first.get(r, y), y)
    return triple_first, entity_first, relation_first


def fold_audit(all_rows, target_year, evidence_df=None):
    triple_first, entity_first, relation_first = first_seen_maps(all_rows)
    valid = [q for q in all_rows if q[3] == target_year]

    first_app = []
    strict = []
    for s, r, o, y in valid:
        if triple_first[(s, r, o)] == y:
            first_app.append((s, r, o, y))
            if (
                entity_first[s] < y
                and entity_first[o] < y
                and relation_first[r] < y
            ):
                strict.append((s, r, o, y))

    result = {
        "validation_facts": len(valid),
        "first_appearance_links": len(first_app),
        "strict_first_appearance_links": len(strict),
    }

    if evidence_df is not None and strict:
        keys = set(strict)
        mask = evidence_df.apply(
            lambda row: (
                str(row["head_key"]),
                str(row["relation"]),
                str(row["tail_key"]),
                int(row["year"]),
            ) in keys,
            axis=1,
        )
        e = evidence_df[mask]
        result["strict_source_pmids"] = int(e["pmid"].astype(str).nunique())
        result["strict_source_papers_with_provenance"] = int(
            e[["pmid"]].drop_duplicates().shape[0]
        )
    elif evidence_df is not None:
        result["strict_source_pmids"] = 0
        result["strict_source_papers_with_provenance"] = 0

    return result


def copy_mapping_files(base_dir: Path, fold_dir: Path):
    for name in ["entity2id.json", "relation2id.json", "ts2id.json"]:
        src = base_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Missing required mapping: {src}")
        shutil.copy2(src, fold_dir / name)


def build_fold(base_dataset, all_rows, year, evidence_df=None):
    base_dir = DATA_ROOT / base_dataset
    fold_name = f"{base_dataset}_roll{year}"
    fold_dir = DATA_ROOT / fold_name
    fold_dir.mkdir(parents=True, exist_ok=True)

    train = [q for q in all_rows if q[3] < year]
    valid = [q for q in all_rows if q[3] == year]
    test = [q for q in all_rows if q[3] > year]

    if not train:
        raise ValueError(f"Fold {year}: train is empty")
    if not valid:
        raise ValueError(f"Fold {year}: validation is empty")
    if not test:
        raise ValueError(
            f"Fold {year}: future/test is empty. Use a target year before the final year."
        )

    write_quads(fold_dir / "train.txt", train)
    write_quads(fold_dir / "valid.txt", valid)
    write_quads(fold_dir / "test.txt", test)
    copy_mapping_files(base_dir, fold_dir)

    audit = fold_audit(all_rows, year, evidence_df=evidence_df)

    manifest = {
        "fold_dataset": fold_name,
        "target_year": year,
        "policy": {
            "train": f"year < {year}",
            "validation": f"year == {year}",
            "future_test_storage": f"year > {year}",
        },
        "counts": {
            "train": len(train),
            "validation": len(valid),
            "future_test_storage": len(test),
            **audit,
        },
        "hashes": {
            "train.txt": sha256(fold_dir / "train.txt"),
            "valid.txt": sha256(fold_dir / "valid.txt"),
            "test.txt": sha256(fold_dir / "test.txt"),
        },
        "note": (
            "future_test_storage exists so Grapher can initialize the complete "
            "dataset. During validation application with window=0, official "
            "TLogic includes only facts with timestamp strictly less than the "
            "validation query timestamp."
        ),
    }
    (fold_dir / "rolling_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return fold_name, manifest


def newest_new_file(directory: Path, pattern: str, before):
    after = set(directory.glob(pattern))
    new = sorted(after - before, key=lambda p: p.stat().st_mtime)
    if len(new) != 1:
        raise RuntimeError(
            f"Expected exactly one new file for pattern '{pattern}' in {directory}; "
            f"found {len(new)}: {[p.name for p in new]}"
        )
    return new[0]


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metric_block(prefix, block):
    return {
        f"{prefix}_queries": block.get("queries"),
        f"{prefix}_candidate_coverage": block.get("candidate_coverage"),
        f"{prefix}_target_coverage": block.get("target_in_candidate_coverage"),
        f"{prefix}_hits1": block.get("hits@1"),
        f"{prefix}_hits3": block.get("hits@3"),
        f"{prefix}_hits5": block.get("hits@5"),
        f"{prefix}_hits10": block.get("hits@10"),
        f"{prefix}_mrr": block.get("mrr"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dataset", default="opengap_ad")
    ap.add_argument("--years", nargs="+", type=int, required=True)
    ap.add_argument("--walks", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--lengths", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--transition", default="exp")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--entities_csv", default=None)
    ap.add_argument("--evidence_occurrences", default=None)
    ap.add_argument(
        "--build_only",
        action="store_true",
        help="Build/audit folds but do not run TLogic.",
    )
    args = ap.parse_args()

    required_scripts = [
        HERE / "learn.py",
        HERE / "apply.py",
        HERE / "evaluate.py",
        HERE / "evaluate_strict_opengap.py",
        HERE / "evaluate_opengap_first_appearance.py",
        HERE / "inspect_opengap_first_appearance_queries.py",
    ]
    if args.evidence_occurrences:
        required_scripts.append(HERE / "audit_strict_validation_provenance.py")

    missing = [str(p) for p in required_scripts if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required scripts are missing:\n" + "\n".join(missing)
        )

    base_dir = DATA_ROOT / args.base_dataset
    if not base_dir.exists():
        raise FileNotFoundError(f"Base dataset not found: {base_dir}")

    base_parts = []
    for name in ["train.txt", "valid.txt", "test.txt"]:
        p = base_dir / name
        if not p.exists():
            raise FileNotFoundError(p)
        base_parts.extend(read_quads(p))
    all_rows = unique_sorted(base_parts)

    evidence_df = None
    if args.evidence_occurrences:
        import pandas as pd
        ep = Path(args.evidence_occurrences).expanduser()
        evidence_df = pd.read_csv(ep)
        required_cols = {"head_key", "relation", "tail_key", "year", "pmid"}
        miss = required_cols - set(evidence_df.columns)
        if miss:
            raise ValueError(
                f"Evidence file missing columns: {sorted(miss)}; "
                f"available={list(evidence_df.columns)}"
            )

    years_available = sorted({q[3] for q in all_rows})
    print("Base temporal facts:", len(all_rows))
    print("Year range:", min(years_available), "-", max(years_available))
    print("Requested rolling years:", args.years)
    print("Official TLogic git commit:", git_commit())

    # Do not allow accidental 2023+ use in this tuning helper without an
    # explicit code edit. This is a deliberate guardrail for the current PoC.
    if any(y >= 2023 for y in args.years):
        raise ValueError(
            "Guardrail: rolling tuning years must be <= 2022. "
            "Keep 2023+ untouched for the final test."
        )

    manifests = {}
    for year in args.years:
        fold_name, manifest = build_fold(
            args.base_dataset, all_rows, year, evidence_df=evidence_df
        )
        manifests[year] = manifest
        c = manifest["counts"]
        extra = (
            f", strict source PMIDs={c.get('strict_source_pmids')}"
            if "strict_source_pmids" in c else ""
        )
        print(
            f"{year}: train={c['train']}, valid={c['validation']}, "
            f"first_app={c['first_appearance_links']}, "
            f"strict_first_app={c['strict_first_appearance_links']}{extra}"
        )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    aggregate_dir = OUTPUT_ROOT / args.base_dataset / "rolling_backtests"
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    if args.build_only:
        build_manifest = {
            "run_id": run_id,
            "mode": "build_only",
            "tlogic_commit": git_commit(),
            "args": vars(args),
            "folds": manifests,
        }
        out = aggregate_dir / f"{run_id}_rolling_build_manifest.json"
        out.write_text(json.dumps(build_manifest, indent=2), encoding="utf-8")
        print("\nBuild-only complete.")
        print("Wrote:", out)
        return

    rows = []

    for year in args.years:
        fold_name = f"{args.base_dataset}_roll{year}"
        out_dir = OUTPUT_ROOT / fold_name
        out_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 90)
        print(f"ROLLING FOLD {year}: {fold_name}")
        print("=" * 90)

        before_rules = set(out_dir.glob("*_rules.json"))

        learn_cmd = [
            sys.executable, "learn.py",
            "-d", fold_name,
            "-l", *map(str, args.lengths),
            "-n", str(args.walks),
            "--transition_distr", args.transition,
            "-p", str(args.processes),
            "-s", str(args.seed),
        ]
        run(learn_cmd)
        rules_path = newest_new_file(out_dir, "*_rules.json", before_rules)

        before_cands = set(out_dir.glob("*_cands_*.json"))
        apply_cmd = [
            sys.executable, "apply.py",
            "-d", fold_name,
            "--test_data", "valid",
            "-r", rules_path.name,
            "-l", *map(str, args.lengths),
            "-w", str(args.window),
            "-p", str(args.processes),
        ]
        run(apply_cmd)
        cands_path = newest_new_file(out_dir, "*_cands_*.json", before_cands)

        # Repository-compatible metrics (includes official fallback).
        run([
            sys.executable, "evaluate.py",
            "-d", fold_name,
            "--test_data", "valid",
            "-c", cands_path.name,
        ])

        # Strict no-fallback metrics.
        run([
            sys.executable, "evaluate_strict_opengap.py",
            "-d", fold_name,
            "--test_data", "valid",
            "-c", cands_path.name,
        ])

        strict_json = out_dir / f"{cands_path.stem}_strict_valid.json"
        if not strict_json.exists():
            raise FileNotFoundError(strict_json)

        # First-appearance OpenGap metrics.
        run([
            sys.executable, "evaluate_opengap_first_appearance.py",
            "-d", fold_name,
            "--test_data", "valid",
            "-c", cands_path.name,
        ])
        first_json = out_dir / (
            f"{cands_path.stem}_opengap_first_appearance_valid.json"
        )
        if not first_json.exists():
            raise FileNotFoundError(first_json)

        inspect_cmd = [
            sys.executable, "inspect_opengap_first_appearance_queries.py",
            "-d", fold_name,
            "--test_data", "valid",
            "-c", cands_path.name,
        ]
        if args.entities_csv:
            inspect_cmd += ["--entities_csv", str(Path(args.entities_csv).expanduser())]
        run(inspect_cmd)

        query_table = out_dir / (
            f"{cands_path.stem}_first_appearance_query_table_valid.csv"
        )

        if args.evidence_occurrences:
            run([
                sys.executable, "audit_strict_validation_provenance.py",
                "--query_table", str(query_table),
                "--evidence", str(Path(args.evidence_occurrences).expanduser()),
            ])

        strict = load_json(strict_json)
        novel = load_json(first_json)

        original = strict["results"]["original_direction_only"]["strict_no_fallback"]
        first = novel["first_appearance_links"]
        strict_first = novel["strict_first_appearance_links"]

        row = {
            "target_year": year,
            "fold_dataset": fold_name,
            "rules_file": rules_path.name,
            "candidates_file": cands_path.name,
            "train_facts": manifests[year]["counts"]["train"],
            "validation_facts": manifests[year]["counts"]["validation"],
            "audit_first_appearance_links": manifests[year]["counts"]["first_appearance_links"],
            "audit_strict_first_appearance_links": manifests[year]["counts"]["strict_first_appearance_links"],
            "audit_strict_source_pmids": manifests[year]["counts"].get("strict_source_pmids"),
            **metric_block("standard_original", original),
            **metric_block("first_appearance", first),
            **metric_block("strict_first_appearance", strict_first),
        }
        rows.append(row)

    csv_path = aggregate_dir / f"{run_id}_rolling_reference_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Macro and query-weighted (micro-style) summaries for key OpenGap metrics.
    key_metrics = [
        "strict_first_appearance_candidate_coverage",
        "strict_first_appearance_target_coverage",
        "strict_first_appearance_hits1",
        "strict_first_appearance_hits5",
        "strict_first_appearance_hits10",
        "strict_first_appearance_mrr",
    ]

    summary = {
        "run_id": run_id,
        "tlogic_commit": git_commit(),
        "configuration": {
            "walks": args.walks,
            "seed": args.seed,
            "lengths": args.lengths,
            "transition": args.transition,
            "window": args.window,
            "processes": args.processes,
            "rolling_years": args.years,
        },
        "folds": rows,
        "macro_mean_across_years": {},
        "query_weighted_across_years": {},
    }

    for m in key_metrics:
        vals = [r[m] for r in rows if r[m] is not None]
        summary["macro_mean_across_years"][m] = mean(vals) if vals else None

        total_q = 0
        weighted = 0.0
        for r in rows:
            q = r["strict_first_appearance_queries"]
            v = r[m]
            if q is not None and q > 0 and v is not None:
                total_q += q
                weighted += q * v
        summary["query_weighted_across_years"][m] = (
            weighted / total_q if total_q else None
        )

    summary["total_strict_first_appearance_queries"] = sum(
        r["strict_first_appearance_queries"] or 0 for r in rows
    )
    if all(r["audit_strict_source_pmids"] is not None for r in rows):
        # Sum is not a guaranteed unique-across-years count; label it correctly.
        summary["sum_fold_distinct_strict_source_pmids"] = sum(
            r["audit_strict_source_pmids"] or 0 for r in rows
        )

    json_path = aggregate_dir / f"{run_id}_rolling_reference_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
    print("ROLLING BACKTEST COMPLETE")
    print("=" * 90)
    print("Results CSV:", csv_path)
    print("Summary JSON:", json_path)
    print(
        "Total strict first-appearance queries:",
        summary["total_strict_first_appearance_queries"],
    )
    print("\nMacro means across rolling years:")
    for k, v in summary["macro_mean_across_years"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
