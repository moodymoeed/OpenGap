#!/usr/bin/env python3
"""
Run the FROZEN OpenGap / TLogic FINAL TEST on 2023+.

This version deliberately rebuilds a canonical final dataset so that edge
ordering matches the rolling-backtest methodology rather than depending on
the original file order.

Frozen configuration
--------------------
  source dataset = opengap_ad
  final dataset  = opengap_ad_final_frozen
  train          = year <= 2021
  validation     = year == 2022
  final test     = year >= 2023
  rule lengths   = 1,2,3
  walks          = 1000
  transition     = exp
  window         = 0
  processes      = 1
  seed           = 12
  PYTHONHASHSEED = 0

Canonical row ordering:
  (timestamp, relation, subject, object)

The final test remains unopened until apply.py is executed. A PRETEST freeze
manifest is written first.

Run from TLogic_official/mycode:

PYTHONHASHSEED=0 poetry run python run_opengap_final_test.py \
  --source_dataset opengap_ad \
  --entities_csv ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/entities.csv \
  --evidence_occurrences ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/evidence_occurrences.csv \
  --confirm_final_test
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_ROOT = ROOT / "data"
OUTPUT_ROOT = ROOT / "output"

FROZEN = {
    "lengths": [1, 2, 3],
    "walks": 1000,
    "transition": "exp",
    "window": 0,
    "processes": 1,
    "seed": 12,
    "pythonhashseed": 0,
}

FINAL_DATASET = "opengap_ad_final_frozen"


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def read_quads(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.rstrip("\n")
            if not line:
                continue
            p = line.split("\t")
            if len(p) != 4:
                raise ValueError(
                    f"{path}:{line_no}: expected 4 tab-separated fields"
                )
            s, r, o, t = p
            rows.append((s, r, o, int(t)))
    return rows


def write_quads(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for s, r, o, t in rows:
            f.write(f"{s}\t{r}\t{o}\t{t}\n")


def count_lines(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for x in f if x.strip())


def year_range(path: Path):
    rows = read_quads(path)
    ys = [x[3] for x in rows]
    return [min(ys), max(ys)] if ys else [None, None]


def run(cmd, env):
    print("\n$", " ".join(map(str, cmd)))
    subprocess.run([str(x) for x in cmd], cwd=HERE, check=True, env=env)


def newest_new_file(directory: Path, pattern: str, before):
    after = set(directory.glob(pattern))
    new = sorted(after - before, key=lambda p: p.stat().st_mtime)
    if len(new) != 1:
        raise RuntimeError(
            f"Expected exactly one new {pattern}; found {[x.name for x in new]}"
        )
    return new[0]


def build_canonical_final_dataset(source_dataset: str):
    source_dir = DATA_ROOT / source_dataset
    if not source_dir.exists():
        raise FileNotFoundError(source_dir)

    rows = []
    for name in ["train.txt", "valid.txt", "test.txt"]:
        p = source_dir / name
        if not p.exists():
            raise FileNotFoundError(p)
        rows.extend(read_quads(p))

    # Same canonicalization policy used by rolling backtests.
    rows = sorted(set(rows), key=lambda x: (x[3], x[1], x[0], x[2]))

    train = [x for x in rows if x[3] <= 2021]
    valid = [x for x in rows if x[3] == 2022]
    test = [x for x in rows if x[3] >= 2023]

    final_dir = DATA_ROOT / FINAL_DATASET
    final_dir.mkdir(parents=True, exist_ok=True)

    write_quads(final_dir / "train.txt", train)
    write_quads(final_dir / "valid.txt", valid)
    write_quads(final_dir / "test.txt", test)

    for name in ["entity2id.json", "relation2id.json", "ts2id.json"]:
        src = source_dir / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, final_dir / name)

    if (len(train), len(valid), len(test)) != (573, 32, 93):
        raise RuntimeError(
            "Unexpected canonical split counts. Expected 573/32/93, got "
            f"{len(train)}/{len(valid)}/{len(test)}"
        )

    return final_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_dataset", default="opengap_ad")
    ap.add_argument("--entities_csv", required=True)
    ap.add_argument("--evidence_occurrences", required=True)
    ap.add_argument("--confirm_final_test", action="store_true")
    args = ap.parse_args()

    if not args.confirm_final_test:
        raise SystemExit(
            "\nFINAL TEST GUARDRAIL\n"
            "Hyperparameters must be frozen before opening 2023+.\n"
            "If ready, rerun with --confirm_final_test\n"
        )

    entities_csv = Path(args.entities_csv).expanduser()
    evidence_csv = Path(args.evidence_occurrences).expanduser()

    for p in [
        entities_csv,
        evidence_csv,
        HERE / "learn.py",
        HERE / "apply.py",
        HERE / "evaluate.py",
        HERE / "evaluate_strict_opengap.py",
        HERE / "evaluate_opengap_first_appearance.py",
        HERE / "inspect_opengap_first_appearance_queries.py",
        HERE / "audit_strict_validation_provenance.py",
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    final_dir = build_canonical_final_dataset(args.source_dataset)
    output_dir = OUTPUT_ROOT / FINAL_DATASET
    output_dir.mkdir(parents=True, exist_ok=True)

    split_info = {}
    for name in ["train.txt", "valid.txt", "test.txt"]:
        p = final_dir / name
        split_info[name] = {
            "facts": count_lines(p),
            "year_range": year_range(p),
            "sha256": sha256(p),
        }

    if split_info["train.txt"]["year_range"][1] > 2021:
        raise RuntimeError("train leakage: year > 2021")
    if split_info["valid.txt"]["year_range"] != [2022, 2022]:
        raise RuntimeError("validation is not exactly 2022")
    if split_info["test.txt"]["year_range"][0] < 2023:
        raise RuntimeError("test leakage: year < 2023")

    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(FROZEN["pythonhashseed"])

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    pre_manifest = {
        "status": "FROZEN_BEFORE_FINAL_TEST",
        "created_utc": run_id,
        "source_dataset": args.source_dataset,
        "canonical_final_dataset": FINAL_DATASET,
        "canonical_sort": ["timestamp", "relation", "subject", "object"],
        "tlogic_git_commit": git_commit(),
        "frozen_configuration": FROZEN,
        "selection_basis": (
            "2018-2022 rolling historical backtests, length ablation, "
            "walk convergence, multi-seed stability, and robustness diagnostics; "
            "no 2023+ test metrics used for selection"
        ),
        "split_policy": {
            "train": "<=2021",
            "validation": "2022",
            "final_test": ">=2023",
            "rule_learning": "train.txt only",
            "application_history": (
                "official chronological query-time history; only facts with "
                "timestamp strictly earlier than each query"
            ),
        },
        "splits": split_info,
        "input_hashes": {
            "entities_csv": sha256(entities_csv),
            "evidence_occurrences_csv": sha256(evidence_csv),
        },
    }

    pre_path = output_dir / f"{run_id}_FINAL_EXPERIMENT_FREEZE_PRETEST.json"
    pre_path.write_text(json.dumps(pre_manifest, indent=2), encoding="utf-8")
    print("PRETEST freeze manifest:", pre_path)
    print("Canonical split counts: 573 / 32 / 93")
    print("Canonical test hash:", split_info["test.txt"]["sha256"])

    # Learn from <=2021 only.
    before_rules = set(output_dir.glob("*_rules.json"))
    run([
        sys.executable, "learn.py",
        "-d", FINAL_DATASET,
        "-l", *map(str, FROZEN["lengths"]),
        "-n", str(FROZEN["walks"]),
        "--transition_distr", FROZEN["transition"],
        "-p", str(FROZEN["processes"]),
        "-s", str(FROZEN["seed"]),
    ], env)
    rules = newest_new_file(output_dir, "*_rules.json", before_rules)

    # This is the point where the final test is actually opened.
    before_cands = set(output_dir.glob("*_cands_*.json"))
    run([
        sys.executable, "apply.py",
        "-d", FINAL_DATASET,
        "--test_data", "test",
        "-r", rules.name,
        "-l", *map(str, FROZEN["lengths"]),
        "-w", str(FROZEN["window"]),
        "-p", str(FROZEN["processes"]),
    ], env)
    cands = newest_new_file(output_dir, "*_cands_*.json", before_cands)

    run([
        sys.executable, "evaluate.py",
        "-d", FINAL_DATASET,
        "--test_data", "test",
        "-c", cands.name,
    ], env)

    run([
        sys.executable, "evaluate_strict_opengap.py",
        "-d", FINAL_DATASET,
        "--test_data", "test",
        "-c", cands.name,
    ], env)
    strict_json = output_dir / f"{cands.stem}_strict_test.json"

    run([
        sys.executable, "evaluate_opengap_first_appearance.py",
        "-d", FINAL_DATASET,
        "--test_data", "test",
        "-c", cands.name,
    ], env)
    novel_json = output_dir / (
        f"{cands.stem}_opengap_first_appearance_test.json"
    )

    run([
        sys.executable, "inspect_opengap_first_appearance_queries.py",
        "-d", FINAL_DATASET,
        "--test_data", "test",
        "-c", cands.name,
        "--entities_csv", str(entities_csv),
    ], env)
    query_table = output_dir / (
        f"{cands.stem}_first_appearance_query_table_test.csv"
    )

    run([
        sys.executable, "audit_strict_validation_provenance.py",
        "--query_table", str(query_table),
        "--evidence", str(evidence_csv),
    ], env)

    for p in [strict_json, novel_json, query_table]:
        if not p.exists():
            raise FileNotFoundError(p)

    strict = json.loads(strict_json.read_text(encoding="utf-8"))
    novel = json.loads(novel_json.read_text(encoding="utf-8"))

    original = strict["results"]["original_direction_only"]["strict_no_fallback"]
    first = novel["first_appearance_links"]
    strict_first = novel["strict_first_appearance_links"]

    summary = {
        **pre_manifest,
        "status": "FINAL_TEST_COMPLETED",
        "rules": {"file": rules.name, "sha256": sha256(rules)},
        "candidates": {"file": cands.name, "sha256": sha256(cands)},
        "strict_results": {
            "file": strict_json.name,
            "sha256": sha256(strict_json),
        },
        "novel_results": {
            "file": novel_json.name,
            "sha256": sha256(novel_json),
        },
        "query_table": {
            "file": query_table.name,
            "sha256": sha256(query_table),
        },
        "metrics": {
            "standard_original_no_fallback": original,
            "first_appearance": first,
            "strict_first_appearance": strict_first,
        },
    }

    final_path = output_dir / f"{run_id}_FINAL_TEST_SUMMARY.json"
    final_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 112)
    print("FINAL TEST COMPLETE")
    print("=" * 112)

    def show(label, x):
        print(
            f"{label:<20} | N={x['queries']:<3} | "
            f"coverage={x['candidate_coverage']:.4f} | "
            f"target={x['target_in_candidate_coverage']:.4f} | "
            f"H@1={x['hits@1']:.4f} | "
            f"H@5={x['hits@5']:.4f} | "
            f"H@10={x['hits@10']:.4f} | "
            f"MRR={x['mrr']:.4f}"
        )

    show("STANDARD ORIGINAL", original)
    show("FIRST APPEARANCE", first)
    show("STRICT NOVEL", strict_first)

    print("\nPRETEST manifest:", pre_path)
    print("FINAL summary:", final_path)
    print("Rules:", rules)
    print("Candidates:", cands)


if __name__ == "__main__":
    main()
