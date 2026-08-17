#!/usr/bin/env python3
"""
Autonomous OpenGap gap generation from FROZEN TLogic rules.

This is the stricter FLHR evaluation.

Unlike standard TLogic benchmark evaluation, this script DOES NOT borrow
(head, relation) query contexts from future test facts.

At cutoff year 2023 it:
  1) uses only history with timestamp < 2023,
  2) enumerates historically known subjects and learned BASE head relations,
  3) applies the frozen TLogic rules with the official rule-application
     primitives,
  4) removes exact triples already known before 2023,
  5) ranks the remaining missing triples by TLogic noisy-OR score,
  6) checks whether each prediction first appears during 2023+.

Primary autonomous metric:
  Autonomous FLHR@N =
      # top-N predicted missing triples that first appear in 2023+
      ----------------------------------------------------------
                         # top-N predictions

This is a one-shot 2023 forecast. Rules are NOT relearned and no future test
query is supplied.

Run from TLogic_official/mycode:

PYTHONHASHSEED=0 poetry run python generate_autonomous_opengap_flhr.py \
  --dataset opengap_ad_final_frozen \
  --rules '170826090301_r[1,2,3]_n1000_exp_s12_rules.json' \
  --cutoff 2023 \
  --evidence_occurrences ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/evidence_occurrences.csv \
  --top_n 10 25 50 100
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import rule_application as ra
from grapher import Grapher
from temporal_walk import store_edges
from score_functions import score_12

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_ROOT = ROOT / "data"
OUTPUT_ROOT = ROOT / "output"


def original_half(arr):
    return arr[: len(arr) // 2]


def rel_name(data, rid):
    return str(data.id2relation[int(rid)])


def ent_key(data, eid):
    return str(data.id2entity[int(eid)])


def first_seen_original(data):
    train = original_half(data.train_idx)
    valid = original_half(data.valid_idx)
    test = original_half(data.test_idx)
    rows = list(train) + list(valid) + list(test)

    triple_first = {}
    for q in rows:
        s, r, o, t = map(int, q)
        triple_first[(s, r, o)] = min(
            triple_first.get((s, r, o), t), t
        )
    return rows, triple_first


def historical_entities(original_rows, cutoff):
    ents = set()
    for q in original_rows:
        s, _, o, t = map(int, q)
        if t < cutoff:
            ents.add(s)
            ents.add(o)
    return sorted(ents)


def known_triples_before(original_rows, cutoff):
    return {
        (int(s), int(r), int(o))
        for s, r, o, t in original_rows
        if int(t) < cutoff
    }


def evidence_index(path):
    """
    Build exact normalized triple -> chronological supporting source records.
    Expected canonical columns from the OpenGap extraction package:
      head_key, relation, tail_key, year, pmid
    title is optional.
    """
    if not path:
        return {}

    idx = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"head_key", "relation", "tail_key", "year", "pmid"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Evidence CSV missing required columns: {sorted(missing)}"
            )

        for row in reader:
            key = (
                str(row["head_key"]),
                str(row["relation"]),
                str(row["tail_key"]),
            )
            idx[key].append({
                "year": int(row["year"]),
                "pmid": str(row["pmid"]),
                "title": str(row.get("title", "")),
            })

    for key in idx:
        idx[key].sort(key=lambda x: (x["year"], x["pmid"]))

    return idx


def apply_one_query(rules_for_relation, edges, subject, query_ts):
    """
    Same core scoring machinery as official apply.py, but there is no future
    test query. We supply only a historical subject, a learned head relation,
    and the cutoff timestamp.
    """
    cands_dict = [dict()]
    args = [[0.1, 0.5]]
    dicts_idx = [0]

    for rule in rules_for_relation:
        walk_edges = ra.match_body_relations(rule, edges, subject)
        if 0 in [len(x) for x in walk_edges]:
            continue

        rule_walks = ra.get_walks(rule, walk_edges)
        if rule["var_constraints"]:
            rule_walks = ra.check_var_constraints(
                rule["var_constraints"], rule_walks
            )

        if rule_walks.empty:
            continue

        cands_dict = ra.get_candidates(
            rule,
            rule_walks,
            query_ts,
            cands_dict,
            score_12,
            args,
            dicts_idx,
        )

    if not cands_dict[0]:
        return {}

    # Official apply.py aggregates rule scores by noisy-OR.
    scores = {}
    for cand, vals in cands_dict[0].items():
        arr = np.asarray(vals, dtype=float)
        scores[int(cand)] = float(1.0 - np.prod(1.0 - arr))

    return dict(
        sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="opengap_ad_final_frozen")
    ap.add_argument("--rules", required=True)
    ap.add_argument("--cutoff", type=int, default=2023)
    ap.add_argument("--top_n", nargs="+", type=int, default=[10, 25, 50, 100])
    ap.add_argument("--evidence_occurrences", default=None)
    ap.add_argument("--min_conf", type=float, default=0.01)
    ap.add_argument("--min_body_supp", type=int, default=2)
    ap.add_argument("--lengths", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()

    data_dir = DATA_ROOT / args.dataset
    out_dir = OUTPUT_ROOT / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(data_dir)

    rules_path = Path(args.rules)
    if not rules_path.is_absolute():
        rules_path = out_dir / rules_path
    if not rules_path.exists():
        raise FileNotFoundError(rules_path)

    evidence_path = (
        Path(args.evidence_occurrences).expanduser()
        if args.evidence_occurrences else None
    )
    if evidence_path and not evidence_path.exists():
        raise FileNotFoundError(evidence_path)

    data = Grapher(str(data_dir) + "/")

    raw_rules = json.loads(rules_path.read_text(encoding="utf-8"))
    raw_rules = {int(k): v for k, v in raw_rules.items()}
    rules = ra.filter_rules(
        raw_rules,
        min_conf=args.min_conf,
        min_body_supp=args.min_body_supp,
        rule_lengths=args.lengths,
    )
    rules = {r: xs for r, xs in rules.items() if xs}

    original_rows, triple_first = first_seen_original(data)
    known_before = known_triples_before(original_rows, args.cutoff)
    subjects = historical_entities(original_rows, args.cutoff)

    # Only original/base head relations: inverse relations are useful inside
    # rule bodies but would duplicate storage-direction predictions.
    base_head_relations = sorted([
        rid for rid in rules
        if not rel_name(data, rid).startswith("_")
    ])

    # Official window=0 behavior: all graph events strictly before cutoff.
    learn_edges = store_edges(data.train_idx)
    edges = ra.get_window_edges(
        data.all_idx,
        args.cutoff,
        learn_edges,
        window=0,
    )

    print("Dataset:", args.dataset)
    print("Frozen rules:", rules_path.name)
    print("Cutoff:", args.cutoff)
    print("Historical subjects:", len(subjects))
    print("Base head relations with surviving rules:", len(base_head_relations))
    print("Enumerating autonomous subject-relation contexts...")

    predictions = {}

    total_contexts = 0
    contexts_with_candidates = 0

    for rid in base_head_relations:
        relation_rules = rules[rid]

        for s in subjects:
            total_contexts += 1
            cands = apply_one_query(
                relation_rules, edges, s, args.cutoff
            )
            if not cands:
                continue

            contexts_with_candidates += 1

            for o, score in cands.items():
                triple = (s, rid, o)

                # OpenGap gap = missing at cutoff.
                if triple in known_before:
                    continue

                # There is exactly one score per (subject, head relation,
                # candidate tail) after noisy-OR.
                if triple not in predictions or score > predictions[triple]:
                    predictions[triple] = score

    ranked = sorted(
        predictions.items(),
        key=lambda kv: (-kv[1], kv[0][1], kv[0][0], kv[0][2])
    )

    evidence = evidence_index(evidence_path) if evidence_path else {}

    rows = []
    for global_rank, ((s, r, o), score) in enumerate(ranked, 1):
        first = triple_first.get((s, r, o))
        future_hit = first is not None and first >= args.cutoff
        future_hit_complete_years = (
            first is not None
            and args.cutoff <= first <= 2025
        )

        h_key = ent_key(data, s)
        r_name = rel_name(data, r)
        t_key = ent_key(data, o)

        support = evidence.get((h_key, r_name, t_key), [])
        future_support = [
            x for x in support if x["year"] >= args.cutoff
        ]

        earliest_source = future_support[0] if future_support else None

        rows.append({
            "global_rank": global_rank,
            "head_id": s,
            "head_key": h_key,
            "relation_id": r,
            "relation": r_name,
            "tail_id": o,
            "tail_key": t_key,
            "tlogic_score": score,
            "known_before_cutoff": False,
            "first_observed_year": first,
            "future_hit_2023plus": future_hit,
            "future_hit_2023_2025": future_hit_complete_years,
            "earliest_future_pmid": (
                earliest_source["pmid"] if earliest_source else ""
            ),
            "earliest_future_title": (
                earliest_source["title"] if earliest_source else ""
            ),
        })

    topn_results = []
    for n in args.top_n:
        subset = rows[:n]
        denom = len(subset)
        hits = sum(bool(x["future_hit_2023plus"]) for x in subset)
        hits_complete = sum(
            bool(x["future_hit_2023_2025"]) for x in subset
        )

        topn_results.append({
            "N": n,
            "actual_predictions_available": denom,
            "future_hits_2023plus": hits,
            "autonomous_flhr_2023plus": hits / denom if denom else None,
            "future_hits_2023_2025": hits_complete,
            "autonomous_flhr_2023_2025": (
                hits_complete / denom if denom else None
            ),
            "distinct_head_entities": len({
                x["head_id"] for x in subset
            }),
            "distinct_relations": len({
                x["relation_id"] for x in subset
            }),
        })

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pred_csv = out_dir / f"{run_id}_AUTONOMOUS_GAP_PREDICTIONS.csv"
    report_json = out_dir / f"{run_id}_AUTONOMOUS_FLHR_REPORT.json"

    if rows:
        with pred_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    report = {
        "evaluation": "autonomous one-shot OpenGap gap generation",
        "dataset": args.dataset,
        "rules_file": rules_path.name,
        "cutoff": args.cutoff,
        "history_policy": f"timestamp < {args.cutoff}",
        "future_evaluation_period": f"{args.cutoff}+",
        "important_note": (
            "No future test (head, relation) queries are supplied. "
            "Subjects and base head relations are enumerated from historical "
            "graph/rule state. Predictions already known before cutoff are "
            "removed."
        ),
        "rule_filter": {
            "min_conf": args.min_conf,
            "min_body_supp": args.min_body_supp,
            "lengths": args.lengths,
        },
        "enumeration": {
            "historical_subjects": len(subjects),
            "base_head_relations_with_rules": len(base_head_relations),
            "subject_relation_contexts_attempted": total_contexts,
            "contexts_with_any_rule_candidate": contexts_with_candidates,
            "unique_missing_triples_generated": len(rows),
        },
        "topn_flhr": topn_results,
    }

    report_json.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 120)
    print("AUTONOMOUS OPENGAP FLHR COMPLETE")
    print("=" * 120)
    print(
        f"contexts attempted={total_contexts} | "
        f"contexts with candidates={contexts_with_candidates} | "
        f"unique missing triples={len(rows)}"
    )

    for x in topn_results:
        print(
            f"TOP {x['N']:<3} | "
            f"hits(2023+)={x['future_hits_2023plus']:<3} | "
            f"FLHR={x['autonomous_flhr_2023plus']:.4f} | "
            f"hits(2023-25)={x['future_hits_2023_2025']:<3} | "
            f"FLHR_complete_years={x['autonomous_flhr_2023_2025']:.4f} | "
            f"heads={x['distinct_head_entities']:<3} | "
            f"relations={x['distinct_relations']}"
        )

    print("\nTOP 10 AUTONOMOUS MISSING-LINK PREDICTIONS")
    print("-" * 120)
    for x in rows[:10]:
        hit = "HIT" if x["future_hit_2023plus"] else "MISS"
        print(
            f"#{x['global_rank']:02d} | "
            f"{x['head_key']} --{x['relation']}--> {x['tail_key']} | "
            f"score={x['tlogic_score']:.6f} | "
            f"{hit} | first={x['first_observed_year']} | "
            f"PMID={x['earliest_future_pmid']}"
        )

    print("\nWrote:", pred_csv if rows else "(no predictions)")
    print("Wrote:", report_json)


if __name__ == "__main__":
    main()
