#!/usr/bin/env python3
"""
Final OpenGap reporting diagnostics for the frozen 2023+ TLogic test.

This script DOES NOT retrain or retune the model.

It computes two post-hoc reporting diagnostics from the already-frozen
candidate file:

1) Query-conditioned Future Link Hit Rate (FLHR@K)
   ------------------------------------------------
   For each UNIQUE strict-novel query context (head, relation, query_year):
     - take TLogic candidates generated using only history before query_year
     - remove links already known before query_year
     - take top K remaining predicted missing links
     - count how many of those predicted missing triples first appear in the
       held-out future corpus at query_year or later

   FLHR@K =
       future-appearing predicted missing links
       -----------------------------------------
       predicted missing links

   The script reports both:
     a) prediction-context FLHR: each prediction at each query context counts
     b) unique-triple FLHR: exact predicted triples deduplicated globally

   It also reports context_hit_rate@K:
     fraction of query contexts for which at least one top-K prediction
     later appears.

2) Incomplete-2026 sensitivity
   ---------------------------
   Re-evaluate the SAME frozen candidate file on test queries from 2023-2025,
   excluding 2026. No retraining, no parameter changes.

Run from TLogic_official/mycode:

PYTHONHASHSEED=0 poetry run python compute_final_flhr_and_2026_sensitivity.py \
  --dataset opengap_ad_final_frozen \
  --candidates '170826090301_r[1,2,3]_n1000_exp_s12_cands_r[1,2,3]_w0_score_12[0.1,0.5].json'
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


def load_candidates(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        int(qidx): {int(ent): float(score) for ent, score in cand.items()}
        for qidx, cand in raw.items()
    }


def first_seen_maps(all_original):
    triple_first = {}
    entity_first = {}
    relation_first = {}

    for s, r, o, t in map(tuple, all_original):
        s, r, o, t = map(int, (s, r, o, t))
        triple_first[(s, r, o)] = min(
            triple_first.get((s, r, o), t), t
        )
        entity_first[s] = min(entity_first.get(s, t), t)
        entity_first[o] = min(entity_first.get(o, t), t)
        relation_first[r] = min(relation_first.get(r, t), t)

    return triple_first, entity_first, relation_first


def classify_queries(train, valid, test):
    all_original = list(train) + list(valid) + list(test)
    triple_first, entity_first, relation_first = first_seen_maps(all_original)

    out = []
    for i, q in enumerate(test):
        s, r, o, t = map(int, q)

        first_app = triple_first[(s, r, o)] == t
        strict = (
            first_app
            and entity_first[s] < t
            and entity_first[o] < t
            and relation_first[r] < t
        )

        out.append({
            "query_index": i,
            "s": s,
            "r": r,
            "o": o,
            "t": t,
            "first_appearance": first_app,
            "strict_first_appearance": strict,
        })

    return out, triple_first


def time_aware_filter_target_eval(query, candidates, original_test):
    """Match the strict evaluator's same-timestamp filtered setting."""
    s, r, o, t = query
    out = dict(candidates)

    for q2 in original_test:
        s2, r2, o2, t2 = map(int, q2)
        if s2 == s and r2 == r and t2 == t and o2 != o:
            out.pop(o2, None)

    return out


def rank_target(target, candidates, num_entities):
    """
    Keep consistency with the earlier strict evaluator:
    if the target is absent, assign worst rank = num_entities.
    """
    if target not in candidates:
        return num_entities

    ordered = sorted(
        candidates.items(),
        key=lambda kv: (-kv[1], kv[0])
    )
    target_score = candidates[target]

    # optimistic tie rank, matching the previous evaluator behavior
    for idx, (_, score) in enumerate(ordered, 1):
        if score == target_score:
            return idx

    raise RuntimeError("Target score unexpectedly missing.")


def summarize_eval(records):
    n = len(records)
    if n == 0:
        return {
            "queries": 0,
            "no_candidate_queries": 0,
            "candidate_coverage": None,
            "target_in_candidate_queries": 0,
            "target_in_candidate_coverage": None,
            "hits@1": None,
            "hits@5": None,
            "hits@10": None,
            "mrr": None,
        }

    no_cand = sum(r["candidate_count"] == 0 for r in records)
    target_present = sum(r["target_present"] for r in records)
    ranks = [r["rank"] for r in records]

    return {
        "queries": n,
        "no_candidate_queries": no_cand,
        "candidate_coverage": (n - no_cand) / n,
        "target_in_candidate_queries": target_present,
        "target_in_candidate_coverage": target_present / n,
        "hits@1": sum(x <= 1 for x in ranks) / n,
        "hits@5": sum(x <= 5 for x in ranks) / n,
        "hits@10": sum(x <= 10 for x in ranks) / n,
        "mrr": sum(1.0 / x for x in ranks) / n,
    }


def evaluate_subset(query_meta, candidates, original_test, num_entities, predicate):
    rows = []
    for q in query_meta:
        if not predicate(q):
            continue

        idx = q["query_index"]
        raw = candidates.get(idx, {})
        filtered = time_aware_filter_target_eval(
            (q["s"], q["r"], q["o"], q["t"]),
            raw,
            original_test,
        )
        rank = rank_target(q["o"], filtered, num_entities)

        rows.append({
            **q,
            "candidate_count": len(filtered),
            "target_present": q["o"] in filtered,
            "rank": rank,
        })

    return summarize_eval(rows), rows


def future_truth_map(all_original):
    """
    Exact triple -> first observed timestamp.
    """
    triple_first, _, _ = first_seen_maps(all_original)
    return triple_first


def known_before(triple_first, s, r, o, t):
    first = triple_first.get((s, r, o))
    return first is not None and first < t


def flhr_for_k(contexts, candidate_lists, triple_first, k):
    prediction_rows = []

    for context in contexts:
        s, r, t = context

        ranked = candidate_lists.get(context, [])
        topk = ranked[:k]

        for rank, (cand_o, score) in enumerate(topk, 1):
            first = triple_first.get((s, r, cand_o))

            future_hit = (
                first is not None
                and first >= t
            )

            prediction_rows.append({
                "query_head": s,
                "query_relation": r,
                "query_year": t,
                "candidate_tail": cand_o,
                "rank": rank,
                "score": score,
                "candidate_first_seen": first,
                "future_hit": future_hit,
            })

    denom = len(prediction_rows)
    hits = sum(x["future_hit"] for x in prediction_rows)

    contexts_with_prediction = len({
        (x["query_head"], x["query_relation"], x["query_year"])
        for x in prediction_rows
    })
    hit_contexts = len({
        (x["query_head"], x["query_relation"], x["query_year"])
        for x in prediction_rows
        if x["future_hit"]
    })

    # Deduplicate exact predicted triples globally.
    unique = {}
    for x in prediction_rows:
        key = (x["query_head"], x["query_relation"], x["candidate_tail"])
        # If predicted in several years, keep earliest prediction context.
        if key not in unique or x["query_year"] < unique[key]["query_year"]:
            unique[key] = x

    unique_rows = list(unique.values())
    unique_hits = sum(x["future_hit"] for x in unique_rows)

    return {
        "k": k,
        "prediction_context_predictions": denom,
        "prediction_context_future_hits": hits,
        "prediction_context_flhr": hits / denom if denom else None,

        "contexts_with_predictions": contexts_with_prediction,
        "contexts_with_at_least_one_future_hit": hit_contexts,
        "context_hit_rate": (
            hit_contexts / contexts_with_prediction
            if contexts_with_prediction else None
        ),

        "unique_predicted_triples": len(unique_rows),
        "unique_future_hit_triples": unique_hits,
        "unique_triple_flhr": (
            unique_hits / len(unique_rows)
            if unique_rows else None
        ),
        "prediction_rows": prediction_rows,
    }


def build_strict_context_candidates(
    query_meta,
    candidates,
    triple_first,
):
    """
    Group strict novel test facts by unique (head, relation, year).

    Candidate ranking is identical for duplicate contexts, so we evaluate
    the prediction list once per unique context.

    For FLHR, remove triples already observed before the prediction year.
    Keep candidates that first appear in the query year or later.
    """
    strict = [q for q in query_meta if q["strict_first_appearance"]]

    contexts = sorted({
        (q["s"], q["r"], q["t"])
        for q in strict
    })

    representative_idx = {}
    for q in strict:
        representative_idx.setdefault(
            (q["s"], q["r"], q["t"]),
            q["query_index"]
        )

    candidate_lists = {}
    for context in contexts:
        s, r, t = context
        idx = representative_idx[context]
        raw = candidates.get(idx, {})

        missing_only = [
            (cand_o, score)
            for cand_o, score in raw.items()
            if not known_before(triple_first, s, r, cand_o, t)
        ]

        missing_only.sort(key=lambda kv: (-kv[1], kv[0]))
        candidate_lists[context] = missing_only

    return contexts, candidate_lists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="opengap_ad_final_frozen")
    ap.add_argument(
        "--candidates",
        default=None,
        help=(
            "Candidate JSON basename or full path. If omitted, the newest "
            "*_cands_*.json in output/<dataset>/ is used."
        ),
    )
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10])
    ap.add_argument(
        "--exclude_year",
        type=int,
        default=2026,
        help="Year to exclude for incomplete-year sensitivity.",
    )
    args = ap.parse_args()

    data_dir = DATA_ROOT / args.dataset
    out_dir = OUTPUT_ROOT / args.dataset

    if not data_dir.exists():
        raise FileNotFoundError(data_dir)
    if not out_dir.exists():
        raise FileNotFoundError(out_dir)

    if args.candidates:
        p = Path(args.candidates)
        cands_path = p if p.is_absolute() else out_dir / p
    else:
        matches = sorted(
            out_dir.glob("*_cands_*.json"),
            key=lambda p: p.stat().st_mtime
        )
        if not matches:
            raise FileNotFoundError(
                f"No candidate JSON found under {out_dir}"
            )
        cands_path = matches[-1]

    if not cands_path.exists():
        raise FileNotFoundError(cands_path)

    print("Dataset:", args.dataset)
    print("Candidates:", cands_path)

    data = Grapher(str(data_dir) + "/")

    train = original_half(data.train_idx)
    valid = original_half(data.valid_idx)
    test = original_half(data.test_idx)
    all_original = list(train) + list(valid) + list(test)

    candidates = load_candidates(cands_path)
    query_meta, triple_first = classify_queries(train, valid, test)
    num_entities = len(data.id2entity)

    # --- 2026 incomplete-year sensitivity ---
    full_standard, _ = evaluate_subset(
        query_meta, candidates, test, num_entities,
        lambda q: True
    )
    full_first, _ = evaluate_subset(
        query_meta, candidates, test, num_entities,
        lambda q: q["first_appearance"]
    )
    full_strict, full_strict_rows = evaluate_subset(
        query_meta, candidates, test, num_entities,
        lambda q: q["strict_first_appearance"]
    )

    excl_standard, _ = evaluate_subset(
        query_meta, candidates, test, num_entities,
        lambda q: q["t"] != args.exclude_year
    )
    excl_first, _ = evaluate_subset(
        query_meta, candidates, test, num_entities,
        lambda q: (
            q["first_appearance"]
            and q["t"] != args.exclude_year
        )
    )
    excl_strict, excl_strict_rows = evaluate_subset(
        query_meta, candidates, test, num_entities,
        lambda q: (
            q["strict_first_appearance"]
            and q["t"] != args.exclude_year
        )
    )

    # --- FLHR ---
    contexts, context_candidates = build_strict_context_candidates(
        query_meta, candidates, triple_first
    )

    flhr_results = []
    all_prediction_rows = []
    for k in args.ks:
        result = flhr_for_k(
            contexts,
            context_candidates,
            triple_first,
            k
        )
        all_prediction_rows.extend(
            [{"k": k, **row} for row in result.pop("prediction_rows")]
        )
        flhr_results.append(result)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    pred_csv = out_dir / f"{run_id}_FINAL_FLHR_predictions.csv"
    report_json = out_dir / f"{run_id}_FINAL_FLHR_and_2026_sensitivity.json"

    if all_prediction_rows:
        with pred_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=list(all_prediction_rows[0].keys())
            )
            w.writeheader()
            w.writerows(all_prediction_rows)

    report = {
        "dataset": args.dataset,
        "candidate_file": cands_path.name,
        "note": (
            "Post-hoc reporting diagnostics only. No model retraining or "
            "hyperparameter selection is performed."
        ),
        "flhr_definition": (
            "Among top-K candidate triples that were missing before each "
            "strict-novel query year, the fraction whose first occurrence "
            "is in that query year or later in the held-out corpus."
        ),
        "strict_query_contexts": len(contexts),
        "strict_queries": len(full_strict_rows),
        "flhr": flhr_results,
        "full_test": {
            "standard_original": full_standard,
            "first_appearance": full_first,
            "strict_novel": full_strict,
        },
        f"excluding_{args.exclude_year}": {
            "standard_original": excl_standard,
            "first_appearance": excl_first,
            "strict_novel": excl_strict,
        },
        "excluded_strict_query_count": (
            len(full_strict_rows) - len(excl_strict_rows)
        ),
    }

    report_json.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 118)
    print("FINAL FLHR + INCOMPLETE-YEAR SENSITIVITY COMPLETE")
    print("=" * 118)

    print(
        f"Strict novel facts={len(full_strict_rows)} | "
        f"unique query contexts={len(contexts)}"
    )

    print("\nFLHR (predicted missing links -> later observed links):")
    for x in flhr_results:
        print(
            f"FLHR@{x['k']:<2} | "
            f"context-predictions={x['prediction_context_predictions']:<3} | "
            f"future-hits={x['prediction_context_future_hits']:<3} | "
            f"FLHR={x['prediction_context_flhr']:.4f} | "
            f"context-hit-rate={x['context_hit_rate']:.4f} | "
            f"unique-triple-FLHR={x['unique_triple_flhr']:.4f}"
        )

    def show(label, x):
        print(
            f"{label:<18} | N={x['queries']:<3} | "
            f"coverage={x['candidate_coverage']:.4f} | "
            f"target={x['target_in_candidate_coverage']:.4f} | "
            f"H@1={x['hits@1']:.4f} | "
            f"H@5={x['hits@5']:.4f} | "
            f"H@10={x['hits@10']:.4f} | "
            f"MRR={x['mrr']:.4f}"
        )

    print(f"\nIncomplete-{args.exclude_year} sensitivity (same frozen candidates):")
    show("FULL STRICT", full_strict)
    show(f"EXCL {args.exclude_year}", excl_strict)

    print("\nWrote:", pred_csv if all_prediction_rows else "(no prediction CSV)")
    print("Wrote:", report_json)


if __name__ == "__main__":
    main()
