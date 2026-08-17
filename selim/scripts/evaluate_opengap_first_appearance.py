#!/usr/bin/env python3
"""
OpenGap-specific FIRST-APPEARANCE validation for official TLogic candidates.

Goal
----
Separate standard temporal-KG forecasting from OpenGap-style forecasting.

We evaluate original-direction validation/test facts in two groups:
1) ALL first-appearance links:
   (h,r,t) was never observed before the query timestamp.
2) STRICT first-appearance links:
   the link is new, but h, t, and r were all already known before the query
   timestamp, so classic transductive TLogic could in principle forecast it.

This script uses the official TLogic candidate JSON and does NOT add a
frequency-baseline fallback.

Run from TLogic_official/mycode, for example:
  poetry run python evaluate_opengap_first_appearance.py \
      -d opengap_ad \
      --test_data valid \
      -c <candidate_file.json>
"""

import argparse
import json
from pathlib import Path

from grapher import Grapher


def first_seen_maps(all_original):
    triple_first = {}
    entity_first = {}
    relation_first = {}
    for s, r, o, t in all_original:
        s, r, o, t = int(s), int(r), int(o), int(t)
        triple_first[(s, r, o)] = min(triple_first.get((s, r, o), t), t)
        entity_first[s] = min(entity_first.get(s, t), t)
        entity_first[o] = min(entity_first.get(o, t), t)
        relation_first[r] = min(relation_first.get(r, t), t)
    return triple_first, entity_first, relation_first


def filter_other_true_answers(query, candidates, original_eval):
    s, r, o, t = map(int, query)
    out = dict(candidates)
    for q in original_eval:
        qs, qr, qo, qt = map(int, q)
        if qs == s and qr == r and qt == t and qo != o:
            out.pop(qo, None)
    return out


def best_rank(target, candidates, num_entities):
    if target not in candidates:
        return num_entities
    target_score = candidates[target]
    ordered = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)
    for idx, (_, score) in enumerate(ordered, start=1):
        if score == target_score:
            return idx
    raise RuntimeError("Target score not found.")


def summarize(name, records, num_entities):
    n = len(records)
    if n == 0:
        return {"group": name, "queries": 0}

    no_cands = sum(not r["candidates"] for r in records)
    target_present = sum(r["target"] in r["filtered_candidates"] for r in records)

    ranks = [
        best_rank(r["target"], r["filtered_candidates"], num_entities)
        for r in records
    ]

    def frac(x):
        return x / n

    return {
        "group": name,
        "queries": n,
        "no_candidate_queries": no_cands,
        "candidate_coverage": frac(n - no_cands),
        "target_in_candidate_queries": target_present,
        "target_in_candidate_coverage": frac(target_present),
        "hits@1": frac(sum(rank <= 1 for rank in ranks)),
        "hits@3": frac(sum(rank <= 3 for rank in ranks)),
        "hits@5": frac(sum(rank <= 5 for rank in ranks)),
        "hits@10": frac(sum(rank <= 10 for rank in ranks)),
        "mrr": sum(1.0 / rank for rank in ranks) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", required=True)
    ap.add_argument("--test_data", choices=["valid", "test"], default="valid")
    ap.add_argument("-c", "--candidates", required=True)
    args = ap.parse_args()

    dataset_dir = Path("../data") / args.dataset
    output_dir = Path("../output") / args.dataset

    data = Grapher(str(dataset_dir) + "/")
    num_entities = len(data.id2entity)

    # Grapher stores original queries first, then inverse queries.
    eval_all = data.valid_idx if args.test_data == "valid" else data.test_idx
    n_original = len(eval_all) // 2
    original_eval = eval_all[:n_original]

    # Build chronological first-seen maps from ORIGINAL direction only.
    train_orig = data.train_idx[:len(data.train_idx)//2]
    valid_orig = data.valid_idx[:len(data.valid_idx)//2]
    test_orig = data.test_idx[:len(data.test_idx)//2]
    all_original = list(train_orig) + list(valid_orig) + list(test_orig)

    triple_first, entity_first, relation_first = first_seen_maps(all_original)

    raw = json.load(open(output_dir / args.candidates, encoding="utf-8"))
    all_candidates = {
        int(k): {int(c): score for c, score in v.items()}
        for k, v in raw.items()
    }

    all_records = []
    novel_records = []
    strict_records = []

    for i, q in enumerate(original_eval):
        s, r, o, tq = map(int, q)
        cands = all_candidates.get(i, {})
        filtered = filter_other_true_answers(q, cands, original_eval)

        is_first_appearance = triple_first[(s, r, o)] == tq
        strict_forecastable = (
            is_first_appearance
            and entity_first[s] < tq
            and entity_first[o] < tq
            and relation_first[r] < tq
        )

        rec = {
            "query_index": i,
            "subject": s,
            "relation": r,
            "target": o,
            "timestamp": tq,
            "candidates": cands,
            "filtered_candidates": filtered,
            "is_first_appearance": is_first_appearance,
            "strict_forecastable": strict_forecastable,
        }
        all_records.append(rec)
        if is_first_appearance:
            novel_records.append(rec)
        if strict_forecastable:
            strict_records.append(rec)

    results = {
        "dataset": args.dataset,
        "split": args.test_data,
        "note": (
            "Original-direction only. No frequency-baseline fallback. "
            "First appearance means the exact (head, relation, tail) triple "
            "was never observed before the query timestamp in this corpus."
        ),
        "all_original_facts": summarize(
            "all_original_facts", all_records, num_entities
        ),
        "first_appearance_links": summarize(
            "first_appearance_links", novel_records, num_entities
        ),
        "strict_first_appearance_links": summarize(
            "strict_first_appearance_links", strict_records, num_entities
        ),
    }

    out = output_dir / (
        Path(args.candidates).stem
        + f"_opengap_first_appearance_{args.test_data}.json"
    )
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nWrote: {out}")


if __name__ == "__main__":
    main()
