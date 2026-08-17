#!/usr/bin/env python3
"""
Strict evaluator for an official TLogic candidate JSON.

Purpose
-------
The official TLogic evaluate.py substitutes a frequency baseline when the
rule-application stage returns an empty candidate set. That is useful for
repository-compatible benchmarking, but it mixes two systems.

This script reports:
1) TLogic-only metrics with NO fallback;
2) candidate coverage;
3) target-in-candidate coverage;
4) metrics conditioned on TLogic producing at least one candidate;
5) original-direction vs inverse-direction results separately;
6) Hits@5 (requested for OpenGap).

Run from TLogic/mycode, e.g.
    python evaluate_strict_opengap.py \
        -d opengap_ad \
        --test_data valid \
        -c <candidate_file.json>
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict

from grapher import Grapher


def filter_candidates(test_query, candidates, test_data):
    """Same filtered-evaluation idea as official evaluate.py."""
    out = dict(candidates)
    for q in test_data:
        same_query = (
            q[0] == test_query[0]
            and q[1] == test_query[1]
            and q[3] == test_query[3]
            and q[2] != test_query[2]
        )
        if same_query:
            out.pop(int(q[2]), None)
    return out


def best_rank(target, candidates, num_entities):
    """
    Best-tie rank, matching the official evaluator's tie convention.
    If target is absent, assign rank = number of entities.
    """
    if target not in candidates:
        return num_entities

    # Candidate JSON is already score-sorted by apply.py, but sort again
    # explicitly so this evaluator does not depend on JSON insertion order.
    ordered = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)
    target_score = candidates[target]
    for idx, (_, score) in enumerate(ordered, start=1):
        if score == target_score:
            return idx
    raise RuntimeError("Target score unexpectedly not found.")


def summarize(indices, test_data, all_candidates, num_entities):
    n = len(indices)
    no_cands = 0
    target_present = 0
    ranks = []
    candidate_query_ranks = []

    hits = {1: 0, 3: 0, 5: 0, 10: 0}

    for i in indices:
        q = test_data[i]
        raw = all_candidates.get(i, {})
        if not raw:
            no_cands += 1

        cands = filter_candidates(q, raw, test_data)
        target = int(q[2])

        if target in cands:
            target_present += 1

        rank = best_rank(target, cands, num_entities)
        ranks.append(rank)

        if raw:
            candidate_query_ranks.append(rank)

        for k in hits:
            if rank <= k:
                hits[k] += 1

    def safe_div(a, b):
        return a / b if b else None

    # Strict: no fallback. Missing target / no-candidate queries receive
    # rank = num_entities, mirroring the official rank convention except that
    # we never inject baseline candidates.
    strict = {
        "queries": n,
        "no_candidate_queries": no_cands,
        "candidate_coverage": safe_div(n - no_cands, n),
        "target_in_candidate_queries": target_present,
        "target_in_candidate_coverage": safe_div(target_present, n),
        "hits@1": safe_div(hits[1], n),
        "hits@3": safe_div(hits[3], n),
        "hits@5": safe_div(hits[5], n),
        "hits@10": safe_div(hits[10], n),
        "mrr": safe_div(sum(1.0 / r for r in ranks), n),
    }

    # Conditional ranking quality: among queries where rules generated at
    # least one candidate. This should always be read together with coverage.
    cq = len(candidate_query_ranks)
    conditioned_hits = {
        k: sum(r <= k for r in candidate_query_ranks) for k in hits
    }
    conditioned = {
        "queries_with_candidates": cq,
        "hits@1": safe_div(conditioned_hits[1], cq),
        "hits@3": safe_div(conditioned_hits[3], cq),
        "hits@5": safe_div(conditioned_hits[5], cq),
        "hits@10": safe_div(conditioned_hits[10], cq),
        "mrr": safe_div(sum(1.0 / r for r in candidate_query_ranks), cq),
    }

    return {"strict_no_fallback": strict, "conditional_on_candidate": conditioned}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", required=True)
    ap.add_argument("--test_data", default="valid", choices=["valid", "test"])
    ap.add_argument("-c", "--candidates", required=True)
    args = ap.parse_args()

    dataset_dir = Path("../data") / args.dataset
    output_dir = Path("../output") / args.dataset

    data = Grapher(str(dataset_dir) + "/")
    test_data = data.valid_idx if args.test_data == "valid" else data.test_idx
    num_entities = len(data.id2entity)

    raw = json.load(open(output_dir / args.candidates, encoding="utf-8"))
    all_candidates = {
        int(k): {int(c): score for c, score in v.items()}
        for k, v in raw.items()
    }

    # Grapher.add_inverses() stacks [originals, inverses].
    if len(test_data) % 2:
        raise RuntimeError("Expected original + inverse query pairs, but count is odd.")

    n_orig = len(test_data) // 2
    groups = {
        "all_directions": list(range(len(test_data))),
        "original_direction_only": list(range(n_orig)),
        "inverse_direction_only": list(range(n_orig, len(test_data))),
    }

    results = {
        "dataset": args.dataset,
        "split": args.test_data,
        "num_entities": num_entities,
        "query_structure": {
            "original_facts": n_orig,
            "inverse_queries_added_by_grapher": n_orig,
            "total_directional_queries": len(test_data),
        },
        "important_note": (
            "No frequency-baseline fallback is used here. "
            "The official evaluate.py result should be reported separately "
            "as repository-compatible evaluation."
        ),
        "results": {},
        "by_relation_all_directions": {},
    }

    for name, idxs in groups.items():
        results["results"][name] = summarize(
            idxs, test_data, all_candidates, num_entities
        )

    by_rel = defaultdict(list)
    for i, q in enumerate(test_data):
        by_rel[data.id2relation[int(q[1])]].append(i)

    for rel, idxs in sorted(by_rel.items()):
        results["by_relation_all_directions"][rel] = summarize(
            idxs, test_data, all_candidates, num_entities
        )["strict_no_fallback"]

    out_path = output_dir / (
        Path(args.candidates).stem + f"_strict_{args.test_data}.json"
    )
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(json.dumps(results, indent=2))
    print(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()
