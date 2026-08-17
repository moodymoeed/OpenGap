#!/usr/bin/env python3
"""
Step 2B — Exhaustive pre-TLogic feasibility audit.

This is NOT a replacement for official TLogic. It answers, before model
execution, whether the constructed temporal KG contains enough structure for
temporal logical-rule learning.

Because this PoC graph is small, we deliberately enumerate all temporal body
paths of lengths 1, 2 and 3 in the TRAIN split rather than using sampling.

Outputs
-------
outputs/feasibility_audit.json
outputs/rule_pattern_groundings_train.csv
outputs/top_rule_patterns_train.csv
outputs/future_novelty_audit.csv
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import pandas as pd


def inverse_label(r: str) -> str:
    return f"{r}__INV"


def edge_view(facts: pd.DataFrame):
    """Create bidirectional traversal edges with explicit inverse labels."""
    edges = []
    for idx, r in facts.reset_index(drop=True).iterrows():
        eid = int(idx)
        base = {
            "edge_id": eid,
            "year": int(r.year),
            "fact_head": r.head_key,
            "fact_tail": r.tail_key,
            "fact_relation": r.relation,
        }
        edges.append({
            **base,
            "src": r.head_key, "dst": r.tail_key,
            "trav_relation": r.relation, "is_inverse": False,
        })
        edges.append({
            **base,
            "src": r.tail_key, "dst": r.head_key,
            "trav_relation": inverse_label(r.relation), "is_inverse": True,
        })
    return edges


def build_adjacency(edges):
    adj = defaultdict(list)
    for e in edges:
        adj[e["src"]].append(e)
    for node in adj:
        adj[node].sort(key=lambda x: (x["year"], x["trav_relation"], x["dst"], x["edge_id"]))
    return adj


def enumerate_prior_paths(adj, start, target, head_edge_id, head_year, length):
    """
    Enumerate simple-node temporal paths:
      T1 <= T2 <= ... <= TL < head_year

    The direct head fact itself cannot be reused as a body edge.
    """
    out = []

    def dfs(node, depth, prev_year, used_nodes, path):
        if depth == length:
            if node == target:
                out.append(list(path))
            return

        for e in adj.get(node, []):
            if e["edge_id"] == head_edge_id:
                continue
            if e["year"] >= head_year:
                continue
            if prev_year is not None and e["year"] < prev_year:
                continue
            # Avoid degenerate repeated-node loops inside the body.
            if e["dst"] in used_nodes and not (depth + 1 == length and e["dst"] == target):
                continue
            path.append(e)
            dfs(
                e["dst"], depth + 1, e["year"],
                used_nodes | {e["dst"]}, path
            )
            path.pop()

    dfs(start, 0, None, {start}, [])
    return out


def undirected_components(facts):
    adj = defaultdict(set)
    nodes = set()
    for r in facts.itertuples():
        nodes.add(r.head_key); nodes.add(r.tail_key)
        adj[r.head_key].add(r.tail_key)
        adj[r.tail_key].add(r.head_key)
    seen = set()
    sizes = []
    for n in nodes:
        if n in seen:
            continue
        stack = [n]; seen.add(n); size = 0
        while stack:
            u = stack.pop(); size += 1
            for v in adj.get(u, []):
                if v not in seen:
                    seen.add(v); stack.append(v)
        sizes.append(size)
    return sorted(sizes, reverse=True)


def degree_stats(facts):
    deg = Counter()
    for r in facts.itertuples():
        deg[r.head_key] += 1
        deg[r.tail_key] += 1
    vals = sorted(deg.values())
    if not vals:
        return {}
    return {
        "min": int(vals[0]),
        "median": float(median(vals)),
        "mean": round(sum(vals) / len(vals), 3),
        "max": int(vals[-1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="outputs/temporal_facts.csv")
    ap.add_argument("--first", default="outputs/first_appearance.csv")
    ap.add_argument("--output-dir", default="outputs")
    args = ap.parse_args()

    out = Path(args.output_dir)
    facts = pd.read_csv(args.facts)
    first = pd.read_csv(args.first)

    train = facts[facts["year"] <= 2021].copy().reset_index(drop=True)
    valid = facts[facts["year"] == 2022].copy()
    test = facts[facts["year"] >= 2023].copy()

    train_entities = set(train["head_key"]) | set(train["tail_key"])
    train_relations = set(train["relation"])

    def eligibility(df, history_entities, history_relations):
        if df.empty:
            return {}
        rows = []
        for r in df.itertuples():
            rows.append({
                "both_entities_seen": r.head_key in history_entities and r.tail_key in history_entities,
                "relation_seen": r.relation in history_relations,
            })
        x = pd.DataFrame(rows)
        return {
            "facts": int(len(x)),
            "both_entities_seen_count": int(x["both_entities_seen"].sum()),
            "both_entities_seen_pct": round(100*x["both_entities_seen"].mean(), 2),
            "relation_seen_count": int(x["relation_seen"].sum()),
            "relation_seen_pct": round(100*x["relation_seen"].mean(), 2),
            "strict_train_vocab_eligible_count": int(
                (x["both_entities_seen"] & x["relation_seen"]).sum()
            ),
            "strict_train_vocab_eligible_pct": round(
                100*(x["both_entities_seen"] & x["relation_seen"]).mean(), 2
            ),
        }

    # First-appearance / genuinely new link audit.
    future_rows = []
    for r in first.itertuples():
        future_rows.append({
            "head_key": r.head_key,
            "relation": r.relation,
            "tail_key": r.tail_key,
            "first_year": int(r.first_year),
            "first_split": r.first_split,
            "head_seen_in_train": r.head_key in train_entities,
            "tail_seen_in_train": r.tail_key in train_entities,
            "relation_seen_in_train": r.relation in train_relations,
        })
    future = pd.DataFrame(future_rows)
    if len(future):
        future["strict_train_vocab_eligible"] = (
            future["head_seen_in_train"]
            & future["tail_seen_in_train"]
            & future["relation_seen_in_train"]
        )
    future.to_csv(out / "future_novelty_audit.csv", index=False)

    # Exhaustive TRAIN-only cyclic temporal path audit, lengths 1/2/3.
    edges = edge_view(train)
    adj = build_adjacency(edges)

    grounding_rows = []
    head_coverage = {1: set(), 2: set(), 3: set()}

    for head_id, h in train.iterrows():
        for length in (1, 2, 3):
            paths = enumerate_prior_paths(
                adj=adj,
                start=h["head_key"],
                target=h["tail_key"],
                head_edge_id=int(head_id),
                head_year=int(h["year"]),
                length=length,
            )
            if paths:
                head_coverage[length].add(int(head_id))
            for p in paths:
                body_relations = tuple(e["trav_relation"] for e in p)
                grounding_rows.append({
                    "rule_length": length,
                    "head_relation": h["relation"],
                    "body_relation_sequence": " -> ".join(body_relations),
                    "head_year": int(h["year"]),
                    "head_key": h["head_key"],
                    "tail_key": h["tail_key"],
                    "body_years": " -> ".join(str(e["year"]) for e in p),
                    "body_nodes": " -> ".join(
                        [h["head_key"]] + [e["dst"] for e in p]
                    ),
                })

    groundings = pd.DataFrame(grounding_rows)
    groundings.to_csv(out / "rule_pattern_groundings_train.csv", index=False)

    if len(groundings):
        top = (
            groundings.groupby(
                ["rule_length", "head_relation", "body_relation_sequence"],
                as_index=False
            )
            .agg(
                grounding_count=("head_year", "size"),
                distinct_endpoint_pairs=(
                    "head_key",
                    lambda s: 0  # replaced below
                ),
                distinct_head_years=("head_year", "nunique"),
            )
        )
        # Distinct endpoint pairs needs both head/tail; calculate separately.
        pair_counts = (
            groundings.assign(
                endpoint_pair=groundings["head_key"].astype(str) + "||" + groundings["tail_key"].astype(str)
            )
            .groupby(["rule_length", "head_relation", "body_relation_sequence"])["endpoint_pair"]
            .nunique()
            .rename("distinct_endpoint_pairs")
            .reset_index()
        )
        top = top.drop(columns=["distinct_endpoint_pairs"]).merge(
            pair_counts,
            on=["rule_length", "head_relation", "body_relation_sequence"],
            how="left"
        )
        top = top.sort_values(
            ["rule_length", "grounding_count", "distinct_endpoint_pairs"],
            ascending=[True, False, False]
        )
    else:
        top = pd.DataFrame(columns=[
            "rule_length", "head_relation", "body_relation_sequence",
            "grounding_count", "distinct_head_years", "distinct_endpoint_pairs"
        ])
    top.to_csv(out / "top_rule_patterns_train.csv", index=False)

    comp_sizes = undirected_components(train)
    n_train_entities = len(train_entities)

    audit = {
        "important_interpretation": (
            "Exact triple recurrence is NOT the same as TLogic rule support. "
            "The cyclic-path statistics below are the relevant pre-model structural audit."
        ),
        "temporal_fact_counts": {
            "all": int(len(facts)),
            "train": int(len(train)),
            "validation": int(len(valid)),
            "test": int(len(test)),
        },
        "train_graph": {
            "entities": int(n_train_entities),
            "relations": int(len(train_relations)),
            "connected_components_undirected": int(len(comp_sizes)),
            "largest_component_entities": int(comp_sizes[0]) if comp_sizes else 0,
            "largest_component_pct": round(100*comp_sizes[0]/n_train_entities, 2) if comp_sizes and n_train_entities else 0.0,
            "degree_stats": degree_stats(train),
        },
        "validation_train_vocab_eligibility": eligibility(valid, train_entities, train_relations),
        "test_train_vocab_eligibility": eligibility(test, train_entities, train_relations),
        "first_appearance": {
            "all_unique_triples": int(len(first)),
            "train": int((first["first_year"] <= 2021).sum()),
            "validation_2022": int((first["first_year"] == 2022).sum()),
            "test_2023plus": int((first["first_year"] >= 2023).sum()),
            "test_new_links_strict_train_vocab_eligible": int(
                (
                    (future["first_year"] >= 2023)
                    & future["strict_train_vocab_eligible"]
                ).sum()
            ) if len(future) else 0,
        },
        "cyclic_temporal_structure_train": {
            "length_1": {
                "groundings": int((groundings["rule_length"] == 1).sum()) if len(groundings) else 0,
                "unique_rule_patterns": int(
                    top[top["rule_length"] == 1][
                        ["head_relation", "body_relation_sequence"]
                    ].drop_duplicates().shape[0]
                ) if len(top) else 0,
                "head_facts_with_at_least_one_prior_path": int(len(head_coverage[1])),
                "head_fact_coverage_pct": round(100*len(head_coverage[1])/len(train), 2) if len(train) else 0.0,
            },
            "length_2": {
                "groundings": int((groundings["rule_length"] == 2).sum()) if len(groundings) else 0,
                "unique_rule_patterns": int(
                    top[top["rule_length"] == 2][
                        ["head_relation", "body_relation_sequence"]
                    ].drop_duplicates().shape[0]
                ) if len(top) else 0,
                "head_facts_with_at_least_one_prior_path": int(len(head_coverage[2])),
                "head_fact_coverage_pct": round(100*len(head_coverage[2])/len(train), 2) if len(train) else 0.0,
            },
            "length_3": {
                "groundings": int((groundings["rule_length"] == 3).sum()) if len(groundings) else 0,
                "unique_rule_patterns": int(
                    top[top["rule_length"] == 3][
                        ["head_relation", "body_relation_sequence"]
                    ].drop_duplicates().shape[0]
                ) if len(top) else 0,
                "head_facts_with_at_least_one_prior_path": int(len(head_coverage[3])),
                "head_fact_coverage_pct": round(100*len(head_coverage[3])/len(train), 2) if len(train) else 0.0,
            },
        },
    }

    (out / "feasibility_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
