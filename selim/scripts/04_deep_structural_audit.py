#!/usr/bin/env python3
"""
Step 2C — Deep structural risk audit for the OpenGap temporal KG.

Why this exists
---------------
A large number of length-3 paths can be misleading in a domain-focused corpus:
one central entity (for example Alzheimer Disease) can create a combinatorial
explosion of paths. This audit measures whether temporal structure is diverse
or hub-dominated.

It also replaces the overly pessimistic "seen in TRAIN" eligibility statistic
with a query-time history check: for a fact at year t, an entity/relation is
considered known if it appeared at any year < t.

Inputs:
    outputs/temporal_facts.csv
    outputs/first_appearance.csv
    outputs/rule_pattern_groundings_train.csv

Outputs:
    outputs/deep_structural_audit.json
    outputs/top_train_hubs.csv
    outputs/rule_pattern_diversity.csv
    outputs/query_time_forecastability.csv
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def build_degree_table(train: pd.DataFrame) -> pd.DataFrame:
    degree = Counter()
    neighbors = defaultdict(set)
    relations = defaultdict(Counter)

    for r in train.itertuples():
        degree[r.head_key] += 1
        degree[r.tail_key] += 1
        neighbors[r.head_key].add(r.tail_key)
        neighbors[r.tail_key].add(r.head_key)
        relations[r.head_key][r.relation] += 1
        relations[r.tail_key][r.relation] += 1

    # Human-readable metadata.
    names = {}
    types = {}
    for r in train.itertuples():
        names.setdefault(r.head_key, r.head_name)
        names.setdefault(r.tail_key, r.tail_name)
        types.setdefault(r.head_key, r.head_type)
        types.setdefault(r.tail_key, r.tail_type)

    rows = []
    for entity, d in degree.items():
        rows.append({
            "entity_key": entity,
            "entity_name": names.get(entity, ""),
            "entity_type": types.get(entity, ""),
            "incident_temporal_facts": int(d),
            "distinct_neighbors": int(len(neighbors[entity])),
            "relation_mix": json.dumps(relations[entity], sort_keys=True),
        })
    return pd.DataFrame(rows).sort_values(
        ["incident_temporal_facts", "distinct_neighbors", "entity_key"],
        ascending=[False, False, True],
    )


def parse_nodes(s: str):
    return [x.strip() for x in str(s).split(" -> ") if x.strip()]


def rule_pattern_diversity(groundings: pd.DataFrame) -> pd.DataFrame:
    if groundings.empty:
        return pd.DataFrame()

    x = groundings.copy()
    x["endpoint_pair"] = x["head_key"].astype(str) + "||" + x["tail_key"].astype(str)

    rows = []
    group_cols = ["rule_length", "head_relation", "body_relation_sequence"]
    for key, g in x.groupby(group_cols):
        endpoint_counts = g["endpoint_pair"].value_counts()
        head_year_counts = g["head_year"].value_counts()

        all_intermediates = []
        for s in g["body_nodes"]:
            nodes = parse_nodes(s)
            if len(nodes) > 2:
                all_intermediates.extend(nodes[1:-1])
        intermediate_counts = Counter(all_intermediates)
        top_intermediate, top_intermediate_count = ("", 0)
        if intermediate_counts:
            top_intermediate, top_intermediate_count = intermediate_counts.most_common(1)[0]

        rows.append({
            "rule_length": int(key[0]),
            "head_relation": key[1],
            "body_relation_sequence": key[2],
            "grounding_count": int(len(g)),
            "distinct_endpoint_pairs": int(g["endpoint_pair"].nunique()),
            "distinct_head_years": int(g["head_year"].nunique()),
            "max_endpoint_pair_share": round(
                float(endpoint_counts.iloc[0] / len(g)), 6
            ),
            "max_single_head_year_share": round(
                float(head_year_counts.iloc[0] / len(g)), 6
            ),
            "top_intermediate_entity": top_intermediate,
            "top_intermediate_share": round(
                float(top_intermediate_count / max(1, len(g))), 6
            ),
        })

    return pd.DataFrame(rows).sort_values(
        ["rule_length", "distinct_endpoint_pairs", "grounding_count"],
        ascending=[True, False, False],
    )


def query_time_forecastability(facts: pd.DataFrame, first: pd.DataFrame) -> pd.DataFrame:
    # First year each entity and relation appeared anywhere in the constructed corpus.
    entity_first = {}
    relation_first = {}

    for r in facts.itertuples():
        entity_first[r.head_key] = min(entity_first.get(r.head_key, r.year), r.year)
        entity_first[r.tail_key] = min(entity_first.get(r.tail_key, r.year), r.year)
        relation_first[r.relation] = min(relation_first.get(r.relation, r.year), r.year)

    rows = []
    for r in first.itertuples():
        y = int(r.first_year)
        h_first = int(entity_first[r.head_key])
        t_first = int(entity_first[r.tail_key])
        rel_first = int(relation_first[r.relation])
        rows.append({
            "head_key": r.head_key,
            "relation": r.relation,
            "tail_key": r.tail_key,
            "first_year": y,
            "first_split": r.first_split,
            "head_first_year": h_first,
            "tail_first_year": t_first,
            "relation_first_year": rel_first,
            "head_known_before_query": h_first < y,
            "tail_known_before_query": t_first < y,
            "relation_known_before_query": rel_first < y,
            "strict_query_time_forecastable": (
                h_first < y and t_first < y and rel_first < y
            ),
        })

    return pd.DataFrame(rows).sort_values(
        ["first_year", "relation", "head_key", "tail_key"]
    )


def count_hub_in_groundings(groundings: pd.DataFrame, hubs):
    result = {}
    if groundings.empty:
        return result

    for length in (1, 2, 3):
        g = groundings[groundings["rule_length"] == length]
        if g.empty:
            result[str(length)] = {}
            continue

        any_top1 = 0
        any_top5 = 0
        intermediate_top1 = 0
        intermediate_top5 = 0

        h1 = set(hubs[:1])
        h5 = set(hubs[:5])

        for s in g["body_nodes"]:
            nodes = parse_nodes(s)
            all_nodes = set(nodes)
            intermediates = set(nodes[1:-1]) if len(nodes) > 2 else set()
            any_top1 += bool(all_nodes & h1)
            any_top5 += bool(all_nodes & h5)
            intermediate_top1 += bool(intermediates & h1)
            intermediate_top5 += bool(intermediates & h5)

        n = len(g)
        result[str(length)] = {
            "groundings": int(n),
            "contains_top1_hub_pct": round(100*any_top1/n, 2),
            "contains_top5_hub_pct": round(100*any_top5/n, 2),
            "top1_as_intermediate_pct": round(100*intermediate_top1/n, 2),
            "top5_as_intermediate_pct": round(100*intermediate_top5/n, 2),
        }

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="outputs/temporal_facts.csv")
    ap.add_argument("--first", default="outputs/first_appearance.csv")
    ap.add_argument(
        "--groundings", default="outputs/rule_pattern_groundings_train.csv"
    )
    ap.add_argument("--output-dir", default="outputs")
    args = ap.parse_args()

    out = Path(args.output_dir)
    facts = pd.read_csv(args.facts)
    first = pd.read_csv(args.first)
    groundings = pd.read_csv(args.groundings)

    train = facts[facts["year"] <= 2021].copy()

    hubs = build_degree_table(train)
    hubs.to_csv(out / "top_train_hubs.csv", index=False)
    hub_keys = hubs["entity_key"].tolist()

    pattern_div = rule_pattern_diversity(groundings)
    pattern_div.to_csv(out / "rule_pattern_diversity.csv", index=False)

    qtf = query_time_forecastability(facts, first)
    qtf.to_csv(out / "query_time_forecastability.csv", index=False)

    # Query-time forecastability for genuinely new links in validation/test.
    def split_summary(split_name):
        g = qtf[qtf["first_split"] == split_name]
        if g.empty:
            return {}
        ok = g["strict_query_time_forecastable"]
        return {
            "new_links": int(len(g)),
            "strict_query_time_forecastable": int(ok.sum()),
            "strict_query_time_forecastable_pct": round(100*ok.mean(), 2),
            "new_links_with_new_head": int((~g["head_known_before_query"]).sum()),
            "new_links_with_new_tail": int((~g["tail_known_before_query"]).sum()),
            "new_links_with_new_relation": int((~g["relation_known_before_query"]).sum()),
        }

    # Rule-pattern robustness: descriptive, not a hard filter.
    robustness = {}
    if not pattern_div.empty:
        for length in (1, 2, 3):
            g = pattern_div[pattern_div["rule_length"] == length]
            robustness[str(length)] = {
                "patterns": int(len(g)),
                "patterns_with_2plus_endpoint_pairs": int(
                    (g["distinct_endpoint_pairs"] >= 2).sum()
                ),
                "patterns_with_3plus_endpoint_pairs": int(
                    (g["distinct_endpoint_pairs"] >= 3).sum()
                ),
                "patterns_with_5plus_endpoint_pairs": int(
                    (g["distinct_endpoint_pairs"] >= 5).sum()
                ),
                "patterns_spanning_2plus_head_years": int(
                    (g["distinct_head_years"] >= 2).sum()
                ),
                "patterns_max_pair_share_le_50pct": int(
                    (g["max_endpoint_pair_share"] <= 0.50).sum()
                ),
            }

    audit = {
        "key_warning": (
            "Raw grounding counts are not evidence of robust rules by themselves. "
            "A domain hub can create many paths. Interpret counts together with "
            "endpoint diversity, year diversity and hub concentration."
        ),
        "top_train_hubs": hubs.head(10).to_dict("records"),
        "path_hub_concentration": count_hub_in_groundings(
            groundings, hub_keys
        ),
        "rule_pattern_robustness": robustness,
        "query_time_new_link_forecastability": {
            "validation": split_summary("validation"),
            "test": split_summary("test"),
        },
    }

    (out / "deep_structural_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
