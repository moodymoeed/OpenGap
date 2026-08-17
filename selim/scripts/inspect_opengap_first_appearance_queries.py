#!/usr/bin/env python3
"""
Create a human-readable per-query table for OpenGap first-appearance evaluation.

Run from TLogic_official/mycode, for example:

poetry run python inspect_opengap_first_appearance_queries.py \
  -d opengap_ad \
  --test_data valid \
  -c '<candidate_file.json>' \
  --entities_csv ~/Downloads/Selim_OpenGap_Step1_Relation_Extraction/outputs/entities.csv

The optional entities CSV is used only to replace normalized keys such as
Disease:D000544 with human-readable names when available.
"""

import argparse
import csv
import json
from pathlib import Path

from grapher import Grapher


def load_name_map(path):
    if not path:
        return {}
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"entities CSV not found: {p}")
    import pandas as pd
    df = pd.read_csv(p)
    # Support the v6/v7 entities.csv schema.
    key_col = "entity_key" if "entity_key" in df.columns else None
    name_col = "entity_name" if "entity_name" in df.columns else None
    if not key_col or not name_col:
        raise ValueError(
            "Expected columns entity_key and entity_name in entities.csv"
        )
    return dict(zip(df[key_col].astype(str), df[name_col].astype(str)))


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


def rank_target(target, candidates, num_entities):
    if target not in candidates:
        return num_entities
    target_score = candidates[target]
    ordered = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)
    for idx, (_, score) in enumerate(ordered, start=1):
        if score == target_score:
            return idx
    raise RuntimeError("Target score not found.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", required=True)
    ap.add_argument("--test_data", choices=["valid", "test"], default="valid")
    ap.add_argument("-c", "--candidates", required=True)
    ap.add_argument("--entities_csv", default=None)
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()

    dataset_dir = Path("../data") / args.dataset
    output_dir = Path("../output") / args.dataset

    data = Grapher(str(dataset_dir) + "/")
    name_map = load_name_map(args.entities_csv)
    num_entities = len(data.id2entity)

    eval_all = data.valid_idx if args.test_data == "valid" else data.test_idx
    original_eval = eval_all[:len(eval_all)//2]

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

    rows = []
    for i, q in enumerate(original_eval):
        s, r, o, tq = map(int, q)
        if triple_first[(s, r, o)] != tq:
            continue  # first-appearance rows only

        cands_raw = all_candidates.get(i, {})
        cands = filter_other_true_answers(q, cands_raw, original_eval)
        ordered = sorted(cands.items(), key=lambda kv: kv[1], reverse=True)

        strict = (
            entity_first[s] < tq
            and entity_first[o] < tq
            and relation_first[r] < tq
        )
        target_rank = rank_target(o, cands, num_entities)

        s_key = data.id2entity[s]
        o_key = data.id2entity[o]
        rel = data.id2relation[r]

        row = {
            "query_index": i,
            "year": tq,
            "strict_forecastable": strict,
            "head_key": s_key,
            "head_name": name_map.get(s_key, s_key),
            "relation": rel,
            "tail_key": o_key,
            "tail_name": name_map.get(o_key, o_key),
            "head_first_year": entity_first[s],
            "tail_first_year": entity_first[o],
            "relation_first_year": relation_first[r],
            "candidate_count": len(cands),
            "target_present": o in cands,
            "target_rank": target_rank,
            "hits@1": target_rank <= 1,
            "hits@3": target_rank <= 3,
            "hits@5": target_rank <= 5,
            "hits@10": target_rank <= 10,
        }

        for k in range(1, args.topk + 1):
            if k <= len(ordered):
                ent_id, score = ordered[k-1]
                key = data.id2entity[ent_id]
                row[f"pred_{k}_key"] = key
                row[f"pred_{k}_name"] = name_map.get(key, key)
                row[f"pred_{k}_score"] = score
            else:
                row[f"pred_{k}_key"] = ""
                row[f"pred_{k}_name"] = ""
                row[f"pred_{k}_score"] = ""

        rows.append(row)

    # Strict rows first, then by target rank.
    rows.sort(key=lambda x: (not x["strict_forecastable"], x["target_rank"], x["query_index"]))

    out = output_dir / (
        Path(args.candidates).stem
        + f"_first_appearance_query_table_{args.test_data}.csv"
    )

    if rows:
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"Wrote: {out}")
    print(f"First-appearance queries: {len(rows)}")
    print(f"Strict forecastable: {sum(r['strict_forecastable'] for r in rows)}")
    print("\nSTRICT FIRST-APPEARANCE QUERIES")
    print("-" * 100)
    for r in rows:
        if not r["strict_forecastable"]:
            continue
        print(
            f"{r['year']} | {r['head_name']} --{r['relation']}--> {r['tail_name']} "
            f"| candidates={r['candidate_count']} | target_rank={r['target_rank']}"
        )


if __name__ == "__main__":
    main()
