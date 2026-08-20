"""Shared full-entity filtered evaluation and schema-valid gap enumeration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd


class Scorer(Protocol):
    entity_to_id: dict[str, int]
    relation_to_id: dict[str, int]

    def score_tails(self, head_id: int, relation_id: int) -> np.ndarray: ...

    def score_heads(self, relation_id: int, tail_id: int) -> np.ndarray: ...

    def score_triples(self, triples: np.ndarray) -> np.ndarray: ...


@dataclass
class EvaluationOutput:
    metrics: dict[str, float | int | str]
    ranks: pd.DataFrame


def _known_maps(triples: pd.DataFrame, entity_to_id: dict, relation_to_id: dict):
    tails: dict[tuple[int, int], set[int]] = {}
    heads: dict[tuple[int, int], set[int]] = {}
    for row in triples.itertuples(index=False):
        h, r, t = entity_to_id[row.head], relation_to_id[row.relation], entity_to_id[row.tail]
        tails.setdefault((h, r), set()).add(t)
        heads.setdefault((r, t), set()).add(h)
    return tails, heads


def _rank(scores: np.ndarray, target: int, filtered: set[int]) -> int:
    values = np.asarray(scores, dtype=np.float64).copy()
    target_score = values[target]
    for index in filtered:
        if index != target:
            values[index] = -np.inf
    # Average rank under exact ties gives a stable, conventional tie policy.
    greater = int(np.sum(values > target_score))
    equal = int(np.sum(values == target_score))
    return greater + 1 + (equal - 1) // 2


def evaluate_filtered(
    scorer: Scorer,
    graph_dir: Path,
    *,
    split: str = "test",
    model_name: str,
    protocol: str,
) -> EvaluationOutput:
    triples = pd.read_csv(graph_dir / "triples.csv")
    evaluation = triples[triples["split"] == split]
    known_tails, known_heads = _known_maps(triples, scorer.entity_to_id, scorer.relation_to_id)
    rows: list[dict] = []
    ranks: list[int] = []
    for row in evaluation.itertuples(index=False):
        h = scorer.entity_to_id[row.head]
        r = scorer.relation_to_id[row.relation]
        t = scorer.entity_to_id[row.tail]
        tail_rank = _rank(scorer.score_tails(h, r), t, known_tails.get((h, r), set()))
        head_rank = _rank(scorer.score_heads(r, t), h, known_heads.get((r, t), set()))
        ranks.extend([tail_rank, head_rank])
        rows.extend(
            [
                {"head": row.head, "relation": row.relation, "tail": row.tail, "side": "tail", "rank": tail_rank},
                {"head": row.head, "relation": row.relation, "tail": row.tail, "side": "head", "rank": head_rank},
            ]
        )
    rank_array = np.asarray(ranks, dtype=np.float64)
    metrics: dict[str, float | int | str] = {
        "model": model_name,
        "split": split,
        "protocol": protocol,
        "evaluated_triples": len(evaluation),
        "evaluated_queries": len(rank_array),
        "mean_rank": float(rank_array.mean()),
        "mrr": float(np.mean(1.0 / rank_array)),
        "hits_at_1": float(np.mean(rank_array <= 1)),
        "hits_at_3": float(np.mean(rank_array <= 3)),
        "hits_at_10": float(np.mean(rank_array <= 10)),
    }
    return EvaluationOutput(metrics=metrics, ranks=pd.DataFrame(rows))


def enumerate_candidates(graph_dir: Path) -> pd.DataFrame:
    """Enumerate every schema-valid triple absent from all known splits."""

    entities = pd.read_csv(graph_dir / "entities.csv")
    triples = pd.read_csv(graph_dir / "triples.csv")
    manifest = json.loads((graph_dir / "manifest.json").read_text(encoding="utf-8"))
    by_type = {
        entity_type: sorted(frame["entity_id"].tolist())
        for entity_type, frame in entities.groupby("entity_type")
    }
    known = set(zip(triples["head"], triples["relation"], triples["tail"]))
    rows = []
    for relation, signatures in manifest["relation_signatures"].items():
        for head_type, tail_type in signatures:
            for head in by_type[head_type]:
                for tail in by_type[tail_type]:
                    candidate = (head, relation, tail)
                    if head == tail or candidate in known:
                        continue
                    rows.append(
                        {
                            "head": head,
                            "relation": relation,
                            "tail": tail,
                            "head_type": head_type,
                            "tail_type": tail_type,
                            "known_link": False,
                        }
                    )
    return pd.DataFrame(rows).drop_duplicates(["head", "relation", "tail"])


def score_candidates(scorer: Scorer, candidates: pd.DataFrame) -> pd.DataFrame:
    id_triples = np.asarray(
        [
            [scorer.entity_to_id[h], scorer.relation_to_id[r], scorer.entity_to_id[t]]
            for h, r, t in candidates[["head", "relation", "tail"]].itertuples(index=False, name=None)
        ],
        dtype=np.int64,
    )
    scores = scorer.score_triples(id_triples)
    result = candidates.copy()
    result["score"] = np.asarray(scores, dtype=np.float64)
    result = result.sort_values(
        ["score", "head", "relation", "tail"], ascending=[False, True, True, True]
    ).reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1)
    return result
