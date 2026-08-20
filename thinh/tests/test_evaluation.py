import json

import numpy as np
import pandas as pd

from opengap.evaluation import enumerate_candidates, evaluate_filtered


class ToyScorer:
    entity_to_id = {"a": 0, "b": 1, "c": 2}
    relation_to_id = {"r": 0}

    def score_tails(self, head_id, relation_id):
        return np.asarray([0.0, 0.7, 0.9])

    def score_heads(self, relation_id, tail_id):
        return np.asarray([0.8, 0.1, 0.2])

    def score_triples(self, triples):
        return np.arange(len(triples), dtype=float)


def test_filtered_ranking_removes_other_known_positive(tmp_path):
    pd.DataFrame(
        [
            {"head": "a", "relation": "r", "tail": "b", "split": "test"},
            {"head": "a", "relation": "r", "tail": "c", "split": "train"},
        ]
    ).to_csv(tmp_path / "triples.csv", index=False)
    output = evaluate_filtered(
        ToyScorer(), tmp_path, split="test", model_name="toy", protocol="unit test"
    )
    assert output.ranks["rank"].tolist() == [1, 1]
    assert output.metrics["mrr"] == 1.0


def test_candidate_enumeration_excludes_known_and_respects_signature(tmp_path):
    pd.DataFrame(
        [
            {"entity_id": "a", "entity_type": "Drug"},
            {"entity_id": "b", "entity_type": "Disease"},
            {"entity_id": "c", "entity_type": "Disease"},
        ]
    ).to_csv(tmp_path / "entities.csv", index=False)
    pd.DataFrame(
        [{"head": "a", "relation": "r", "tail": "b", "split": "train"}]
    ).to_csv(tmp_path / "triples.csv", index=False)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"relation_signatures": {"r": [["Drug", "Disease"]]}}),
        encoding="utf-8",
    )
    candidates = enumerate_candidates(tmp_path)
    assert candidates[["head", "relation", "tail"]].to_records(index=False).tolist() == [
        ("a", "r", "c")
    ]

