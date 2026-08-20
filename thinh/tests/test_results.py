from pathlib import Path
import hashlib
import json

import pandas as pd
import numpy as np


MODULE = Path(__file__).resolve().parents[1]
GRAPH = MODULE / "data" / "processed"
RESULTS = MODULE / "results"


def test_top10_are_missing_schema_valid_links():
    known = pd.read_csv(GRAPH / "triples.csv")
    known_set = set(zip(known["head"], known["relation"], known["tail"]))
    top10 = pd.read_csv(RESULTS / "top10_missing_links.csv")
    assert len(top10) == 10
    assert top10["known_link"].eq(False).all()
    assert top10["models_agree"].all()
    assert not (
        set(zip(top10["head"], top10["relation"], top10["tail"])) & known_set
    )


def test_model_outputs_share_candidate_universe_and_test_protocol():
    nodepiece = pd.read_csv(RESULTS / "nodepiece" / "candidate_scores.csv")
    ultra = pd.read_csv(RESULTS / "ultra" / "candidate_scores.csv")
    assert len(nodepiece) == len(ultra) == 13_451
    columns = ["head", "relation", "tail"]
    assert set(map(tuple, nodepiece[columns].to_numpy())) == set(map(tuple, ultra[columns].to_numpy()))
    metrics = pd.read_csv(RESULTS / "model_metrics.csv")
    assert metrics["queries"].eq(74).all()
    assert metrics["MRR"].between(0, 1).all()
    assert metrics["Hits@10"].between(0, 1).all()


def test_results_match_frozen_graph_and_discovery_regime():
    digest = hashlib.sha256((GRAPH / "triples.csv").read_bytes()).hexdigest()
    for model in ("nodepiece", "ultra"):
        metadata = json.loads((RESULTS / model / "metrics.json").read_text(encoding="utf-8"))
        assert metadata["graph_sha256"] == digest
        assert "all 259 known triples" in metadata["candidate_scoring_regime"]


def test_nodepiece_exports_entity_and_relation_representations():
    entities = np.load(RESULTS / "nodepiece" / "entity_embeddings.npy")
    relations = np.load(RESULTS / "nodepiece" / "relation_embeddings.npy")
    entity_index = pd.read_csv(RESULTS / "nodepiece" / "entity_embedding_index.csv")
    relation_index = pd.read_csv(RESULTS / "nodepiece" / "relation_embedding_index.csv")
    assert entities.shape == (100, 64)
    assert relations.shape == (16, 64)
    assert len(entity_index) == entities.shape[0]
    assert len(relation_index) == relations.shape[0]
