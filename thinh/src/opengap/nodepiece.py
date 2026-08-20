"""Native NodePiece training and scoring through PyKEEN's official implementation."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .evaluation import Scorer, enumerate_candidates, evaluate_filtered, score_candidates
from .paths import ensure_local_cache_environment


class NodePieceScorer(Scorer):
    def __init__(self, model, entity_to_id: dict[str, int], relation_to_id: dict[str, int], device):
        self.model = model
        self.entity_to_id = entity_to_id
        self.relation_to_id = relation_to_id
        self.device = device

    def score_tails(self, head_id: int, relation_id: int) -> np.ndarray:
        batch = torch.as_tensor([[head_id, relation_id]], device=self.device)
        with torch.inference_mode():
            return self.model.score_t(batch).squeeze(0).detach().cpu().numpy()

    def score_heads(self, relation_id: int, tail_id: int) -> np.ndarray:
        batch = torch.as_tensor([[relation_id, tail_id]], device=self.device)
        with torch.inference_mode():
            return self.model.score_h(batch).squeeze(0).detach().cpu().numpy()

    def score_triples(self, triples: np.ndarray) -> np.ndarray:
        scores = []
        for start in range(0, len(triples), 512):
            batch = torch.as_tensor(triples[start : start + 512], device=self.device)
            with torch.inference_mode():
                scores.append(self.model.score_hrt(batch).squeeze(-1).detach().cpu().numpy())
        return np.concatenate(scores)


def _load_factories(graph_dir: Path):
    ensure_local_cache_environment()
    from pykeen.triples import TriplesFactory

    triples = pd.read_csv(graph_dir / "triples.csv")
    entities = sorted(set(triples["head"]).union(triples["tail"]))
    relations = sorted(set(triples["relation"]))
    entity_to_id = {entity: index for index, entity in enumerate(entities)}
    relation_to_id = {relation: index for index, relation in enumerate(relations)}

    def factory(part: str):
        frame = triples if part == "all" else triples[triples["split"] == part]
        array = frame[["head", "relation", "tail"]].to_numpy(dtype=str)
        return TriplesFactory.from_labeled_triples(
            array,
            entity_to_id=entity_to_id,
            relation_to_id=relation_to_id,
            # NodePiece tokenization requires inverse relations. PyKEEN keeps
            # the labeled training triples as positives and adds inverses for
            # structural encoding/training internally.
            create_inverse_triples=(part in {"train", "all"}),
        )

    return factory("train"), factory("valid"), factory("test"), factory("all"), entity_to_id, relation_to_id


def _build_model(train_factory, *, embedding_dim, num_anchors, anchor_tokens, relation_tokens, seed, device):
    from pykeen.models import NodePiece

    return NodePiece(
        triples_factory=train_factory,
        tokenizers=["AnchorTokenizer", "RelationTokenizer"],
        tokenizers_kwargs=[{"selection_kwargs": {"num_anchors": num_anchors}}, {}],
        num_tokens=[anchor_tokens, relation_tokens],
        embedding_dim=embedding_dim,
        interaction="DistMult",
        aggregation="mlp",
        random_seed=seed,
    ).to(device)


def _train_model(model, factory, *, epochs, batch_size):
    from pykeen.training import SLCWATrainingLoop

    optimizer = torch.optim.Adam(model.get_grad_params(), lr=5e-3)
    loop = SLCWATrainingLoop(
        model=model,
        triples_factory=factory,
        optimizer=optimizer,
        negative_sampler="basic",
        negative_sampler_kwargs={"num_negs_per_pos": 32, "filtered": True},
    )
    return loop.train(
        triples_factory=factory,
        num_epochs=epochs,
        batch_size=min(batch_size, factory.num_triples),
        use_tqdm=False,
        use_tqdm_batch=False,
    )


def run_nodepiece(
    graph_dir: Path,
    output_dir: Path,
    *,
    epochs: int = 300,
    embedding_dim: int = 64,
    num_anchors: int = 20,
    anchor_tokens: int = 5,
    relation_tokens: int = 4,
    batch_size: int = 128,
    seed: int = 42,
    device: str = "auto",
) -> dict:
    ensure_local_cache_environment()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    resolved_device = torch.device(
        "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    )

    train, _, _, full, entity_to_id, relation_to_id = _load_factories(graph_dir)
    evaluation_model = _build_model(
        train,
        embedding_dim=embedding_dim,
        num_anchors=num_anchors,
        anchor_tokens=anchor_tokens,
        relation_tokens=relation_tokens,
        seed=seed,
        device=resolved_device,
    )
    evaluation_losses = _train_model(
        evaluation_model, train, epochs=epochs, batch_size=batch_size
    )
    evaluation_model.eval()
    evaluation_scorer = NodePieceScorer(
        evaluation_model, entity_to_id, relation_to_id, resolved_device
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = evaluate_filtered(
        evaluation_scorer,
        graph_dir,
        split="test",
        model_name="NodePiece",
        protocol="trained on train only; full-entity filtered head+tail ranking",
    )
    evaluation.ranks.to_csv(output_dir / "test_ranks.csv", index=False)

    # Discovery phase: once the held-out metrics are frozen, refit a fresh
    # NodePiece instance on every currently known link. Candidate gaps are
    # absent from this full graph, so no evaluation leakage is introduced.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    discovery_model = _build_model(
        full,
        embedding_dim=embedding_dim,
        num_anchors=num_anchors,
        anchor_tokens=anchor_tokens,
        relation_tokens=relation_tokens,
        seed=seed,
        device=resolved_device,
    )
    discovery_losses = _train_model(
        discovery_model, full, epochs=epochs, batch_size=batch_size
    )
    discovery_model.eval()
    discovery_scorer = NodePieceScorer(
        discovery_model, entity_to_id, relation_to_id, resolved_device
    )
    candidates = score_candidates(discovery_scorer, enumerate_candidates(graph_dir))
    candidates.to_csv(output_dir / "candidate_scores.csv", index=False)
    entity_embeddings = discovery_model.entity_representations[0]().detach().cpu().numpy()
    relation_embeddings = discovery_model.relation_representations[0]().detach().cpu().numpy()
    np.save(output_dir / "entity_embeddings.npy", entity_embeddings)
    np.save(output_dir / "relation_embeddings.npy", relation_embeddings)
    pd.DataFrame(
        sorted(entity_to_id.items(), key=lambda item: item[1]), columns=["entity_id", "embedding_row"]
    ).to_csv(output_dir / "entity_embedding_index.csv", index=False)
    direct_relations = sorted(relation_to_id.items(), key=lambda item: item[1])
    relation_rows = [
        {"relation": relation, "direction": "direct", "embedding_row": relation_id}
        for relation, relation_id in direct_relations
    ]
    if len(relation_embeddings) == 2 * len(direct_relations):
        relation_rows.extend(
            {
                "relation": relation,
                "direction": "inverse",
                "embedding_row": relation_id + len(direct_relations),
            }
            for relation, relation_id in direct_relations
        )
    pd.DataFrame(relation_rows).to_csv(
        output_dir / "relation_embedding_index.csv", index=False
    )
    pd.DataFrame(
        {
            "epoch": np.tile(np.arange(1, epochs + 1), 2),
            "phase": ["evaluation_train_only"] * epochs + ["discovery_full_graph"] * epochs,
            "loss": evaluation_losses + discovery_losses,
        }
    ).to_csv(
        output_dir / "loss.csv", index=False
    )
    graph_manifest = json.loads((graph_dir / "manifest.json").read_text(encoding="utf-8"))
    metadata = {
        **evaluation.metrics,
        "implementation": "pykeen.models.NodePiece",
        "pykeen_version": "1.11.1",
        "embedding_dim": embedding_dim,
        "anchors": num_anchors,
        "anchor_tokens_per_entity": anchor_tokens,
        "relation_tokens_per_entity": relation_tokens,
        "interaction": "DistMult",
        "epochs": epochs,
        "seed": seed,
        "device": str(resolved_device),
        "graph_sha256": graph_manifest["sha256_triples_csv"],
        "evaluation_final_loss": float(evaluation_losses[-1]),
        "discovery_final_loss": float(discovery_losses[-1]),
        "candidate_scoring_regime": "fresh refit on all 259 known triples after evaluation",
        "entity_embedding_shape": list(entity_embeddings.shape),
        "relation_embedding_shape": list(relation_embeddings.shape),
        "candidate_count": len(candidates),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    torch.save(
        {"model": discovery_model.state_dict(), "entity_to_id": entity_to_id, "relation_to_id": relation_to_id, "metadata": metadata},
        output_dir / "model.pt",
    )
    return metadata
