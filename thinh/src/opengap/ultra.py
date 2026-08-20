"""Native zero-shot inference with the official pretrained ULTRA model."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.nn.conv import MessagePassing

from .evaluation import Scorer, enumerate_candidates, evaluate_filtered, score_candidates
from .paths import CACHE_DIR, MODULE_ROOT, ensure_local_cache_environment


ULTRA_COMMIT = "427966ad8ed60420eef034063d44f3153addff90"
CHECKPOINT_NAME = "ultra_4g.pth"
RELATION_CONFIG = {
    "class": "RelNBFNet",
    "input_dim": 64,
    "hidden_dims": [64, 64, 64, 64, 64, 64],
    "message_func": "distmult",
    "aggregate_func": "sum",
    "short_cut": True,
    "layer_norm": True,
}
ENTITY_CONFIG = {
    "class": "EntityNBFNet",
    "input_dim": 64,
    "hidden_dims": [64, 64, 64, 64, 64, 64],
    "message_func": "distmult",
    "aggregate_func": "sum",
    "short_cut": True,
    "layer_norm": True,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_official_ultra(ultra_root: Path):
    if not (ultra_root / "ultra" / "models.py").exists():
        raise FileNotFoundError(
            f"Official ULTRA source not found at {ultra_root}. Run thinh/scripts/setup_ultra.ps1."
        )
    sys.path.insert(0, str(ultra_root))
    from ultra import layers, models, tasks  # type: ignore

    # The official code documents this materialized PyG path for cases where
    # the optional rspmm extension is not used. It computes the same DistMult
    # messages and sum aggregation without compiling CUDA/C++ on Windows.
    def portable_propagate(self, edge_index, size=None, **kwargs):
        return MessagePassing.propagate(self, edge_index, size=size, **kwargs)

    layers.GeneralizedRelationalConv.propagate = portable_propagate
    return models, tasks


def _build_graph(graph_dir: Path, tasks, device: torch.device, *, use_all_known: bool):
    triples = pd.read_csv(graph_dir / "triples.csv")
    entities = sorted(set(triples["head"]).union(triples["tail"]))
    relations = sorted(set(triples["relation"]))
    entity_to_id = {entity: index for index, entity in enumerate(entities)}
    relation_to_id = {relation: index for index, relation in enumerate(relations)}
    train = triples if use_all_known else triples[triples["split"] == "train"]
    head = torch.as_tensor([entity_to_id[value] for value in train["head"]], dtype=torch.long)
    tail = torch.as_tensor([entity_to_id[value] for value in train["tail"]], dtype=torch.long)
    relation = torch.as_tensor([relation_to_id[value] for value in train["relation"]], dtype=torch.long)
    edge_index = torch.stack([torch.cat([head, tail]), torch.cat([tail, head])])
    edge_type = torch.cat([relation, relation + len(relations)])
    data = Data(
        edge_index=edge_index,
        edge_type=edge_type,
        num_nodes=len(entities),
        num_relations=2 * len(relations),
    )
    data = tasks.build_relation_graph(data)
    return data.to(device), entity_to_id, relation_to_id


class UltraScorer(Scorer):
    def __init__(self, model, data, entity_to_id, relation_to_id, device, batch_size=64):
        self.model = model
        self.data = data
        self.entity_to_id = entity_to_id
        self.relation_to_id = relation_to_id
        self.device = device
        self.batch_size = batch_size

    def score_tails(self, head_id: int, relation_id: int) -> np.ndarray:
        candidates = torch.arange(len(self.entity_to_id), device=self.device)
        batch = torch.stack(
            [
                torch.full_like(candidates, head_id),
                candidates,
                torch.full_like(candidates, relation_id),
            ],
            dim=-1,
        ).unsqueeze(0)
        with torch.inference_mode():
            return self.model(self.data, batch).squeeze(0).cpu().numpy()

    def score_heads(self, relation_id: int, tail_id: int) -> np.ndarray:
        candidates = torch.arange(len(self.entity_to_id), device=self.device)
        batch = torch.stack(
            [
                candidates,
                torch.full_like(candidates, tail_id),
                torch.full_like(candidates, relation_id),
            ],
            dim=-1,
        ).unsqueeze(0)
        with torch.inference_mode():
            return self.model(self.data, batch).squeeze(0).cpu().numpy()

    def score_triples(self, triples: np.ndarray) -> np.ndarray:
        scores = []
        for start in range(0, len(triples), self.batch_size):
            # Shared scorer input is (head, relation, tail); official ULTRA
            # batches are (head, tail, relation).
            hrt = triples[start : start + self.batch_size]
            ultra_order = hrt[:, [0, 2, 1]]
            batch = torch.as_tensor(
                ultra_order, dtype=torch.long, device=self.device
            ).unsqueeze(1)
            with torch.inference_mode():
                scores.append(self.model(self.data, batch).squeeze(1).cpu().numpy())
        return np.concatenate(scores)


def run_ultra(
    graph_dir: Path,
    output_dir: Path,
    *,
    ultra_root: Path | None = None,
    checkpoint: Path | None = None,
    device: str = "auto",
    batch_size: int = 64,
) -> dict:
    """Run deterministic official ULTRA-4g zero-shot inference on the graph."""

    ensure_local_cache_environment()
    ultra_root = ultra_root or (CACHE_DIR / "ULTRA")
    checkpoint = checkpoint or (ultra_root / "ckpts" / CHECKPOINT_NAME)
    models, tasks = _load_official_ultra(ultra_root)
    resolved_device = torch.device(
        "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    )
    evaluation_data, entity_to_id, relation_to_id = _build_graph(
        graph_dir, tasks, resolved_device, use_all_known=False
    )
    model = models.Ultra(copy.deepcopy(RELATION_CONFIG), copy.deepcopy(ENTITY_CONFIG))
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model = model.to(resolved_device).eval()
    scorer = UltraScorer(
        model, evaluation_data, entity_to_id, relation_to_id, resolved_device, batch_size=batch_size
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = evaluate_filtered(
        scorer,
        graph_dir,
        split="test",
        model_name="ULTRA-4g zero-shot",
        protocol="pretrained checkpoint; train graph only; full-entity filtered head+tail ranking",
    )
    evaluation.ranks.to_csv(output_dir / "test_ranks.csv", index=False)
    discovery_data, _, _ = _build_graph(
        graph_dir, tasks, resolved_device, use_all_known=True
    )
    discovery_scorer = UltraScorer(
        model, discovery_data, entity_to_id, relation_to_id, resolved_device, batch_size=batch_size
    )
    candidates = score_candidates(discovery_scorer, enumerate_candidates(graph_dir))
    candidates.to_csv(output_dir / "candidate_scores.csv", index=False)
    graph_manifest = json.loads((graph_dir / "manifest.json").read_text(encoding="utf-8"))
    metadata = {
        **evaluation.metrics,
        "implementation": "DeepGraphLearning/ULTRA official PyG repository",
        "repository": "https://github.com/DeepGraphLearning/ULTRA",
        "commit": ULTRA_COMMIT,
        "checkpoint": CHECKPOINT_NAME,
        "checkpoint_sha256": _sha256(checkpoint),
        "inference_regime": "zero-shot (no biomedical fine-tuning)",
        "message_passing": "official portable materialized PyG path (no optional rspmm extension)",
        "graph_sha256": graph_manifest["sha256_triples_csv"],
        "candidate_scoring_regime": "zero-shot inference over all 259 known triples after evaluation",
        "device": str(resolved_device),
        "candidate_count": len(candidates),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
