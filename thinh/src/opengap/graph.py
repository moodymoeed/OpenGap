"""Build a compact, typed, provenance-aware graph from PubTator3 relations."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd

from .gene import load_gene_taxonomy
from .pubtator import load_annotations


TYPE_MAP = {"Chemical": "Drug", "Gene": "Gene", "Disease": "Disease"}

# (source type, target type, BioREx label) -> (swap direction, graph label)
# Labels deliberately retain the meaning of PubTator3/BioREx. In particular,
# NEGATIVE_CORRELATION is not automatically promoted to the stronger claim TREAT.
RELATION_MAP: dict[tuple[str, str, str], tuple[bool, str]] = {
    ("Chemical", "Disease", "Negative_Correlation"): (False, "reduces"),
    ("Chemical", "Disease", "Positive_Correlation"): (False, "increases"),
    ("Chemical", "Disease", "Association"): (False, "associated_with"),
    ("Chemical", "Gene", "Negative_Correlation"): (False, "downregulates"),
    ("Chemical", "Gene", "Positive_Correlation"): (False, "upregulates"),
    ("Chemical", "Gene", "Association"): (False, "associated_with"),
    ("Chemical", "Gene", "Bind"): (False, "binds"),
    ("Disease", "Gene", "Association"): (True, "associated_with"),
    ("Disease", "Gene", "Positive_Correlation"): (True, "positively_correlated_with"),
    ("Disease", "Gene", "Negative_Correlation"): (True, "negatively_correlated_with"),
    ("Gene", "Gene", "Association"): (False, "associated_with"),
    ("Gene", "Gene", "Positive_Correlation"): (False, "positively_correlated_with"),
    ("Gene", "Gene", "Negative_Correlation"): (False, "negatively_correlated_with"),
}

RELATION_SIGNATURES: dict[str, set[tuple[str, str]]] = {
    "reduces": {("Drug", "Disease")},
    "increases": {("Drug", "Disease")},
    "downregulates": {("Drug", "Gene")},
    "upregulates": {("Drug", "Gene")},
    "binds": {("Drug", "Gene")},
    "associated_with": {
        ("Drug", "Disease"),
        ("Drug", "Gene"),
        ("Gene", "Disease"),
        ("Gene", "Gene"),
    },
    "positively_correlated_with": {("Gene", "Disease"), ("Gene", "Gene")},
    "negatively_correlated_with": {("Gene", "Disease"), ("Gene", "Gene")},
}


@dataclass(frozen=True)
class Entity:
    entity_id: str
    name: str
    entity_type: str
    database: str
    normalized_id: str


def _entity(role: dict) -> Entity:
    source_type = role["type"]
    entity_type = TYPE_MAP[source_type]
    normalized_id = str(role["normalized_id"])
    database = str(role.get("database") or "unknown")
    prefix = {"Drug": "drug", "Gene": "gene", "Disease": "disease"}[entity_type]
    entity_id = f"{prefix}:{database}:{normalized_id}"
    return Entity(
        entity_id=entity_id,
        name=str(role.get("name") or normalized_id).strip(),
        entity_type=entity_type,
        database=database,
        normalized_id=normalized_id,
    )


def _extract(bundle: dict, min_confidence: float) -> tuple[dict[str, Entity], list[dict]]:
    entities: dict[str, Entity] = {}
    evidence: list[dict] = []
    for document in bundle["documents"]:
        pmid = str(document.get("pmid") or document.get("id", "").split("|")[0])
        year = next(
            (
                passage.get("infons", {}).get("year")
                for passage in document.get("passages", [])
                if passage.get("infons", {}).get("year")
            ),
            "",
        )
        for item in document.get("relations", []):
            info = item.get("infons", {})
            left, right = info.get("role1", {}), info.get("role2", {})
            key = (left.get("type"), right.get("type"), info.get("type"))
            mapping = RELATION_MAP.get(key)
            score = float(info.get("score") or 0.0)
            if mapping is None or score < min_confidence:
                continue
            if not left.get("valid") or not right.get("valid"):
                continue
            swap, relation = mapping
            head, tail = (_entity(right), _entity(left)) if swap else (_entity(left), _entity(right))
            entities[head.entity_id] = head
            entities[tail.entity_id] = tail
            evidence.append(
                {
                    "head": head.entity_id,
                    "relation": relation,
                    "tail": tail.entity_id,
                    "pmid": pmid,
                    "year": str(year),
                    "biorex_relation": str(info.get("type")),
                    "biorex_score": score,
                }
            )
    return entities, evidence


def _aggregate(evidence: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in evidence:
        grouped[(row["head"], row["relation"], row["tail"])].append(row)
    triples = []
    for (head, relation, tail), rows in grouped.items():
        scores = [row["biorex_score"] for row in rows]
        triples.append(
            {
                "head": head,
                "relation": relation,
                "tail": tail,
                "evidence_count": len({row["pmid"] for row in rows}),
                "pmids": ";".join(sorted({row["pmid"] for row in rows}, key=int)),
                "years": ";".join(sorted({row["year"] for row in rows if row["year"]})),
                "max_biorex_score": max(scores),
                "mean_biorex_score": sum(scores) / len(scores),
                "source_relation": ";".join(sorted({row["biorex_relation"] for row in rows})),
            }
        )
    return triples


def _select_entities(
    entities: dict[str, Entity],
    triples: list[dict],
    max_entities: int,
    quotas: dict[str, int],
) -> set[str]:
    graph = nx.Graph()
    mention_count: Counter[str] = Counter()
    for row in triples:
        weight = 1.0 + math.log1p(row["evidence_count"])
        graph.add_edge(row["head"], row["tail"], weight=weight)
        mention_count[row["head"]] += row["evidence_count"]
        mention_count[row["tail"]] += row["evidence_count"]

    alzheimer = {
        entity_id
        for entity_id, entity in entities.items()
        if entity.entity_type == "Disease" and entity.normalized_id == "D000544"
    }
    adjacent = set().union(*(set(graph.neighbors(node)) for node in alzheimer if node in graph))
    score = {
        node: graph.degree(node, weight="weight")
        + 4.0 * (node in adjacent)
        + 20.0 * (node in alzheimer)
        + math.log1p(mention_count[node])
        for node in graph
    }

    selected: set[str] = set()
    for entity_type, quota in quotas.items():
        candidates = sorted(
            (node for node in graph if entities[node].entity_type == entity_type),
            key=lambda node: (-score[node], entities[node].name.casefold(), node),
        )
        selected.update(candidates[:quota])

    if len(selected) < max_entities:
        remainder = sorted(
            (node for node in graph if node not in selected),
            key=lambda node: (-score[node], entities[node].name.casefold(), node),
        )
        selected.update(remainder[: max_entities - len(selected)])
    if len(selected) > max_entities:
        removable = sorted(
            (node for node in selected if node not in alzheimer),
            key=lambda node: (score[node], entities[node].name.casefold(), node),
        )
        selected.difference_update(removable[: len(selected) - max_entities])
    return selected


def _split_triples(triples: list[dict], seed: int) -> list[dict]:
    """Relation-stratified split, repaired so all entities/relations occur in train."""

    rng = random.Random(seed)
    by_relation: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(triples):
        by_relation[row["relation"]].append(index)

    split = ["train"] * len(triples)
    for relation, indices in sorted(by_relation.items()):
        rng.shuffle(indices)
        n = len(indices)
        n_test = max(1, round(0.15 * n)) if n >= 7 else 0
        n_valid = max(1, round(0.10 * n)) if n >= 10 else 0
        if n - n_test - n_valid < 3:
            n_test = n_valid = 0
        for index in indices[:n_test]:
            split[index] = "test"
        for index in indices[n_test : n_test + n_valid]:
            split[index] = "valid"

    def training_coverage() -> tuple[set[str], set[str]]:
        train_rows = [row for row, part in zip(triples, split) if part == "train"]
        nodes = {value for row in train_rows for value in (row["head"], row["tail"])}
        relations = {row["relation"] for row in train_rows}
        return nodes, relations

    all_nodes = {value for row in triples for value in (row["head"], row["tail"])}
    all_relations = {row["relation"] for row in triples}
    while True:
        train_nodes, train_relations = training_coverage()
        missing_nodes = all_nodes - train_nodes
        missing_relations = all_relations - train_relations
        if not missing_nodes and not missing_relations:
            break
        candidates = [
            index
            for index, (row, part) in enumerate(zip(triples, split))
            if part != "train"
            and (
                row["head"] in missing_nodes
                or row["tail"] in missing_nodes
                or row["relation"] in missing_relations
            )
        ]
        if not candidates:
            raise RuntimeError("Could not repair train coverage")
        split[min(candidates)] = "train"

    for row, part in zip(triples, split):
        row["split"] = part
    return triples


def build_graph(
    annotation_path: Path,
    output_dir: Path,
    *,
    gene_taxonomy_path: Path | None = None,
    min_confidence: float = 0.80,
    max_entities: int = 100,
    seed: int = 42,
) -> dict:
    """Build and save the graph, evidence table, mappings, splits, and manifest."""

    bundle = load_annotations(annotation_path)
    entities, evidence = _extract(bundle, min_confidence=min_confidence)
    gene_manifest = None
    if gene_taxonomy_path is not None:
        taxonomy = load_gene_taxonomy(gene_taxonomy_path)
        gene_manifest = taxonomy["manifest"]
        human_gene_ids = {
            gene_id
            for gene_id, record in taxonomy["records"].items()
            if int(record.get("taxid") or -1) == 9606
        }
        non_human_entities = {
            entity_id
            for entity_id, entity in entities.items()
            if entity.entity_type == "Gene" and entity.normalized_id not in human_gene_ids
        }
        evidence = [
            row
            for row in evidence
            if row["head"] not in non_human_entities and row["tail"] not in non_human_entities
        ]
        entities = {
            entity_id: entity
            for entity_id, entity in entities.items()
            if entity_id not in non_human_entities
        }
    triples = _aggregate(evidence)
    quotas = {"Drug": 40, "Gene": 30, "Disease": 30}
    selected = _select_entities(entities, triples, max_entities=max_entities, quotas=quotas)
    triples = [row for row in triples if row["head"] in selected and row["tail"] in selected]
    evidence = [row for row in evidence if row["head"] in selected and row["tail"] in selected]

    # Remove isolated selected nodes after inducing the compact subgraph.
    used = {value for row in triples for value in (row["head"], row["tail"])}
    selected &= used
    triples = sorted(triples, key=lambda row: (row["relation"], row["head"], row["tail"]))
    triples = _split_triples(triples, seed=seed)

    if not (50 <= len(selected) <= 150):
        raise ValueError(f"Entity target violated: {len(selected)}")
    if not (100 <= len(triples) <= 500):
        raise ValueError(f"Triple target violated: {len(triples)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    entity_rows = [entities[entity_id].__dict__ for entity_id in sorted(selected)]
    entity_df = pd.DataFrame(entity_rows)
    triple_df = pd.DataFrame(triples)
    evidence_df = pd.DataFrame(evidence).sort_values(["head", "relation", "tail", "pmid"])
    entity_df.to_csv(output_dir / "entities.csv", index=False)
    triple_df.to_csv(output_dir / "triples.csv", index=False)
    evidence_df.to_csv(output_dir / "evidence.csv", index=False)

    label = dict(zip(entity_df["entity_id"], entity_df["name"]))
    for part in ("train", "valid", "test"):
        rows = triple_df[triple_df["split"] == part]
        rows[["head", "relation", "tail"]].to_csv(
            output_dir / f"{part}.tsv", sep="\t", header=False, index=False
        )
        rows.assign(
            head_label=rows["head"].map(label), tail_label=rows["tail"].map(label)
        )[["head_label", "relation", "tail_label"]].to_csv(
            output_dir / f"{part}_readable.tsv", sep="\t", header=False, index=False
        )

    digest = hashlib.sha256((output_dir / "triples.csv").read_bytes()).hexdigest()
    manifest = {
        "graph_name": "OpenGap Alzheimer PubTator3 POC",
        "source_manifest": bundle["manifest"],
        "gene_taxonomy_manifest": gene_manifest,
        "method": "BioREx relations, confidence threshold, degree/topicality compact subgraph",
        "min_biorex_confidence": min_confidence,
        "seed": seed,
        "sha256_triples_csv": digest,
        "entities": len(entity_df),
        "triples": len(triple_df),
        "evidence_rows": len(evidence_df),
        "entity_types": entity_df["entity_type"].value_counts().sort_index().to_dict(),
        "relations": triple_df["relation"].value_counts().sort_index().to_dict(),
        "splits": triple_df["split"].value_counts().reindex(["train", "valid", "test"], fill_value=0).to_dict(),
        "relation_signatures": {
            relation: sorted([list(pair) for pair in pairs])
            for relation, pairs in RELATION_SIGNATURES.items()
            if relation in set(triple_df["relation"])
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def validate_graph(output_dir: Path) -> list[str]:
    """Return validation errors; an empty list means all invariants hold."""

    errors: list[str] = []
    entities = pd.read_csv(output_dir / "entities.csv")
    triples = pd.read_csv(output_dir / "triples.csv")
    entity_types = dict(zip(entities.entity_id, entities.entity_type))
    keys = list(zip(triples["head"], triples["relation"], triples["tail"]))
    if len(keys) != len(set(keys)):
        errors.append("duplicate triples")
    if not set(triples["head"]).union(triples["tail"]) <= set(entities.entity_id):
        errors.append("triple references an unknown entity")
    if set(entities.entity_type) != {"Drug", "Gene", "Disease"}:
        errors.append("entity types are not exactly Drug/Gene/Disease")
    train = triples[triples["split"] == "train"]
    train_nodes = set(train["head"]).union(train["tail"])
    if train_nodes != set(entities.entity_id):
        errors.append("not every entity occurs in training")
    if set(train["relation"]) != set(triples["relation"]):
        errors.append("not every relation occurs in training")
    for row in triples.itertuples(index=False):
        signature = (entity_types[row.head], entity_types[row.tail])
        if signature not in RELATION_SIGNATURES[row.relation]:
            errors.append(f"invalid schema: {row.head},{row.relation},{row.tail}")
    split_sets = {
        part: set(zip(frame["head"], frame["relation"], frame["tail"]))
        for part, frame in triples.groupby("split")
    }
    parts = list(split_sets)
    for index, left in enumerate(parts):
        for right in parts[index + 1 :]:
            if split_sets[left] & split_sets[right]:
                errors.append(f"split overlap: {left}/{right}")
    return errors
