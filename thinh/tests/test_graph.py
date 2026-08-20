from pathlib import Path
import gzip
import json

import pandas as pd

from opengap.graph import RELATION_SIGNATURES, validate_graph


MODULE = Path(__file__).resolve().parents[1]
GRAPH = MODULE / "data" / "processed"


def test_frozen_graph_contract():
    assert validate_graph(GRAPH) == []
    entities = pd.read_csv(GRAPH / "entities.csv")
    triples = pd.read_csv(GRAPH / "triples.csv")
    evidence = pd.read_csv(GRAPH / "evidence.csv")
    assert len(entities) == 100
    assert 100 <= len(triples) <= 500
    assert len(evidence) >= len(triples)
    assert entities.entity_type.value_counts().to_dict() == {
        "Drug": 40,
        "Gene": 30,
        "Disease": 30,
    }
    assert set(triples["split"]) == {"train", "valid", "test"}


def test_all_selected_genes_are_human():
    entities = pd.read_csv(GRAPH / "entities.csv")
    genes = entities[entities["entity_type"] == "Gene"]
    with gzip.open(MODULE / "data" / "raw" / "ncbi_gene_taxonomy.json.gz", "rt", encoding="utf-8") as handle:
        taxonomy = json.load(handle)["records"]
    assert all(int(taxonomy[str(gene_id)]["taxid"]) == 9606 for gene_id in genes["normalized_id"])


def test_schema_signatures_are_declared():
    entities = pd.read_csv(GRAPH / "entities.csv").set_index("entity_id")
    triples = pd.read_csv(GRAPH / "triples.csv")
    for row in triples.itertuples(index=False):
        signature = (entities.at[row.head, "entity_type"], entities.at[row.tail, "entity_type"])
        assert signature in RELATION_SIGNATURES[row.relation]
