#!/usr/bin/env python3
"""
Step 1 — Build a provenance-preserving biomedical relation table from the
shared Alzheimer PubMed corpus using PubTator3 BioC JSON annotations.

Input:
    data/alzheimer_pubmed.csv
Required columns:
    pmid,title,abstract,year

Outputs:
    outputs/relations_all.csv
    outputs/relations_primary.csv
    outputs/extraction_qc.json
    data/raw_pubtator/batch_*.json

Design principles:
- Preserve PMID + publication year for every extracted relation.
- Preserve PubTator's raw relation and node order for auditability.
- Use normalized entity IDs when available.
- Restrict the PRIMARY graph to Chemical/Gene/Disease to align with the team PoC.
- Do not silently invent relations from co-occurrence.
- Cache API responses so the experiment is reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests

API_URL = (
    "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/"
    "publications/export/biocjson"
)

ALLOWED_ENTITY_TYPES = {"Chemical", "Gene", "Disease"}

# Keep the full BioREx/PubTator relation vocabulary in the raw table.
# The primary graph can later be narrowed using validation results.
OFFICIAL_RELATIONS = {
    "ASSOCIATE",
    "CAUSE",
    "COMPARE",
    "COTREAT",
    "DRUG_INTERACT",
    "INHIBIT",
    "INTERACT",
    "NEGATIVE_CORRELATE",
    "POSITIVE_CORRELATE",
    "PREVENT",
    "STIMULATE",
    "TREAT",
    # The current API also exposes CONVERT even though the tutorial table
    # and API vocabulary are not perfectly synchronized. We preserve it.
    "CONVERT",
}

RELATION_ALIASES = {
    "ASSOCIATION": "ASSOCIATE",
    "ASSOCIATE": "ASSOCIATE",
    "COMPARISON": "COMPARE",
    "COMPARE": "COMPARE",
    "COTREATMENT": "COTREAT",
    "COTREAT": "COTREAT",
    "CONVERSION": "CONVERT",
    "CONVERT": "CONVERT",
    "NEGATIVE_CORRELATION": "NEGATIVE_CORRELATE",
    "NEGATIVE_CORRELATE": "NEGATIVE_CORRELATE",
    "POSITIVE_CORRELATION": "POSITIVE_CORRELATE",
    "POSITIVE_CORRELATE": "POSITIVE_CORRELATE",
    "DRUG_INTERACTION": "DRUG_INTERACT",
    "DRUG_INTERACT": "DRUG_INTERACT",
}

TYPE_PRIORITY = {"Chemical": 0, "Gene": 1, "Disease": 2}


def norm_entity_type(value: Any) -> str:
    s = str(value or "").strip().lower()
    mapping = {
        "chemical": "Chemical",
        "chem": "Chemical",
        "drug": "Chemical",
        "gene": "Gene",
        "protein": "Gene",
        "disease": "Disease",
        "variant": "Variant",
        "species": "Species",
        "cellline": "CellLine",
        "cell_line": "CellLine",
        "cell line": "CellLine",
    }
    return mapping.get(s, str(value or "").strip())


def first_infon(infons: Dict[str, Any], keys: Iterable[str]) -> str:
    lower = {str(k).lower(): v for k, v in (infons or {}).items()}
    for key in keys:
        if key.lower() in lower and lower[key.lower()] not in (None, ""):
            return str(lower[key.lower()]).strip()
    return ""


def normalize_relation_type(value: Any) -> str:
    """
    Canonicalize PubTator/BioREx relation labels.

    PubTator's live export may use surface labels such as:
      Association
      Negative_Correlation
      Positive_Correlation

    while our stable graph vocabulary uses:
      ASSOCIATE
      NEGATIVE_CORRELATE
      POSITIVE_CORRELATE
    """
    s = str(value or "").strip()
    s = re.sub(r"[\s\-]+", "_", s).upper()
    return RELATION_ALIASES.get(s, s)


def normalize_identifier(value: Any) -> str:
    """
    PubTator may return a single normalized ID or multiple IDs.
    Preserve the full normalized string but normalize whitespace.
    """
    return re.sub(r"\s+", "", str(value or "").strip())


def temporal_split_label(year: int) -> str:
    if year <= 2021:
        return "train"
    if year == 2022:
        return "validation"
    return "test"


def canonical_entity_key(entity_type: str, entity_id: str, text: str) -> str:
    """
    Prefer ontology-normalized IDs. If an entity is not normalized, keep
    a deterministic text fallback but flag it in QC.
    """
    if entity_id:
        return f"{entity_type}:{entity_id}"
    normalized_text = re.sub(r"\s+", " ", text.strip().lower())
    return f"{entity_type}:TEXT:{normalized_text}"


def entity_from_pubtator_role(role: Dict[str, Any]) -> Dict[str, Any]:
    """
    PubTator3 relation exports place normalized entity arguments directly
    in relation.infons.role1 and relation.infons.role2.

    Example:
      role1 = {
          "identifier": "MESH:D000544",
          "type": "Disease",
          "normalized_id": "D000544",
          "name": "Alzheimer Disease",
          ...
      }

    The BioC relation.nodes field in current PubTator3 export can contain a
    single evidence/reference node and therefore MUST NOT be treated as the
    binary relation arguments.
    """
    role = role or {}
    entity_type = norm_entity_type(role.get("type") or role.get("biotype"))
    entity_id = normalize_identifier(
        role.get("normalized_id")
        or role.get("identifier")
        or role.get("accession")
        or ""
    )
    name = str(role.get("name") or "").strip()
    return {
        "entity_type": entity_type,
        "entity_id": entity_id,
        "text": name,
        "valid": bool(role.get("valid", True)),
        "database": str(role.get("database") or ""),
        "accession": str(role.get("accession") or ""),
        "raw": role,
    }


def iter_containers(doc: Dict[str, Any]):
    """Yield document, passages and sentences because BioC relations may occur at different levels."""
    yield doc
    for passage in doc.get("passages", []) or []:
        yield passage
        for sentence in passage.get("sentences", []) or []:
            yield sentence


def collect_annotations(doc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    lookup = {}
    for container in iter_containers(doc):
        for ann in container.get("annotations", []) or []:
            ann_id = str(ann.get("id", ""))
            infons = ann.get("infons", {}) or {}
            if not ann_id:
                continue
            entity_type = norm_entity_type(
                first_infon(infons, ["type", "biotype", "entity_type"])
            )
            entity_id = normalize_identifier(
                first_infon(
                    infons,
                    ["identifier", "id", "normalized_id", "database_id"],
                )
            )
            text = str(ann.get("text", "") or "").strip()
            lookup[ann_id] = {
                "annotation_id": ann_id,
                "entity_type": entity_type,
                "entity_id": entity_id,
                "text": text,
                "infons": infons,
            }
    return lookup


def collect_relations(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    relations = []
    for container in iter_containers(doc):
        for rel in container.get("relations", []) or []:
            relations.append(rel)
    return relations


def orient_primary(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Give the PRIMARY graph a deterministic schema orientation.

    CRITICAL: PubTator3/BioREx relation annotations should not be assumed to
    encode biological subject/object direction. We therefore DO NOT interpret
    role1 -> role2 as a causal direction.

    For TLogic storage we still need a stable head/tail ordering, so we use:
        Chemical -> Gene
        Chemical -> Disease
        Gene     -> Disease
    and lexical key order within the same entity type.

    This is a GRAPH-SCHEMA orientation, not a causal claim.
    Raw role1/role2 order is preserved in relations_all.csv.
    """
    r = dict(row)

    h_rank = TYPE_PRIORITY.get(r["head_type"], 99)
    t_rank = TYPE_PRIORITY.get(r["tail_type"], 99)

    if h_rank != t_rank:
        should_swap = h_rank > t_rank
    else:
        should_swap = r["head_key"] > r["tail_key"]

    if should_swap:
        for a, b in [
            ("head_key", "tail_key"),
            ("head_id", "tail_id"),
            ("head_name", "tail_name"),
            ("head_type", "tail_type"),
            ("head_database", "tail_database"),
            ("head_accession", "tail_accession"),
            ("head_valid", "tail_valid"),
        ]:
            r[a], r[b] = r[b], r[a]

    r["orientation_changed"] = bool(should_swap)
    r["orientation_policy"] = "canonical_entity_type_order_not_biological_direction"
    return r

def fetch_batch(pmids: List[str], out_path: Path, timeout: int = 60) -> Any:
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    params = {"pmids": ",".join(pmids)}
    response = requests.get(API_URL, params=params, timeout=timeout)
    response.raise_for_status()

    data = response.json()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def unwrap_documents(payload: Any) -> List[Dict[str, Any]]:
    """
    Normalize the BioC JSON response returned by PubTator3.

    PubTator3 has used more than one JSON envelope in practice, including:
      1) [doc, doc, ...]
      2) {"documents": [doc, ...]}
      3) {"PubTator3": [doc, ...]}
      4) {"PubTator3": {"documents": [doc, ...]}}
      5) a single {"id": ..., "passages": ...} document

    We accept these envelopes but do NOT alter the BioC document contents.
    """
    if isinstance(payload, list):
        docs: List[Dict[str, Any]] = []
        for item in payload:
            if isinstance(item, dict) and "id" in item and "passages" in item:
                docs.append(item)
            else:
                docs.extend(unwrap_documents(item))
        return docs

    if isinstance(payload, dict):
        if "documents" in payload:
            return unwrap_documents(payload.get("documents") or [])

        if "PubTator3" in payload:
            return unwrap_documents(payload.get("PubTator3"))

        if "id" in payload and "passages" in payload:
            return [payload]

        # Make future API-format changes easy to diagnose without printing
        # an enormous response into the terminal.
        top_keys = sorted(str(k) for k in payload.keys())
        raise ValueError(
            "Unsupported PubTator3 BioC JSON envelope. "
            f"Top-level keys were: {top_keys}. "
            "The raw response is already cached under data/raw_pubtator/; "
            "send me that file if this occurs."
        )

    raise ValueError(
        "Unsupported PubTator3 BioC JSON value: "
        f"{type(payload).__name__}"
    )


def parse_document(
    doc: Dict[str, Any],
    year_by_pmid: Dict[str, int],
    title_by_pmid: Dict[str, str],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    pmid = str(doc.get("id", "")).strip()
    rels = collect_relations(doc)

    rows = []
    stats = Counter()

    for rel in rels:
        infons = rel.get("infons", {}) or {}
        raw_relation = first_infon(infons, ["type", "relation", "relation_type"])
        relation = normalize_relation_type(raw_relation)
        role1_raw = infons.get("role1")
        role2_raw = infons.get("role2")

        stats["relations_seen"] += 1

        # Current PubTator3 BioC relation export embeds the binary arguments
        # in infons.role1 and infons.role2. relation.nodes may have only one
        # evidence/reference node, e.g. role="2,3".
        if isinstance(role1_raw, dict) and isinstance(role2_raw, dict):
            e1 = entity_from_pubtator_role(role1_raw)
            e2 = entity_from_pubtator_role(role2_raw)
            stats["relations_parsed_from_infons_roles"] += 1
        else:
            # Backward-compatible fallback for conventional BioC where two
            # relation.nodes point at annotation IDs.
            anns = collect_annotations(doc)
            nodes = rel.get("nodes", []) or []
            if len(nodes) != 2:
                stats["unresolved_relation_arguments"] += 1
                continue
            ref1 = str(nodes[0].get("refid", ""))
            ref2 = str(nodes[1].get("refid", ""))
            a1, a2 = anns.get(ref1), anns.get(ref2)
            if not a1 or not a2:
                stats["unresolved_relation_arguments"] += 1
                continue
            e1 = {
                "entity_type": a1["entity_type"], "entity_id": a1["entity_id"],
                "text": a1["text"], "valid": True, "database": "",
                "accession": "", "raw": a1["infons"],
            }
            e2 = {
                "entity_type": a2["entity_type"], "entity_id": a2["entity_id"],
                "text": a2["text"], "valid": True, "database": "",
                "accession": "", "raw": a2["infons"],
            }
            stats["relations_parsed_from_bioc_nodes"] += 1

        if not relation:
            stats["missing_relation_type"] += 1
            continue

        try:
            relation_score = float(infons.get("score"))
        except (TypeError, ValueError):
            relation_score = None

        row = {
            "pmid": pmid,
            "year": year_by_pmid.get(pmid),
            "split": temporal_split_label(year_by_pmid.get(pmid)),
            "paper_title": title_by_pmid.get(pmid, ""),
            "relation_id": str(rel.get("id", "")),
            "relation_raw": str(raw_relation or ""),
            "relation": relation,
            "relation_official_vocab": relation in OFFICIAL_RELATIONS,
            "relation_vocab_status": (
                "official_pubtator_api"
                if relation in OFFICIAL_RELATIONS
                else ("biorex_legacy" if relation == "BIND" else "unmapped")
            ),
            "relation_score": relation_score,

            # Raw argument order as returned by PubTator3:
            "head_name": e1["text"],
            "head_type": e1["entity_type"],
            "head_id": e1["entity_id"],
            "head_key": canonical_entity_key(e1["entity_type"], e1["entity_id"], e1["text"]),
            "head_valid": e1["valid"],
            "head_database": e1["database"],
            "head_accession": e1["accession"],

            "tail_name": e2["text"],
            "tail_type": e2["entity_type"],
            "tail_id": e2["entity_id"],
            "tail_key": canonical_entity_key(e2["entity_type"], e2["entity_id"], e2["text"]),
            "tail_valid": e2["valid"],
            "tail_database": e2["database"],
            "tail_accession": e2["accession"],

            "relation_nodes_json": json.dumps(rel.get("nodes", []) or [], ensure_ascii=False, sort_keys=True),
            "relation_infons_json": json.dumps(infons, ensure_ascii=False, sort_keys=True),
            "head_role_json": json.dumps(e1["raw"], ensure_ascii=False, sort_keys=True),
            "tail_role_json": json.dumps(e2["raw"], ensure_ascii=False, sort_keys=True),
        }
        rows.append(row)

        if not e1["entity_id"] or not e2["entity_id"]:
            stats["relations_with_unnormalized_entity"] += 1
        if not e1["valid"] or not e2["valid"]:
            stats["relations_with_invalid_entity_role"] += 1

    return rows, dict(stats)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/alzheimer_pubmed.csv")
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--cache-dir", default="data/raw_pubtator")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--sleep", type=float, default=0.40,
                    help="Pause between requests. PubTator asks clients to stay <=3 req/s.")
    ap.add_argument("--max-papers", type=int, default=0,
                    help="0 = all papers; useful for a quick first-N smoke test.")
    ap.add_argument("--sample-per-split", type=int, default=0,
                    help=(
                        "If >0, deterministically sample this many papers from "
                        "train<=2021, validation=2022, and test>=2023. "
                        "Useful for a temporally representative smoke test."
                    ))
    args = ap.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    input_sha256 = hashlib.sha256(input_path.read_bytes()).hexdigest()

    df = pd.read_csv(input_path)
    required = {"pmid", "title", "abstract", "year"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["pmid"] = df["pmid"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)

    if df["pmid"].duplicated().any():
        dupes = df.loc[df["pmid"].duplicated(keep=False), "pmid"].tolist()
        raise ValueError(f"Duplicate PMID(s) in input: {dupes[:10]}")

    if args.sample_per_split:
        groups = [
            df[df["year"] <= 2021],
            df[df["year"] == 2022],
            df[df["year"] >= 2023],
        ]
        sampled = []
        for g in groups:
            if len(g):
                sampled.append(
                    g.sort_values(["year", "pmid"])
                     .sample(n=min(args.sample_per_split, len(g)), random_state=42)
                )
        df = (
            pd.concat(sampled, ignore_index=True)
            .sort_values(["year", "pmid"])
            .reset_index(drop=True)
        )
    elif args.max_papers:
        df = df.head(args.max_papers).copy()

    year_by_pmid = dict(zip(df["pmid"], df["year"]))
    title_by_pmid = dict(zip(df["pmid"], df["title"].fillna("")))
    pmids = df["pmid"].tolist()

    all_rows: List[Dict[str, Any]] = []
    total_stats = Counter()
    returned_pmids = set()

    for batch_idx, start in enumerate(range(0, len(pmids), args.batch_size), 1):
        batch = pmids[start:start + args.batch_size]
        digest = hashlib.sha1(",".join(batch).encode("utf-8")).hexdigest()[:10]
        cache_file = cache_dir / f"batch_{batch_idx:03d}_{digest}.json"

        payload = fetch_batch(batch, cache_file)
        documents = unwrap_documents(payload)

        for doc in documents:
            pmid = str(doc.get("id", "")).strip()
            returned_pmids.add(pmid)
            rows, stats = parse_document(doc, year_by_pmid, title_by_pmid)
            all_rows.extend(rows)
            total_stats.update(stats)

        if start + args.batch_size < len(pmids):
            time.sleep(args.sleep)

    raw = pd.DataFrame(all_rows)

    # Always write a valid CSV, even if the API returns no relations.
    expected_cols = [
        "pmid", "year", "split", "paper_title", "relation_id", "relation_raw",
        "relation", "relation_official_vocab", "relation_vocab_status", "relation_score",
        "head_name", "head_type", "head_id", "head_key", "head_valid",
        "head_database", "head_accession",
        "tail_name", "tail_type", "tail_id", "tail_key", "tail_valid",
        "tail_database", "tail_accession",
        "relation_nodes_json", "relation_infons_json",
        "head_role_json", "tail_role_json",
    ]
    if raw.empty:
        raw = pd.DataFrame(columns=expected_cols)

    raw.to_csv(output_dir / "relations_all.csv", index=False)

    # Diagnostic counts BEFORE the strict primary filter. This prevents a
    # silent all-zero primary graph if a future API label/schema changes.
    prefilter_diagnostics = {}
    if not raw.empty:
        prefilter_diagnostics = {
            "entity_type_pass": int(
                (
                    raw["head_type"].isin(ALLOWED_ENTITY_TYPES)
                    & raw["tail_type"].isin(ALLOWED_ENTITY_TYPES)
                ).sum()
            ),
            "normalized_id_pass": int(
                (
                    raw["head_id"].fillna("").ne("")
                    & raw["tail_id"].fillna("").ne("")
                ).sum()
            ),
            "official_relation_label_count": int(
                raw["relation_official_vocab"].eq(True).sum()
            ),
            "valid_entity_roles_pass": int(
                (
                    raw["head_valid"].eq(True)
                    & raw["tail_valid"].eq(True)
                ).sum()
            ),
        }

    # PRIMARY graph: only Chemical/Gene/Disease, normalized IDs, known relation labels.
    # PRIMARY graph admission is based on entity/data integrity, not on a
    # brittle hard-coded relation vocabulary. PubTator's live export can expose
    # labels that differ from the current API vocabulary (e.g. BioREx-style BIND).
    # We preserve such relations and mark their vocabulary status for downstream QC.
    primary = raw[
        raw["head_type"].isin(ALLOWED_ENTITY_TYPES)
        & raw["tail_type"].isin(ALLOWED_ENTITY_TYPES)
        & raw["head_id"].fillna("").ne("")
        & raw["tail_id"].fillna("").ne("")
        & raw["head_valid"].eq(True)
        & raw["tail_valid"].eq(True)
    ].copy()

    if not primary.empty:
        oriented = [orient_primary(r) for r in primary.to_dict("records")]
        primary = pd.DataFrame(oriented)

        # Exact duplicate relation mentions within the same PMID are not useful as separate KG facts.
        primary = primary.drop_duplicates(
            subset=["pmid", "year", "head_key", "relation", "tail_key"]
        ).sort_values(["year", "pmid", "relation", "head_key", "tail_key"])
    else:
        primary["orientation_changed"] = pd.Series(dtype=bool)

    primary.to_csv(output_dir / "relations_primary.csv", index=False)

    papers_with_primary = set(primary["pmid"].astype(str)) if not primary.empty else set()
    missing_from_api = sorted(set(pmids) - returned_pmids)

    relation_counts = (
        primary["relation"].value_counts().to_dict() if not primary.empty else {}
    )
    pair_counts = (
        primary.groupby(["head_type", "tail_type"]).size()
        .sort_values(ascending=False)
        .rename("count")
        .reset_index()
        .to_dict("records")
        if not primary.empty else []
    )

    if not primary.empty:
        relation_by_split = (
            primary.groupby(["split", "relation"]).size()
            .rename("count").reset_index()
            .sort_values(["split", "count"], ascending=[True, False])
            .to_dict("records")
        )
        papers_with_rel_by_split = (
            primary.groupby("split")["pmid"].nunique().astype(int).to_dict()
        )
        unique_entities_by_split = {}
        for split_name, g in primary.groupby("split"):
            unique_entities_by_split[split_name] = int(
                len(set(g["head_key"]) | set(g["tail_key"]))
            )

        # Temporal recurrence: same typed triple appearing in multiple publication years.
        temporal_recurrence = (
            primary.groupby(["head_key", "relation", "tail_key"])["year"]
            .nunique()
            .rename("n_years")
            .reset_index()
        )
        recurring_triples = temporal_recurrence[
            temporal_recurrence["n_years"] >= 2
        ]
        n_unique_triples = int(len(temporal_recurrence))
        n_recurring_triples = int(len(recurring_triples))
        recurrence_pct = round(
            100.0 * n_recurring_triples / n_unique_triples, 2
        ) if n_unique_triples else 0.0

        score_bins = {
            "<0.60": int((primary["relation_score"] < 0.60).sum()),
            "0.60-0.79": int(((primary["relation_score"] >= 0.60) & (primary["relation_score"] < 0.80)).sum()),
            "0.80-0.89": int(((primary["relation_score"] >= 0.80) & (primary["relation_score"] < 0.90)).sum()),
            "0.90-0.97": int(((primary["relation_score"] >= 0.90) & (primary["relation_score"] < 0.98)).sum()),
            ">=0.98": int((primary["relation_score"] >= 0.98).sum()),
        }
    else:
        relation_by_split = []
        papers_with_rel_by_split = {}
        unique_entities_by_split = {}
        n_unique_triples = 0
        n_recurring_triples = 0
        recurrence_pct = 0.0
        score_bins = {}

    qc = {
        "input_sha256": input_sha256,
        "input_papers": int(len(df)),
        "input_unique_pmids": int(df["pmid"].nunique()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
        "split_counts": {
            "train_le_2021": int((df["year"] <= 2021).sum()),
            "validation_2022": int((df["year"] == 2022).sum()),
            "test_ge_2023": int((df["year"] >= 2023).sum()),
        },
        "api_documents_returned": int(len(returned_pmids)),
        "pmids_missing_from_api": missing_from_api,
        "raw_relations": int(len(raw)),
        "primary_relations": int(len(primary)),
        "papers_with_at_least_one_primary_relation": int(len(papers_with_primary)),
        "primary_relation_coverage_pct": (
            round(100.0 * len(papers_with_primary) / len(df), 2) if len(df) else 0.0
        ),
        "unique_primary_entities": int(
            len(set(primary["head_key"]) | set(primary["tail_key"]))
            if not primary.empty else 0
        ),
        "primary_relation_counts": relation_counts,
        "primary_entity_type_pair_counts": pair_counts,
        "primary_relation_counts_by_split": relation_by_split,
        "papers_with_primary_relations_by_split": papers_with_rel_by_split,
        "unique_primary_entities_by_split": unique_entities_by_split,
        "unique_typed_triples": n_unique_triples,
        "typed_triples_seen_in_2plus_years": n_recurring_triples,
        "typed_triple_temporal_recurrence_pct": recurrence_pct,
        "primary_relation_score_bins": score_bins,
        "prefilter_diagnostics": prefilter_diagnostics,
        "raw_relation_label_counts": (
            raw["relation"].value_counts().to_dict() if not raw.empty else {}
        ),
        "raw_relation_label_mapping": (
            raw[["relation_raw", "relation"]]
            .drop_duplicates()
            .sort_values(["relation_raw", "relation"])
            .to_dict("records")
            if not raw.empty else []
        ),
        "primary_relation_score_summary": (
            {
                "min": round(float(primary["relation_score"].min()), 4),
                "median": round(float(primary["relation_score"].median()), 4),
                "mean": round(float(primary["relation_score"].mean()), 4),
                "max": round(float(primary["relation_score"].max()), 4),
            }
            if not primary.empty and primary["relation_score"].notna().any()
            else {}
        ),
        "parser_stats": dict(total_stats),
        "quality_policy": {
            "primary_entity_types": sorted(ALLOWED_ENTITY_TYPES),
            "requires_normalized_entity_ids": True,
            "cooccurrence_is_not_treated_as_a_relation": True,
            "source_provenance_kept": ["pmid", "year", "paper_title"],
            "raw_role1_role2_order_kept_in_relations_all": True,
            "primary_orientation_is_schema_not_causal": True,
            "relation_score_preserved": True,
        },
    }

    with (output_dir / "extraction_qc.json").open("w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2, ensure_ascii=False)

    print(json.dumps(qc, indent=2, ensure_ascii=False))
    print(f"\nWrote: {output_dir / 'relations_all.csv'}")
    print(f"Wrote: {output_dir / 'relations_primary.csv'}")
    print(f"Wrote: {output_dir / 'extraction_qc.json'}")


if __name__ == "__main__":
    main()
