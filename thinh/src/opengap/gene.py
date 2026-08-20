"""Snapshot NCBI Gene organism metadata for normalized PubTator gene IDs."""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .pubtator import load_annotations


EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def gene_ids_from_annotations(annotation_path: Path) -> list[str]:
    bundle = load_annotations(annotation_path)
    identifiers = {
        str(annotation["infons"]["normalized_id"])
        for document in bundle["documents"]
        for passage in document.get("passages", [])
        for annotation in passage.get("annotations", [])
        if annotation.get("infons", {}).get("type") == "Gene"
        and annotation.get("infons", {}).get("valid")
        and annotation.get("infons", {}).get("normalized_id") is not None
    }
    return sorted(identifiers, key=int)


def download_gene_taxonomy(annotation_path: Path, output_path: Path) -> dict:
    identifiers = gene_ids_from_annotations(annotation_path)
    query = urlencode({"db": "gene", "id": ",".join(identifiers), "retmode": "json"})
    request = Request(
        f"{EUTILS}?{query}",
        headers={"User-Agent": "OpenGap-PURE-Summer-2026/0.1 (research prototype)"},
    )
    with urlopen(request, timeout=90) as response:  # noqa: S310 - fixed NCBI host
        payload = json.load(response)
    results = payload["result"]
    records = {
        gene_id: {
            "gene_id": gene_id,
            "symbol": results[gene_id].get("name"),
            "description": results[gene_id].get("description"),
            "taxid": results[gene_id].get("organism", {}).get("taxid"),
            "scientific_name": results[gene_id].get("organism", {}).get("scientificname"),
        }
        for gene_id in results.get("uids", [])
        if gene_id in results
    }
    if set(records) != set(identifiers):
        missing = sorted(set(identifiers) - set(records), key=int)
        raise RuntimeError(f"NCBI Gene omitted identifiers: {missing}")
    bundle = {
        "manifest": {
            "source": "NCBI Entrez Gene ESummary",
            "api": EUTILS,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "records": len(records),
        },
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8") as handle:
        json.dump(bundle, handle, ensure_ascii=False, separators=(",", ":"))
    return bundle["manifest"]


def load_gene_taxonomy(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)
