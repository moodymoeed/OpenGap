"""Download PubTator3 BioC annotations for the fixed shared PubMed corpus."""

from __future__ import annotations

import csv
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_TEMPLATE = (
    "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/"
    "publications/export/biocjson"
)
USER_AGENT = "OpenGap-PURE-Summer-2026/0.1 (research prototype)"


def read_pmids(corpus_path: Path) -> list[str]:
    """Read unique PMIDs in corpus order, accepting case-insensitive headers."""

    with corpus_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Corpus has no header: {corpus_path}")
        pmid_key = next((name for name in reader.fieldnames if name.lower() == "pmid"), None)
        if pmid_key is None:
            raise ValueError(f"Corpus has no PMID column: {reader.fieldnames}")
        pmids = [row[pmid_key].strip() for row in reader if row.get(pmid_key, "").strip()]
    return list(dict.fromkeys(pmids))


def batched(values: list[str], size: int) -> Iterable[list[str]]:
    if size <= 0:
        raise ValueError("batch size must be positive")
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _request_json(pmids: list[str], timeout: float, retries: int) -> dict:
    url = f"{API_TEMPLATE}?{urlencode({'pmids': ','.join(pmids)})}"
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed NCBI host
                return json.load(response)
        except Exception:
            if attempt >= retries:
                raise
            time.sleep(min(8.0, 2.0**attempt))
    raise AssertionError("unreachable")


def download_annotations(
    corpus_path: Path,
    output_path: Path,
    *,
    batch_size: int = 100,
    requests_per_second: float = 2.5,
    timeout: float = 90.0,
    retries: int = 3,
) -> dict:
    """Fetch, validate, and gzip the corpus annotations with a small manifest."""

    pmids = read_pmids(corpus_path)
    documents: list[dict] = []
    delay = 1.0 / requests_per_second
    for index, batch in enumerate(batched(pmids, batch_size)):
        if index:
            time.sleep(delay)
        payload = _request_json(batch, timeout=timeout, retries=retries)
        documents.extend(payload.get("PubTator3", []))

    returned = {str(document.get("pmid") or document.get("id", "").split("|")[0]) for document in documents}
    missing = [pmid for pmid in pmids if pmid not in returned]
    if missing:
        raise RuntimeError(f"PubTator3 omitted {len(missing)} PMIDs: {missing[:10]}")

    bundle = {
        "manifest": {
            "source": "NCBI PubTator3 BioC JSON export API",
            "api": API_TEMPLATE,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "corpus": str(corpus_path),
            "requested_pmids": len(pmids),
            "returned_documents": len(documents),
        },
        "documents": documents,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8") as handle:
        json.dump(bundle, handle, ensure_ascii=False, separators=(",", ":"))
    return bundle["manifest"]


def load_annotations(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)

