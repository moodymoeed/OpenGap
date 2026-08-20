"""Stable project paths used by all command-line entry points."""

from __future__ import annotations

from pathlib import Path


MODULE_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = MODULE_ROOT.parent
SHARED_CORPUS = REPOSITORY_ROOT / "data" / "alzheimer_pubmed.csv"
RAW_DIR = MODULE_ROOT / "data" / "raw"
PROCESSED_DIR = MODULE_ROOT / "data" / "processed"
RESULTS_DIR = MODULE_ROOT / "results"
CACHE_DIR = REPOSITORY_ROOT / ".cache"


def ensure_local_cache_environment() -> None:
    """Keep third-party caches inside the writable, ignored repository cache."""

    import os

    os.environ.setdefault("PYSTOW_HOME", str(CACHE_DIR / "pystow"))
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(CACHE_DIR / "torch_extensions"))

