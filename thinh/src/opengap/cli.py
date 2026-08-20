"""Command-line interface for the reproducible proof-of-concept pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .graph import build_graph, validate_graph
from .gene import download_gene_taxonomy
from .paths import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, SHARED_CORPUS, ensure_local_cache_environment
from .pubtator import download_annotations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opengap-kg")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="download PubTator3 annotations")
    download.add_argument("--corpus", type=Path, default=SHARED_CORPUS)
    download.add_argument(
        "--output", type=Path, default=RAW_DIR / "pubtator3_bioc.json.gz"
    )
    download.add_argument("--batch-size", type=int, default=100)

    genes = subparsers.add_parser("download-genes", help="download NCBI Gene taxonomy metadata")
    genes.add_argument(
        "--annotations", type=Path, default=RAW_DIR / "pubtator3_bioc.json.gz"
    )
    genes.add_argument(
        "--output", type=Path, default=RAW_DIR / "ncbi_gene_taxonomy.json.gz"
    )

    build = subparsers.add_parser("build", help="build the compact knowledge graph")
    build.add_argument(
        "--annotations", type=Path, default=RAW_DIR / "pubtator3_bioc.json.gz"
    )
    build.add_argument("--output", type=Path, default=PROCESSED_DIR)
    build.add_argument(
        "--gene-taxonomy", type=Path, default=RAW_DIR / "ncbi_gene_taxonomy.json.gz"
    )
    build.add_argument("--min-confidence", type=float, default=0.80)
    build.add_argument("--max-entities", type=int, default=100)
    build.add_argument("--seed", type=int, default=42)

    validate = subparsers.add_parser("validate", help="validate graph invariants")
    validate.add_argument("--graph", type=Path, default=PROCESSED_DIR)

    nodepiece = subparsers.add_parser("nodepiece", help="train and evaluate native NodePiece")
    nodepiece.add_argument("--graph", type=Path, default=PROCESSED_DIR)
    nodepiece.add_argument("--output", type=Path, default=RESULTS_DIR / "nodepiece")
    nodepiece.add_argument("--epochs", type=int, default=300)
    nodepiece.add_argument("--device", default="auto")

    ultra = subparsers.add_parser("ultra", help="evaluate official pretrained ULTRA")
    ultra.add_argument("--graph", type=Path, default=PROCESSED_DIR)
    ultra.add_argument("--output", type=Path, default=RESULTS_DIR / "ultra")
    ultra.add_argument("--ultra-root", type=Path, default=None)
    ultra.add_argument("--checkpoint", type=Path, default=None)
    ultra.add_argument("--device", default="auto")
    ultra.add_argument("--batch-size", type=int, default=64)

    report = subparsers.add_parser("report", help="generate tables, figures, and LaTeX")
    report.add_argument("--graph", type=Path, default=PROCESSED_DIR)
    report.add_argument("--results", type=Path, default=RESULTS_DIR)
    report.add_argument("--report-dir", type=Path, default=RESULTS_DIR.parent / "report")
    return parser


def main(argv: list[str] | None = None) -> None:
    ensure_local_cache_environment()
    args = build_parser().parse_args(argv)
    if args.command == "download":
        manifest = download_annotations(
            corpus_path=args.corpus,
            output_path=args.output,
            batch_size=args.batch_size,
        )
        print(json.dumps(manifest, indent=2))
    elif args.command == "download-genes":
        manifest = download_gene_taxonomy(args.annotations, args.output)
        print(json.dumps(manifest, indent=2))
    elif args.command == "build":
        manifest = build_graph(
            annotation_path=args.annotations,
            output_dir=args.output,
            gene_taxonomy_path=args.gene_taxonomy,
            min_confidence=args.min_confidence,
            max_entities=args.max_entities,
            seed=args.seed,
        )
        print(json.dumps(manifest, indent=2))
    elif args.command == "validate":
        errors = validate_graph(args.graph)
        if errors:
            raise SystemExit("Graph validation failed:\n- " + "\n- ".join(errors))
        print("Graph validation passed.")
    elif args.command == "nodepiece":
        from .nodepiece import run_nodepiece

        metrics = run_nodepiece(args.graph, args.output, epochs=args.epochs, device=args.device)
        print(json.dumps(metrics, indent=2))
    elif args.command == "ultra":
        from .ultra import run_ultra

        metrics = run_ultra(
            args.graph,
            args.output,
            ultra_root=args.ultra_root,
            checkpoint=args.checkpoint,
            device=args.device,
            batch_size=args.batch_size,
        )
        print(json.dumps(metrics, indent=2))
    elif args.command == "report":
        from .report import generate_report

        summary = generate_report(args.graph, args.results, args.report_dir)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
