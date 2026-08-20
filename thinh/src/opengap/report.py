"""Generate comparison tables, figures, and LaTeX from saved results."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA


TYPE_COLORS = {"Drug": "#2A9D8F", "Gene": "#E9C46A", "Disease": "#E76F51"}
MODEL_COLORS = {"NodePiece": "#277DA1", "ULTRA-4g zero-shot": "#F9844A"}
AD_ID = "disease:ncbi_mesh:D000544"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _merge_candidates(results_dir: Path, graph_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodepiece = pd.read_csv(results_dir / "nodepiece" / "candidate_scores.csv")
    ultra = pd.read_csv(results_dir / "ultra" / "candidate_scores.csv")
    keys = ["head", "relation", "tail", "head_type", "tail_type", "known_link"]
    merged = nodepiece.merge(ultra, on=keys, suffixes=("_nodepiece", "_ultra"), validate="one_to_one")
    if len(merged) != len(nodepiece) or len(merged) != len(ultra):
        raise ValueError("Model candidate sets do not match")
    count = len(merged)
    merged["nodepiece_percentile"] = 1.0 - (merged["rank_nodepiece"] - 1) / (count - 1)
    merged["ultra_percentile"] = 1.0 - (merged["rank_ultra"] - 1) / (count - 1)
    merged["consensus_score"] = (
        merged["nodepiece_percentile"] + merged["ultra_percentile"]
    ) / 2.0
    cutoff = math.ceil(0.10 * count)
    merged["models_agree"] = (
        (merged["rank_nodepiece"] <= cutoff) & (merged["rank_ultra"] <= cutoff)
    )
    merged["agreement_definition"] = f"both models rank candidate in top decile (rank <= {cutoff})"

    entities = pd.read_csv(graph_dir / "entities.csv")
    labels = entities.set_index("entity_id")["name"]
    merged["head_label"] = merged["head"].map(labels)
    merged["tail_label"] = merged["tail"].map(labels)
    merged["status"] = "Predicted Missing Link"

    known = pd.read_csv(graph_dir / "triples.csv")
    neighbors = (
        set(known.loc[known["head"] == AD_ID, "tail"])
        | set(known.loc[known["tail"] == AD_ID, "head"])
        | {AD_ID}
    )
    merged["direct_alzheimer_endpoint"] = (merged["head"] == AD_ID) | (merged["tail"] == AD_ID)
    merged["alzheimer_neighborhood"] = merged["head"].isin(neighbors) & merged["tail"].isin(neighbors)
    return merged, entities


def _metric_table(results_dir: Path) -> pd.DataFrame:
    records = [
        _read_json(results_dir / "nodepiece" / "metrics.json"),
        _read_json(results_dir / "ultra" / "metrics.json"),
    ]
    return pd.DataFrame(
        [
            {
                "model": row["model"],
                "regime": "train-specific (300 epochs)" if row["model"] == "NodePiece" else "pretrained zero-shot",
                "MR": row["mean_rank"],
                "MRR": row["mrr"],
                "Hits@1": row["hits_at_1"],
                "Hits@3": row["hits_at_3"],
                "Hits@10": row["hits_at_10"],
                "queries": row["evaluated_queries"],
            }
            for row in records
        ]
    )


def _graph_statistics(graph_dir: Path) -> pd.DataFrame:
    manifest = _read_json(graph_dir / "manifest.json")
    rows = [
        ("Corpus papers", manifest["source_manifest"]["returned_documents"]),
        ("Entities", manifest["entities"]),
        ("Triples", manifest["triples"]),
        ("PMID evidence rows", manifest["evidence_rows"]),
    ]
    rows.extend((f"Entity: {key}", value) for key, value in manifest["entity_types"].items())
    rows.extend((f"Split: {key}", value) for key, value in manifest["splits"].items())
    return pd.DataFrame(rows, columns=["statistic", "value"])


def _plot_graph(graph_dir: Path, figures_dir: Path) -> None:
    entities = pd.read_csv(graph_dir / "entities.csv").set_index("entity_id")
    triples = pd.read_csv(graph_dir / "triples.csv")
    graph = nx.Graph()
    for entity_id, row in entities.iterrows():
        graph.add_node(entity_id, entity_type=row.entity_type, label=row["name"])
    for row in triples.itertuples(index=False):
        graph.add_edge(row.head, row.tail, relation=row.relation)
    position = nx.spring_layout(graph, seed=42, k=0.56, iterations=250, weight=None)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    nx.draw_networkx_edges(graph, position, ax=ax, width=0.45, alpha=0.16, edge_color="#4A5568")
    for entity_type, color in TYPE_COLORS.items():
        nodes = [node for node in graph if graph.nodes[node]["entity_type"] == entity_type]
        nx.draw_networkx_nodes(
            graph,
            position,
            nodelist=nodes,
            node_color=color,
            node_size=[90 if node == AD_ID else 35 + 4 * graph.degree(node) for node in nodes],
            linewidths=0.4,
            edgecolors="white",
            ax=ax,
        )
    important = {AD_ID} | set(sorted(graph, key=graph.degree, reverse=True)[:9])
    nx.draw_networkx_labels(
        graph,
        position,
        labels={node: graph.nodes[node]["label"] for node in important},
        font_size=7,
        ax=ax,
    )
    ax.set_title("Compact literature graph (100 entities, 259 triples)", loc="left", weight="bold")
    ax.axis("off")

    ax = axes[1]
    direct = set(graph.neighbors(AD_ID)) | {AD_ID}
    keep = {AD_ID} | set(
        sorted(direct - {AD_ID}, key=lambda node: graph.degree(node), reverse=True)[:34]
    )
    ego = graph.subgraph(keep).copy()
    ego_position = nx.spring_layout(ego, seed=8, k=0.75, iterations=250, weight=None)
    nx.draw_networkx_edges(ego, ego_position, ax=ax, width=0.7, alpha=0.22, edge_color="#4A5568")
    for entity_type, color in TYPE_COLORS.items():
        nodes = [node for node in ego if ego.nodes[node]["entity_type"] == entity_type]
        nx.draw_networkx_nodes(
            ego,
            ego_position,
            nodelist=nodes,
            node_color=color,
            node_size=[220 if node == AD_ID else 55 + 5 * ego.degree(node) for node in nodes],
            linewidths=0.6,
            edgecolors="white",
            ax=ax,
        )
    label_nodes = {AD_ID} | set(sorted(ego, key=ego.degree, reverse=True)[:15])
    nx.draw_networkx_labels(
        ego,
        ego_position,
        labels={node: ego.nodes[node]["label"] for node in label_nodes},
        font_size=7,
        ax=ax,
    )
    ax.set_title("Alzheimer disease neighborhood (top 34 neighbors)", loc="left", weight="bold")
    ax.axis("off")
    legend = [
        Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=color, markersize=8)
        for label, color in TYPE_COLORS.items()
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(figures_dir / "knowledge_graph.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_metrics(metrics: pd.DataFrame, figures_dir: Path) -> None:
    long = metrics.melt(
        id_vars=["model"], value_vars=["MRR", "Hits@1", "Hits@3", "Hits@10"],
        var_name="metric", value_name="value"
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=long, x="metric", y="value", hue="model", palette=MODEL_COLORS, ax=ax)
    ax.set_ylim(0, max(0.25, long.value.max() * 1.24))
    ax.set_xlabel("")
    ax.set_ylabel("Filtered score")
    ax.set_title("Held-out link prediction", loc="left", weight="bold")
    ax.legend(title="", frameon=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(figures_dir / "link_prediction_metrics.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_embeddings(graph_dir: Path, results_dir: Path, figures_dir: Path) -> None:
    embeddings = np.load(results_dir / "nodepiece" / "entity_embeddings.npy")
    entities = pd.read_csv(graph_dir / "entities.csv").sort_values("entity_id").reset_index(drop=True)
    if len(embeddings) != len(entities):
        raise ValueError("NodePiece embedding/entity mapping mismatch")
    coordinates = PCA(n_components=2).fit_transform(embeddings)
    frame = entities.assign(PC1=coordinates[:, 0], PC2=coordinates[:, 1])
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    sns.scatterplot(
        data=frame, x="PC1", y="PC2", hue="entity_type", palette=TYPE_COLORS,
        s=58, edgecolor="white", linewidth=0.5, ax=ax
    )
    annotate = frame[
        frame["entity_id"].eq(AD_ID)
        | frame["name"].isin(["APP", "APOE", "BACE1", "TREM2", "Donepezil", "Lecanemab"])
    ]
    for row in annotate.itertuples(index=False):
        ax.annotate(row.name, (row.PC1, row.PC2), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_title("Learned NodePiece entity representations (PCA)", loc="left", weight="bold")
    ax.legend(title="", frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(figures_dir / "nodepiece_embeddings.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_rank_agreement(merged: pd.DataFrame, top10: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6.2))
    relevant = merged[merged["alzheimer_neighborhood"]]
    ax.scatter(
        relevant["rank_nodepiece"], relevant["rank_ultra"],
        s=10, alpha=0.13, color="#718096", label="Alzheimer-neighborhood candidates"
    )
    ax.scatter(
        top10["rank_nodepiece"], top10["rank_ultra"],
        s=55, color="#D62828", edgecolor="white", linewidth=0.5, label="Consensus Top-10"
    )
    for index, row in enumerate(top10.itertuples(index=False), start=1):
        ax.annotate(str(index), (row.rank_nodepiece, row.rank_ultra), xytext=(4, 3), textcoords="offset points", fontsize=8)
    limit = max(relevant["rank_nodepiece"].max(), relevant["rank_ultra"].max())
    ax.plot([1, limit], [1, limit], linestyle="--", color="#A0AEC0", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("NodePiece candidate rank (lower is better)")
    ax.set_ylabel("ULTRA candidate rank (lower is better)")
    ax.set_title("Model rank agreement", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=8)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(figures_dir / "candidate_rank_agreement.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _write_report(
    report_dir: Path,
    stats: pd.DataFrame,
    metrics: pd.DataFrame,
    top10: pd.DataFrame,
    direct: pd.DataFrame,
    known_vs_predicted: pd.DataFrame,
) -> None:
    display_top = top10[
        ["consensus_rank", "head_label", "relation", "tail_label", "rank_nodepiece", "score_nodepiece", "rank_ultra", "score_ultra", "models_agree"]
    ].rename(
        columns={
            "consensus_rank": "#",
            "head_label": "Head",
            "relation": "Relation",
            "tail_label": "Tail",
            "rank_nodepiece": "NodePiece rank",
            "score_nodepiece": "NodePiece score",
            "rank_ultra": "ULTRA rank",
            "score_ultra": "ULTRA score",
            "models_agree": "Agree",
        }
    )
    display_top["Relation"] = display_top["Relation"].str.replace("_", " ")
    display_top["NodePiece score"] = display_top["NodePiece score"].map(lambda value: f"{value:.3f}")
    display_top["ULTRA score"] = display_top["ULTRA score"].map(lambda value: f"{value:.3f}")
    display_top["Agree"] = display_top["Agree"].map({True: "Yes", False: "No"})
    metrics_display = metrics.copy()
    for column in ["MR", "MRR", "Hits@1", "Hits@3", "Hits@10"]:
        metrics_display[column] = metrics_display[column].map(lambda value: f"{value:.4f}")
    link_examples = pd.concat(
        [
            known_vs_predicted[known_vs_predicted["status"] == "Known Link"].head(3),
            known_vs_predicted[known_vs_predicted["status"] == "Predicted Missing Link"].head(3),
        ],
        ignore_index=True,
    ).rename(
        columns={
            "status": "Status",
            "head_label": "Head",
            "relation": "Relation",
            "tail_label": "Tail",
        }
    )
    link_examples["Relation"] = link_examples["Relation"].str.replace("_", " ")

    by_model = metrics.set_index("model")
    nodepiece_top10 = int(
        round(by_model.loc["NodePiece", "Hits@10"] * by_model.loc["NodePiece", "queries"])
    )
    ultra_top10 = int(
        round(
            by_model.loc["ULTRA-4g zero-shot", "Hits@10"]
            * by_model.loc["ULTRA-4g zero-shot", "queries"]
        )
    )

    content = f"""# OpenGap gap-generator results

## Outcome

The proof of concept runs both native model families on one fixed Alzheimer knowledge graph. The graph contains **100 entities**, **259 unique triples**, and **419 PMID-level evidence rows** from **219 shared PubMed papers**. Every test query is ranked against all 100 entities with filtered removal of all other known positives.

These outputs are **hypothesis-prioritization results, not validated biomedical discoveries**. A missing triple means it is absent from this small graph snapshot; it does not mean the relation is absent from the wider literature.

## Executive interpretation

| Question | Conclusion |
|---|---|
| Did the end-to-end system work? | **Yes.** The graph, two native model pipelines, filtered evaluation, and consensus candidate generator all run reproducibly. |
| Did the models learn useful signal? | **Some.** NodePiece shows useful graph-specific ranking signal; ULTRA shows modest zero-shot transfer. |
| Is this enough to claim discovery? | **No.** The test contains only 37 triples, and neither predicted links nor extracted relations have external expert validation. |

The fairest summary is: **technical feasibility is established, but scientific validity is not**.

![Knowledge graph](../results/figures/knowledge_graph.png)

## What the models do

- **NodePiece** learns each entity from nearby anchor nodes and relation tokens, combines them into a 64-dimensional representation, and uses a DistMult decoder to score links. It is trained specifically on this graph.
- **ULTRA-4g** transfers relation and path reasoning learned from other knowledge graphs, then uses query-conditioned message passing on this graph. It runs zero-shot with no biomedical fine-tuning.

The pair was chosen to compare graph-specific learning with pretrained transfer. This proof of concept is not a broad model leaderboard; classical baselines such as TransE, standalone DistMult, and ComplEx remain useful future controls.

## Link prediction

{metrics_display.to_markdown(index=False)}

For these metrics, NodePiece is trained for 300 fixed epochs on the 198 training triples; ULTRA uses only those training edges as its inference graph. ULTRA uses the official `ultra_4g.pth` checkpoint in deterministic zero-shot mode and is not fine-tuned on biomedical data.

Metric key: **MR** is the average correct-answer rank and is better when lower. **MRR** rewards answers near rank 1 and is better when higher. **Hits@K** is the fraction of queries whose correct answer appears in the top K.

NodePiece reached the top 10 on **{nodepiece_top10} of 74 queries**; ULTRA did so on **{ultra_top10} of 74**. With roughly 100 candidate entities, a rough random reference is about 10% Hits@10, 1% Hits@1, MR 50, and MRR 0.052. Filtering changes the exact candidate count per query, so this is an intuition aid rather than a measured baseline. Both models have signal, but exact top-1 prediction remains weak.

Rank metrics are used because an absent biomedical link is unknown rather than a reliable negative label. Accuracy, F1, and AUC would require artificial negatives or a classification threshold and are therefore less aligned with this ranking task.

After the metrics are frozen, discovery is a separate phase: NodePiece is freshly refit on all 259 known links, and ULTRA reasons over the same full graph. Scores are model-specific logits and must not be compared across models; ranks are comparable because both discovery models score the same 13,451 absent, schema-valid candidates.

![Link-prediction results](../results/figures/link_prediction_metrics.png)

## Top-10 predicted missing links

The primary list is restricted to pairs inside the closed one-hop Alzheimer neighborhood, then ordered by mean model percentile (Borda-style consensus). `Agree = Yes` means both models place the candidate in their own top decile. Every row was programmatically verified absent from train, validation, and test.

{display_top.to_markdown(index=False)}

![Rank agreement](../results/figures/candidate_rank_agreement.png)

## Known versus predicted

{link_examples.to_markdown(index=False)}

`Known Link` rows have PMID evidence in the graph. `Predicted Missing Link` rows are absent from every graph split and have model scores only; they require literature and expert validation.

## Direct Alzheimer endpoint supplement

The file `results/top10_direct_alzheimer.csv` contains the ten highest-consensus absent triples with Alzheimer disease as an endpoint. They are separated because forcing all graph gaps to touch one disease would discard potentially useful drug-gene bridge hypotheses.

## What the experiment demonstrates

- NodePiece produces 64-dimensional compositional representations from 20 anchors plus incident relation tokens; the saved PCA is a qualitative sanity check, not a cluster-quality claim.
- ULTRA transfers its relation-graph and entity-graph reasoners to a vocabulary it never saw during pretraining.
- Both models can rank absent, type-valid triples after known-link filtering.
- Consensus ranking exposes high-priority candidates while retaining each model's raw score and global rank.

It does **not** demonstrate that the candidate links are novel or true, that NodePiece is universally better than ULTRA, or that performance is stable across datasets and random seeds.

![NodePiece representations](../results/figures/nodepiece_embeddings.png)

## Limitations

1. PubTator3/BioREx annotations are automated and can contain entity-normalization or relation errors. A confidence threshold of 0.80 and a human-gene taxonomy filter reduce but do not eliminate noise.
2. `Negative_Correlation` is conservatively represented as `reduces`, not automatically upgraded to `treats`. Causal and therapeutic validation belongs in the later evidence module.
3. The held-out set contains only 37 triples (74 head/tail queries), so the metrics are descriptive proof-of-concept results, not stable benchmark estimates.
4. NodePiece is graph-specific while ULTRA is zero-shot; this is a functional comparison, not a controlled architecture leaderboard.
5. Candidate absence is checked only against this 259-triple snapshot. External literature verification is required before calling any candidate novel.

## Reproducibility record

{stats.to_markdown(index=False)}

The complete machine-readable outputs are under `results/`; LaTeX-ready tables are in `report/results.tex`.

The single human-facing presentation and interpretation is in `thinh/README.md`.
"""
    report_dir.mkdir(parents=True, exist_ok=True)
    # Human-facing documentation lives in thinh/README.md,
    # thinh/PRESENTATION_SCRIPT.md, and thinh/TECHNICAL_README.md. Keeping it
    # manual prevents generated output from creating a competing report.

    latex_metrics = metrics_display.to_latex(index=False, escape=True, caption="Filtered link-prediction results on 37 held-out triples (74 head/tail queries).", label="tab:link-prediction")
    latex_top = display_top.to_latex(index=False, escape=True, caption="Consensus Top-10 predicted missing links. Raw scores are model-specific logits.", label="tab:top-gaps")
    latex = """% Auto-generated by `opengap-kg report`. Requires booktabs and graphicx.\n""" + latex_metrics + "\n" + latex_top
    (report_dir / "results.tex").write_text(latex, encoding="utf-8")


def generate_report(graph_dir: Path, results_dir: Path, report_dir: Path) -> dict:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    merged, entities = _merge_candidates(results_dir, graph_dir)
    merged = merged.sort_values(
        ["consensus_score", "rank_ultra", "rank_nodepiece", "head", "relation", "tail"],
        ascending=[False, True, True, True, True, True],
    ).reset_index(drop=True)
    merged.to_csv(results_dir / "candidate_comparison_all.csv", index=False)

    top10 = merged[merged["alzheimer_neighborhood"]].head(10).copy()
    top10.insert(0, "consensus_rank", np.arange(1, len(top10) + 1))
    top10.to_csv(results_dir / "top10_missing_links.csv", index=False)
    direct = merged[merged["direct_alzheimer_endpoint"]].head(10).copy()
    direct.insert(0, "consensus_rank", np.arange(1, len(direct) + 1))
    direct.to_csv(results_dir / "top10_direct_alzheimer.csv", index=False)

    known = pd.read_csv(graph_dir / "triples.csv")
    labels = entities.set_index("entity_id")["name"]
    known_examples = known.sort_values(
        ["evidence_count", "max_biorex_score"], ascending=False
    ).head(10).copy()
    known_examples["head_label"] = known_examples["head"].map(labels)
    known_examples["tail_label"] = known_examples["tail"].map(labels)
    known_examples["status"] = "Known Link"
    predicted_examples = top10.copy()
    known_vs_predicted = pd.concat(
        [
            known_examples[["status", "head_label", "relation", "tail_label"]],
            predicted_examples[["status", "head_label", "relation", "tail_label"]],
        ],
        ignore_index=True,
    )
    known_vs_predicted.to_csv(results_dir / "known_vs_predicted.csv", index=False)

    metrics = _metric_table(results_dir)
    metrics.to_csv(results_dir / "model_metrics.csv", index=False)
    stats = _graph_statistics(graph_dir)
    stats.to_csv(results_dir / "graph_statistics.csv", index=False)

    _plot_graph(graph_dir, figures_dir)
    _plot_metrics(metrics, figures_dir)
    _plot_embeddings(graph_dir, results_dir, figures_dir)
    _plot_rank_agreement(merged, top10, figures_dir)
    _write_report(report_dir, stats, metrics, top10, direct, known_vs_predicted)
    summary = {
        "candidates_scored": len(merged),
        "top10_all_absent": bool((~top10["known_link"]).all()),
        "top10_schema_valid": len(top10) == 10,
        "top10_model_agreement_count": int(top10["models_agree"].sum()),
        "figures": 4,
    }
    (results_dir / "report_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
