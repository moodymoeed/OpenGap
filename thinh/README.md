# OpenGap: Alzheimer knowledge-graph link prediction

This page is the concise presentation outline. For the complete implementation,
mathematics, candidate-generation logic, results, and report-writing material,
see [TECHNICAL_README.md](TECHNICAL_README.md).

For the separate 3–5 minute spoken version, see
[PRESENTATION_SCRIPT.md](PRESENTATION_SCRIPT.md).

## 1. Goal

**Turn Alzheimer literature into ranked research hypotheses.**

```text
219 PubMed papers -> entity/relation extraction -> knowledge graph
                   -> NodePiece + ULTRA -> ranked missing links
```

Predictions are candidates for later evidence review—not verified medical
facts.

## 2. Dataset and graph

| Dataset stage | Result |
|---|---:|
| PubMed corpus | 219 unique papers, 1985–2026 |
| Data completeness | No missing titles or abstracts |
| Extraction | PubTator3 entities + BioREx relations |
| Filtering | Confidence >= 0.80; human genes only |
| Entities | 40 Drug/Chemical, 30 Gene, 30 Disease |
| Known links | 259 triples across 8 relation types |
| Evidence | 419 PMID-level rows |
| Split | 198 train / 24 validation / 37 test |

![Full graph and Alzheimer neighborhood](results/figures/knowledge_graph.png)

Important label caution:

- `Drug` represents PubTator's broader `Chemical` category.
- `reduces` records an extracted negative relation—not necessarily treatment.

## 3. Models

| Model | Core idea | Experimental role |
|---|---|---|
| **NodePiece** | 5 nearby tokens from 20 anchors + 4 relation tokens; 64 dimensions; DistMult scoring | Trained for 300 epochs on this graph |
| **ULTRA-4g** | Pretrained relation/path reasoning through message passing | Official checkpoint; zero-shot; no biomedical fine-tuning |

**Why both?**

- NodePiece tests **graph-specific learning**.
- ULTRA tests **transfer to an unseen biomedical graph**.
- Their consensus provides two different structural views.

This is a feasibility study, not a complete model leaderboard. TransE,
DistMult, and ComplEx are future baselines.

## 4. Execution and evaluation

```text
Evaluation phase
198 training links -> hide 37 test links -> 74 head/tail queries
                   -> rank all 100 entities -> filtered metrics

Discovery phase
All 259 known links -> score 13,451 absent type-valid links
                    -> combine model rank percentiles -> consensus Top-10
```

```powershell
# Repository root; Python 3.10, PyTorch 2.5.1 + CUDA 12.4
.\thinh\scripts\setup_ultra.ps1       # first run only
.\thinh\scripts\run_pipeline.ps1     # build, validate, model, report, test
```

- Deterministic seed: **42**
- Recorded GPU: **RTX A2000, 8 GB**
- Full runtime: **about eight minutes**

## 5. Results

| Model | MR ↓ | MRR ↑ | Hits@1 ↑ | Hits@10 ↑ | Top-10 hits |
|---|---:|---:|---:|---:|---:|
| NodePiece | 35.18 | 0.0745 | 1.35% | **21.62%** | **16 / 74** |
| ULTRA-4g zero-shot | 43.82 | 0.0632 | 1.35% | **12.16%** | **9 / 74** |
| Rough random reference | about 50 | about 0.052 | about 1% | about 10% | about 7–8 / 74 |

- **MR:** average correct-answer rank; lower is better.
- **MRR:** rewards answers near rank 1; higher is better.
- **Hits@K:** fraction of answers appearing in the top K.

Rank metrics are used because an absent biomedical link is unknown—not a
reliable negative label for accuracy or F1.

![Held-out ranking results](results/figures/link_prediction_metrics.png)

### Example consensus candidates

| Rank | Predicted missing link | NodePiece rank | ULTRA rank |
|---:|---|---:|---:|
| 1 | aducanumab — downregulates — APOE | 66 | 47 |
| 2 | masitinib — downregulates — PTGS2 | 127 | 68 |
| 3 | Galantamine — downregulates — BCHE | 86 | 131 |

- Candidate universe: **13,451** absent, type-valid links
- Primary list: one-hop Alzheimer neighborhood
- Agreement: all primary Top-10 candidates are in both models' top 10%
- Meaning: **model hypotheses, not verified mechanisms or novelty claims**

## 6. Interpretation

| Conclusion level | Verdict |
|---|---|
| Pipeline implementation | **Successful** |
| NodePiece structural signal | **Useful but limited** |
| ULTRA zero-shot transfer | **Modest** |
| Biomedical discovery claim | **Not yet supported** |

Main limitations: only 37 test triples, weak top-one performance, automated
relation extraction, possible graph-hub bias, and no external candidate
validation.

## 7. Next steps

1. **Verify evidence:** external databases, literature search, expert review.
2. **Add controls:** random, frequency, DistMult, TransE, ComplEx.
3. **Strengthen evaluation:** repeated seeds, temporal split, uncertainty.
4. **Improve provenance:** document the original corpus query and selection.

## Key outputs

| Path | Purpose |
|---|---|
| `data/processed/triples.csv` | Known links, evidence summary, and split |
| `data/processed/evidence.csv` | Supporting PMIDs |
| `results/model_metrics.csv` | Full model metrics |
| `results/top10_missing_links.csv` | Primary consensus hypotheses |
| `results/candidate_comparison_all.csv` | All candidate rankings |
| `report/results.tex` | LaTeX-ready tables |
| `references.bib` | Data and model citations |
