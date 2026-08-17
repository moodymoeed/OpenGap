# OpenGap Temporal Evaluation Module - Final Summary
**Researcher:** Yavuz Selim Baykal  
**Module:** Past Knowledge → Temporal Model → Predicted Missing Relations → Future Literature Validation  
**Model:** TLogic  
**Evaluation style:** TGB-inspired chronological evaluation

---

## 1. Goal

This module tests whether temporal patterns learned only from past biomedical knowledge can identify relations that appear in later literature.

The module is intentionally separated into two evaluation settings:

1. **Query-conditioned temporal link forecasting**  
   Given a future query context `(head, relation, ?, time)`, rank candidate tail entities.

2. **Autonomous OpenGap gap generation**  
   Starting only from the historical graph, generate previously unseen candidate triples and test whether they appear in later literature.

The second setting is closer to the intended OpenGap use case.

---

## 2. Temporal Biomedical Graph

Source corpus: 219 Alzheimer-focused PubMed papers.

Relations were extracted automatically with PubTator/BioREx-style relation extraction and normalized to a small canonical relation vocabulary.

Primary graph:
- 272 unique entities
- 740 source-level relation occurrences
- 698 unique temporal facts `(head, relation, tail, year)`
- 545 unique typed triples

Entity types:
- Chemical
- Gene
- Disease

Chronological split:
- Train: `<= 2021` - 573 temporal facts
- Validation: `2022` - 32 temporal facts
- Final test: `2023+` - 93 temporal facts

The graph preserves PMID, publication year, relation-extraction confidence, and source provenance.

---

## 3. Frozen TLogic Configuration

Configuration was selected only from historical validation/backtests before the final 2023+ test was opened.

```text
rule lengths     = 1, 2, 3
random walks     = 1000
transition       = exponential
history window   = all previous history
processes        = 1
reference seed   = 12
PYTHONHASHSEED   = 0
```

The reference TLogic implementation was used without changing its core rule-learning or rule-application algorithm.

---

## 4. Historical Backtesting

Rolling historical evaluation was performed for 2018–2022.

Across these folds there were 59 strict first-appearance relations: relations never previously observed as exact triples, while their head, relation type, and tail were already known to the historical graph.

Five-seed stability for the selected 1000-walk configuration:

| Metric | Mean ± SD |
|---|---:|
| Strict-novel target coverage | 59.3% ± 1.5% |
| Hits@5 | 32.5% ± 6.8% |
| Hits@10 | 47.4% ± 2.3% |
| MRR | 0.172 ± 0.009 |
| Query-weighted Hits@10 | 41.0% ± 2.5% |

The multi-seed evaluation showed that 1000 walks provided more stable candidate coverage and Hits@10 than 200 walks, while 5000 walks did not improve performance.

---

## 5. Rule-Length Ablation

| Rule setting | Target coverage | Hits@5 | Hits@10 | MRR |
|---|---:|---:|---:|---:|
| Length 1 only | 3.3% | 3.3% | 3.3% | 0.037 |
| Length 2 only | 11.3% | 8.3% | 10.3% | 0.082 |
| Length 3 only | 48.3% | 32.0% | 40.3% | 0.142 |
| Length 1+2+3 | **55.7%** | **37.3%** | **47.0%** | **0.182** |

Most novel-link forecasting signal came from longer multi-hop rules, although later hub-sensitivity analysis showed that part of this signal was mediated by the dominant Alzheimer Disease hub.

---

## 6. Temporal Robustness

The frozen configuration was compared against alternative temporal assumptions without retuning the model.

| Setting | Target coverage | Hits@5 | Hits@10 | MRR |
|---|---:|---:|---:|---:|
| Exponential, all history | 57.7% | 33.0% | 47.3% | 0.172 |
| Uniform, all history | 57.7% | 36.3% | 47.0% | 0.206 |
| Exponential, last 5 years | 35.0% | 23.0% | 29.3% | 0.126 |
| Exponential, last 10 years | 45.7% | 27.0% | 34.3% | 0.150 |
| Exponential, last 20 years | 57.7% | 39.0% | 47.3% | 0.178 |

Short temporal windows substantially reduced forecasting performance, suggesting that long-term historical context contributes useful signal.

---

## 7. Hub Sensitivity

The Alzheimer Disease node was the dominant graph hub.

To test whether TLogic depended strongly on this hub, all historical training edges incident to Alzheimer Disease were removed while evaluating the same non-hub-endpoint strict queries.

| Setting | Target coverage | Hits@5 | Hits@10 | MRR |
|---|---:|---:|---:|---:|
| Full graph | 56.1% | 29.1% | 45.4% | 0.150 |
| Alzheimer hub history removed | 18.7% | 10.4% | 13.8% | 0.078 |

Removing the hub reduced Hits@10 by 31.5 percentage points.

**Interpretation:** TLogic captures useful temporal structure in the Alzheimer-focused corpus, but a substantial part of the signal is mediated by the domain-central Alzheimer Disease node. This limits claims of general biomedical reasoning.

---

## 8. Untouched 2023+ Final Test

The final 2023+ test was opened only after model configuration had been frozen.

### Standard future temporal facts

| Metric | Result |
|---|---:|
| N | 93 |
| Candidate coverage | 64.5% |
| Target coverage | 48.4% |
| Hits@1 | 25.8% |
| Hits@5 | 38.7% |
| Hits@10 | 45.2% |
| MRR | 0.315 |

### All first-appearance relations

| Metric | Result |
|---|---:|
| N | 60 |
| Candidate coverage | 45.0% |
| Target coverage | 20.0% |
| Hits@1 | 0.0% |
| Hits@5 | 6.7% |
| Hits@10 | 15.0% |
| MRR | 0.030 |

### Strict first-appearance relations

These are the most relevant query-conditioned OpenGap-style cases: the exact relation had never appeared before, but both entities and the relation type were already part of historical knowledge.

| Metric | Result |
|---|---:|
| N | 22 |
| Candidate coverage | **90.9%** |
| Target coverage | **54.5%** |
| Hits@1 | 0.0% |
| Hits@5 | 18.2% |
| Hits@10 | **40.9%** |
| MRR | 0.074 |

Nine strict-novel Hits@10 were distributed across seven source PMIDs, reducing the risk that the result was driven by one publication cluster.

The 2023–2025-only sensitivity analysis produced exactly the same strict-novel metrics, so incomplete 2026 coverage did not affect this subset.

---

## 9. Query-Conditioned Future Link Hit Rate

For strict future query contexts, already-known triples were removed before evaluating predicted missing links.

| Metric | Result |
|---|---:|
| FLHR@1 | 8.3% |
| FLHR@5 | 13.5% |
| FLHR@10 | 9.6% |
| Context hit rate @10 | 58.3% |

This evaluation remains query-conditioned because the future `(head, relation)` query context is supplied.

---

## 10. Autonomous OpenGap Gap Generation

A stricter experiment removed future query conditioning entirely.

At the 2023 cutoff:
- only facts published before 2023 were used as history;
- historically known subjects and learned base head relations were enumerated;
- exact triples already known before 2023 were removed;
- TLogic generated candidate missing triples;
- predictions were validated against relations that first appeared in the held-out 2023+ literature.

Results:

- 1,008 subject–relation contexts attempted
- 433 contexts produced candidates
- 10,359 unique missing triples generated

### Autonomous FLHR

| Global prediction set | Future hits | FLHR |
|---|---:|---:|
| Top 10 | 1 | 10.0% |
| Top 25 | 2 | 8.0% |
| Top 50 | 3 | 6.0% |
| Top 100 | 4 | 4.0% |

All counted hits also occurred by 2025, so incomplete 2026 coverage did not inflate these results.

---

## 11. Structural Candidate Filtering

A post-hoc structural filter removed:
- self-loop predictions;
- relation/entity-type combinations never observed historically before the cutoff.

The TLogic score itself was not changed.

```text
Input autonomous candidates:          10,359
Removed self-loops:                      100
Removed unsupported type signatures:     680
Structurally admissible candidates:     9,579
```

The filter improved candidate validity but had little effect on the highest-ranked forecasting metrics:

| Prediction set | Before | After |
|---|---:|---:|
| FLHR@10 | 10% | 10% |
| FLHR@25 | 8% | 8% |
| FLHR@50 | 6% | 6% |
| FLHR@100 | 4% | 5% |

This suggests that the main limitation is ranking/semantic quality rather than simple schema violations.

---

## 12. Prediction-Level Semantic Quality

Automatic future occurrence is not equivalent to biomedical truth.

The structurally filtered prediction file contains examples where automatically extracted future relations appear to be meaningful as well as examples likely affected by entity normalization or relation-semantic errors.

Examples include:
- a top-ranked automatically validated APP-related association that requires caution because amyloid concepts can be normalized to the APP gene;
- later predictions involving resveratrol/inflammation and resveratrol/TREM2 that appear more directly aligned with the source literature;
- AA amyloidosis-related predictions that are likely normalization artifacts in Alzheimer amyloid contexts.

Therefore, automatic FLHR should be interpreted as **future corpus relation recovery**, not as confirmed scientific discovery.

---

## 13. Main Interpretation

The experiments support a specific role for TLogic inside OpenGap:

> **TLogic is more useful as an explainable temporal candidate generator than as a standalone scientific ranking model.**

The model often generates the eventual future entity among its candidates, but its Hits@1 and MRR on genuinely new relations are low. This means temporal rules can reduce the scientific search space, while evidence verification, novelty scoring, feasibility, and other OpenGap components are still needed for final ranking.

A useful final architecture is therefore:

```text
Past Biomedical Knowledge
          ↓
     Temporal KG
          ↓
        TLogic
          ↓
Predicted Missing Relations
          ↓
 Evidence Retrieval
          ↓
 Evidence Verification
          ↓
 Novelty / Feasibility / Impact
          ↓
 Final OpenGap Ranking
```

---

## 14. Key Limitations

1. **Automatic relation extraction noise**  
   PubTator/BioREx-derived relations contain entity-normalization and semantic errors. Extraction confidence should not be interpreted as scientific truth.

2. **Strong hub dependence**  
   Forecasting performance drops substantially when the Alzheimer Disease hub is removed.

3. **Transductive limitation**  
   Standard TLogic cannot naturally forecast relations involving entirely unseen future entities.

4. **Ranking weakness on genuinely new links**  
   Candidate coverage is substantially stronger than Hits@1/MRR, supporting a candidate-generation rather than final-ranking role.

5. **Small domain-specific corpus**  
   The proof of concept uses approximately 200 Alzheimer-focused papers and should not be interpreted as general biomedical performance.

6. **Publication year is coarse time**  
   Relations are timestamped by publication year rather than exact discovery or experiment time.

7. **Automatic future occurrence is not scientific validation**  
   A later extracted relation indicates corpus occurrence, not causal validity, novelty, feasibility, or scientific usefulness.

---

## 15. Summary

### Temporal Evaluation - TLogic

We constructed a temporal biomedical knowledge graph from the Alzheimer literature and evaluated whether temporal logical rules learned from past publications could recover relations appearing in later work. Model selection used rolling historical backtests from 2018–2022; the 2023+ test period was kept untouched until the configuration was frozen.

On 22 strict first-appearance test relations, TLogic produced candidate lists for 90.9% of queries, recovered the eventual target in 54.5%, and ranked 40.9% within the top 10. However, Hits@1 was 0%, indicating that TLogic was substantially stronger at candidate generation than final ranking.

In a stricter autonomous experiment, TLogic generated 10,359 previously unseen candidate triples from pre-2023 knowledge without receiving future query contexts. One of the top 10, two of the top 25, and four of the top 100 predictions subsequently appeared in the held-out literature. Structural filtering removed 780 invalid-schema or self-loop candidates but only modestly changed forecasting precision.

Sensitivity analysis showed that performance relied strongly on long-term historical context and on the central Alzheimer Disease hub. Manual semantic inspection also identified relation-extraction and entity-normalization artifacts. These findings support using TLogic as an explainable temporal candidate-generation module inside OpenGap, followed by independent evidence verification and multi-objective ranking rather than treating its predictions as scientific discoveries.
