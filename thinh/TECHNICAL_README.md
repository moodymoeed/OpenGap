# Candidate generation and pipeline: complete technical README

This document describes the complete `thinh/` module: how the literature data
is acquired, transformed into a typed knowledge graph, split and validated,
encoded by NodePiece and ULTRA, evaluated, converted into missing-link
candidates, fused into a consensus ranking, visualized, tested, and reproduced.

It is intentionally detailed so it can serve as source material for a report.
For a short overview, use [README.md](README.md). For the spoken presentation,
use [PRESENTATION_SCRIPT.md](PRESENTATION_SCRIPT.md).

> **Scientific boundary:** every predicted link in this project is a model
> hypothesis. “Missing” means absent from this fixed 259-triple graph—not absent
> from all biomedical knowledge, experimentally true, causal, therapeutic, or
> novel.

## Contents

1. [Executive summary](#1-executive-summary)
2. [Problem definition and notation](#2-problem-definition-and-notation)
3. [End-to-end pipeline](#3-end-to-end-pipeline)
4. [Repository structure](#4-repository-structure)
5. [Input data and provenance](#5-input-data-and-provenance)
6. [Knowledge-graph construction](#6-knowledge-graph-construction)
7. [Candidate generation](#7-candidate-generation)
8. [NodePiece](#8-nodepiece)
9. [ULTRA-4g](#9-ultra-4g)
10. [Evaluation protocol and mathematics](#10-evaluation-protocol-and-mathematics)
11. [Consensus ranking](#11-consensus-ranking)
12. [Results](#12-results)
13. [Interpretation and analysis](#13-interpretation-and-analysis)
14. [Components and functions](#14-components-and-functions)
15. [Output artifacts](#15-output-artifacts)
16. [Visualizations](#16-visualizations)
17. [Tests and validation](#17-tests-and-validation)
18. [Reproduction](#18-reproduction)
19. [Limitations and threats to validity](#19-limitations-and-threats-to-validity)
20. [Recommended next steps](#20-recommended-next-steps)
21. [Suggested report structure](#21-suggested-report-structure)

## 1. Executive summary

The module implements the following research prototype:

```text
219 Alzheimer-related PubMed papers
        |
        v
PubTator3 entities + BioREx relations + NCBI Gene taxonomy
        |
        v
confidence filtering, human-gene filtering, normalization, evidence aggregation
        |
        v
typed Alzheimer-focused graph: 100 entities, 259 triples, 419 evidence rows
        |
        +---------------- evaluation ----------------+
        |                                             |
        v                                             v
NodePiece trained on 198 links              ULTRA-4g zero-shot on 198 links
        |                                             |
        +---- filtered ranks on 37 test triples ------+
                              |
                         74 queries

After metrics are frozen:

all 259 known links -> both discovery models -> 13,451 absent type-valid triples
                   -> model-specific ranks -> rank-percentile consensus
                   -> Alzheimer-neighborhood Top-10 hypotheses
```

The final graph and experimental outputs are:

| Item | Value |
|---|---:|
| Source papers | 219 unique PMIDs |
| Entity types | Drug/Chemical, Gene, Disease |
| Entities | 100 |
| Known triples | 259 |
| PMID-level evidence rows | 419 |
| Train / validation / test | 198 / 24 / 37 triples |
| Evaluation queries | 74 head/tail queries |
| Absent schema-valid candidates | 13,451 |
| Primary consensus candidates | 10 |
| Random seed | 42 |

The main empirical result is that NodePiece performs better than a filtered
uniform-random reference, while ULTRA shows only modest zero-shot improvement.
The pipeline is a successful engineering proof of concept, but the small test
set and absence of external validation prevent a biomedical discovery claim.

## 2. Problem definition and notation

### 2.1 Knowledge graph

A knowledge graph is written as:

$$
G = (V, R, E),
$$

where:

- $V$ is the entity set;
- $R$ is the relation vocabulary; and
- $E \subseteq V \times R \times V$ is the set of known triples.

A triple is written $(h,r,t)$:

- $h$: head entity;
- $r$: relation; and
- $t$: tail entity.

Example:

```text
(Donepezil, reduces, Alzheimer Disease)
```

Each entity has a type function:

$$
\tau: V \rightarrow \{\text{Drug},\text{Gene},\text{Disease}\}.
$$

The graph contains eight observed relation labels. Every relation has one or
more permitted head/tail type signatures. For example,
`downregulates` permits `(Drug, Gene)`, while `reduces` permits
`(Drug, Disease)`.

### 2.2 Link prediction

For tail prediction, the model answers:

$$
(h,r,?)
$$

by assigning a score $f(h,r,v)$ to every candidate entity $v \in V$.
For head prediction, it answers:

$$
(?,r,t)
$$

by scoring every $v \in V$ as $f(v,r,t)$.

The correct entity's rank measures whether the model places the held-out answer
near the top.

### 2.3 Candidate gap

A candidate gap is an exact triple that:

1. uses an allowed relation/type signature;
2. does not use the same entity as head and tail; and
3. is absent from every known graph split.

This definition is syntactic and graph-relative. It does not say whether the
triple is true, false, already described in another paper, or experimentally
important.

## 3. End-to-end pipeline

```mermaid
flowchart TD
    A[Shared CSV: 219 PMIDs] --> B[PubTator3 BioC download]
    B --> C[NCBI Gene taxonomy snapshot]
    B --> D[Entity and BioREx relation extraction]
    C --> E[Human gene filter]
    D --> E
    E --> F[Evidence aggregation]
    F --> G[Typed compact graph]
    G --> H[Deterministic train/valid/test split]
    H --> I[Graph validation]
    I --> J1[NodePiece evaluation model]
    I --> J2[ULTRA evaluation graph]
    J1 --> K[Filtered test ranks]
    J2 --> K
    K --> L[MR, MRR, Hits@K]
    I --> M[Enumerate absent schema-valid triples]
    M --> N1[Fresh full-graph NodePiece]
    M --> N2[ULTRA on full known graph]
    N1 --> O[Candidate scores and ranks]
    N2 --> O
    O --> P[Rank-percentile consensus]
    P --> Q[Primary and direct-Alzheimer Top-10 files]
    Q --> R[Tables, figures, LaTeX, tests]
```

The pipeline deliberately separates **evaluation** from **discovery**:

- evaluation estimates how well the models recover held-out known links using
  training structure only;
- discovery uses all known evidence only after evaluation metrics are fixed.

This separation prevents test links from influencing reported test scores while
allowing the final hypothesis generator to use all currently available graph
knowledge.

## 4. Repository structure

```text
thinh/
|-- README.md                    concise screen-sharing outline
|-- PRESENTATION_SCRIPT.md       3–5 minute spoken script
|-- TECHNICAL_README.md          this detailed technical document
|-- pyproject.toml               package metadata and pinned dependencies
|-- references.bib               NodePiece, ULTRA, and PubTator citations
|-- data/
|   |-- raw/                     fixed NCBI API snapshots
|   `-- processed/               graph, evidence, manifest, and splits
|-- external/ultra.lock          official ULTRA commit and checkpoint hash
|-- scripts/
|   |-- setup_ultra.ps1          clone and pin official ULTRA source
|   `-- run_pipeline.ps1         end-to-end runner
|-- src/opengap/
|   |-- paths.py                 stable module/repository/cache paths
|   |-- pubtator.py              PMID loading and PubTator3 download
|   |-- gene.py                  NCBI Gene taxonomy snapshot
|   |-- graph.py                 graph build, split, and validation
|   |-- evaluation.py            filtered ranking and candidate enumeration
|   |-- nodepiece.py             NodePiece training/evaluation/discovery
|   |-- ultra.py                 official ULTRA zero-shot adapter
|   |-- report.py                combined tables, figures, and LaTeX
|   `-- cli.py                   opengap-kg command-line interface
|-- results/
|   |-- nodepiece/               NodePiece metrics, ranks, scores, embeddings
|   |-- ultra/                   ULTRA metrics, ranks, and scores
|   `-- figures/                 four generated PNG visualizations
|-- report/results.tex           auto-generated LaTeX tables
`-- tests/                       graph, evaluator, and artifact tests
```

Third-party caches and the official ULTRA clone are placed under the repository
`.cache/` directory. This keeps external state local and prevents global cache
locations from controlling the run.

## 5. Input data and provenance

### 5.1 Shared PubMed corpus

The shared input is `data/alzheimer_pubmed.csv` at the repository root.

| Property | Recorded value |
|---|---:|
| Rows | 219 |
| Unique PMIDs | 219 |
| Publication years | 1985–2026 |
| Missing titles | 0 |
| Missing abstracts | 0 |
| Columns | `pmid`, `title`, `abstract`, `year` |
| SHA-256 | `0c53da1f56c2cb7166fa8e136a9cf7075d1b9e1f1243dabe82d8890eafd4291d` |

The original PubMed query, original corpus fetch date, and selection rule are
not filled in within the shared root README. The fixed CSV is sufficient for an
exact rerun, but this missing acquisition metadata is a provenance limitation
that should be resolved before publication.

### 5.2 PubTator3 snapshot

`pubtator.py` reads PMIDs case-insensitively, removes duplicates while
preserving corpus order, and calls the fixed NCBI PubTator3 BioC JSON endpoint.

Download behavior:

- default batch size: 100 PMIDs;
- maximum request rate: 2.5 requests/second;
- timeout: 90 seconds;
- retries: 3 after the first attempt;
- exponential retry delay capped at 8 seconds;
- response validation: every requested PMID must be returned; and
- output: UTF-8 JSON compressed with gzip.

The checked snapshot is:

| Property | Value |
|---|---|
| Path | `data/raw/pubtator3_bioc.json.gz` |
| Retrieved | 2026-08-12 UTC |
| Requested / returned papers | 219 / 219 |
| Size | 328,122 bytes |
| SHA-256 | `aaa54463edcaffe4d80979a97c9a6955729bf316a3a77c72e73fda88d71380b8` |

### 5.3 NCBI Gene taxonomy snapshot

`gene.py` extracts every valid normalized NCBI Gene ID found in the PubTator
annotations, calls NCBI Entrez Gene ESummary, and records symbol, description,
taxonomy ID, and scientific name. The download fails if NCBI omits any
requested identifier.

| Property | Value |
|---|---|
| Path | `data/raw/ncbi_gene_taxonomy.json.gz` |
| Retrieved | 2026-08-13 UTC |
| Gene records | 95 |
| Size | 2,764 bytes |
| SHA-256 | `4284eed004197f514e0b6bc72bb46e2197e732a86a1925c6044a3b1f48702aa3` |

Only genes with NCBI taxonomy ID 9606 are retained. This removed non-human
records such as mouse versions of genes that would otherwise mix organisms in
one graph.

### 5.4 Why fixed snapshots are included

PubTator3 and NCBI Gene are live services. A rerun against the live API can
change when annotations, normalization, or records are updated. Keeping the raw
snapshots means the default build is deterministic and auditable. The
`-RefreshSources` option is available, but a refreshed graph should be treated
as a new dataset version rather than directly compared with the frozen run.

## 6. Knowledge-graph construction

### 6.1 Entity normalization

PubTator source types are mapped as follows:

| PubTator type | Graph type |
|---|---|
| `Chemical` | `Drug` |
| `Gene` | `Gene` |
| `Disease` | `Disease` |

`Drug` is a convenient project label; PubTator's `Chemical` category can
contain substances that are not approved medicines.

Stable entity IDs use:

```text
<lowercase graph type>:<source database>:<normalized identifier>
```

Examples:

```text
gene:ncbi_gene:348
disease:ncbi_mesh:D000544
drug:ncbi_mesh:D000077185
```

The normalized ID, rather than the display name, is the stable join key.

### 6.2 Relation filtering and mapping

A PubTator/BioREx relation is retained only if:

- its endpoint type combination and source label appear in the explicit
  mapping table;
- both endpoint annotations are marked valid; and
- its BioREx confidence is at least 0.80.

The source-to-graph mapping is:

| Source head | Source relation | Source tail | Graph direction and label |
|---|---|---|---|
| Chemical | Negative Correlation | Disease | Drug `reduces` Disease |
| Chemical | Positive Correlation | Disease | Drug `increases` Disease |
| Chemical | Association | Disease | Drug `associated_with` Disease |
| Chemical | Negative Correlation | Gene | Drug `downregulates` Gene |
| Chemical | Positive Correlation | Gene | Drug `upregulates` Gene |
| Chemical | Association | Gene | Drug `associated_with` Gene |
| Chemical | Bind | Gene | Drug `binds` Gene |
| Disease | Association | Gene | direction swapped: Gene `associated_with` Disease |
| Disease | Positive Correlation | Gene | direction swapped: Gene `positively_correlated_with` Disease |
| Disease | Negative Correlation | Gene | direction swapped: Gene `negatively_correlated_with` Disease |
| Gene | Association | Gene | Gene `associated_with` Gene |
| Gene | Positive Correlation | Gene | Gene `positively_correlated_with` Gene |
| Gene | Negative Correlation | Gene | Gene `negatively_correlated_with` Gene |

The relation names are intentionally conservative labels for extracted
relations. A negative correlation is not promoted to the stronger causal claim
`treats`.

### 6.3 Evidence rows and triple aggregation

Every retained PMID-level extraction first becomes one evidence row with:

```text
head, relation, tail, pmid, year, biorex_relation, biorex_score
```

Evidence rows with the same $(h,r,t)$ are grouped into one unique triple. For
group $Q_{hrt}$, the aggregate fields are:

$$
\operatorname{evidence\_count}(h,r,t)
= \left|\{\operatorname{PMID}(q):q\in Q_{hrt}\}\right|,
$$

$$
\operatorname{max\_score}(h,r,t)
= \max_{q\in Q_{hrt}} s_q,
$$

$$
\operatorname{mean\_score}(h,r,t)
= \frac{1}{|Q_{hrt}|}\sum_{q\in Q_{hrt}} s_q.
$$

All unique PMIDs, years, and original source-relation labels are preserved in
semicolon-separated summary fields. The final graph has 259 triples but 419
evidence rows; 62 triples have evidence from more than one PMID, and the most
supported triple has 18 PMIDs.

### 6.4 Compact Alzheimer-focused entity selection

The raw extracted graph is reduced to a reproducible 100-entity proof of
concept. A weighted, undirected simple projection is created for selection.
For an aggregated triple with $c$ supporting PMIDs, its pair-edge weight is:

$$
w(h,t)=1+\log(1+c).
$$

For entity $v$, define:

- $d_w(v)$: weighted degree in the undirected projection;
- $m(v)$: total incident evidence count;
- $\mathbf{1}_{AD}(v)$: 1 when $v$ is Alzheimer disease
  (`D000544`), otherwise 0; and
- $\mathbf{1}_{N(AD)}(v)$: 1 when $v$ is adjacent to Alzheimer disease.

The selection score is:

$$
S(v)=d_w(v)
  +4\mathbf{1}_{N(AD)}(v)
  +20\mathbf{1}_{AD}(v)
  +\log(1+m(v)).
$$

Entities are sorted by decreasing $S(v)$, then case-insensitive name, then
stable ID. Type quotas select:

- 40 Drug/Chemical entities;
- 30 Gene entities; and
- 30 Disease entities.

If quotas do not exactly reach the requested total, remaining entities are
added globally by score; if they exceed it, the lowest-scored non-Alzheimer
entities are removed. After inducing the selected subgraph, isolated entities
are removed.

Implementation nuance: the selection projection is a `networkx.Graph`, not a
multigraph. If several relation types connect the same entity pair, they share
one undirected pair edge for degree scoring. The final typed triple table still
retains each distinct relation.

### 6.5 Final graph composition

| Relation | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| `associated_with` | 65 | 51 | 5 | 9 |
| `binds` | 1 | 1 | 0 | 0 |
| `downregulates` | 37 | 27 | 4 | 6 |
| `increases` | 39 | 29 | 4 | 6 |
| `negatively_correlated_with` | 1 | 1 | 0 | 0 |
| `positively_correlated_with` | 6 | 6 | 0 | 0 |
| `reduces` | 109 | 82 | 11 | 16 |
| `upregulates` | 1 | 1 | 0 | 0 |
| **Total** | **259** | **198** | **24** | **37** |

Rare relations remain in training because there are too few examples to
produce meaningful held-out cases.

### 6.6 Deterministic splitting

Triples are grouped by relation and shuffled with seed 42. For a relation with
$n$ triples:

$$
n_{test}=\max(1,\operatorname{round}(0.15n)) \quad \text{when }n\ge7,
$$

$$
n_{valid}=\max(1,\operatorname{round}(0.10n)) \quad \text{when }n\ge10.
$$

Relations that would leave fewer than three training examples receive no
validation or test allocation. The split is then repaired: any held-out triple
needed to make a missing entity or relation appear in training is moved to
training. This guarantees that the reported evaluation is transductive—every
test entity and relation is already represented in the training graph.

The validation set is reserved but is not used for hyperparameter selection in
this fixed proof of concept. NodePiece runs for a fixed 300 epochs.

### 6.7 Graph invariants

`validate_graph()` checks that:

1. no duplicate `(head, relation, tail)` triple exists;
2. every triple endpoint is a known entity;
3. the entity-type vocabulary is exactly Drug/Gene/Disease;
4. every entity occurs in training;
5. every relation occurs in training;
6. every triple follows a declared type signature; and
7. train, validation, and test triple sets are pairwise disjoint.

The frozen `triples.csv` SHA-256 is:

```text
0164a7928f01b0e2623408964d0223e8917259ca5d6624be8cb5f3c0f4617eb9
```

Both model metadata files record this hash, tying the outputs to the exact graph.

## 7. Candidate generation

### 7.1 Why candidate enumeration is separate from model scoring

The system first defines a model-independent universe of allowed missing
triples. Both models then score exactly the same rows. This prevents each model
from silently using a different candidate set and makes their ranks comparable.

### 7.2 Formal candidate set

Let:

- $V_a=\{v\in V:\tau(v)=a\}$ be entities of type $a$;
- $K=E_{train}\cup E_{valid}\cup E_{test}$ be every known triple; and
- $\Sigma_r$ be the allowed type-signature set for relation $r$.

The candidate set is:

$$
C=
\left(
\bigcup_{r\in R}
\bigcup_{(a,b)\in\Sigma_r}
V_a\times\{r\}\times V_b
\right)
\setminus
\left(K\cup\{(h,r,t):h=t\}\right).
$$

Duplicate triples are removed after enumeration. Candidate generation therefore
does **not** use model scores, textual similarity, evidence count, or an
Alzheimer-specific filter. Those choices occur later.

### 7.3 Allowed signatures and candidate counts

| Relation | Allowed head → tail types | Candidates after removing known/self triples |
|---|---|---:|
| `associated_with` | Drug → Disease; Drug → Gene; Gene → Disease; Gene → Gene | 4,105 |
| `binds` | Drug → Gene | 1,199 |
| `downregulates` | Drug → Gene | 1,163 |
| `increases` | Drug → Disease | 1,161 |
| `negatively_correlated_with` | Gene → Disease; Gene → Gene | 1,769 |
| `positively_correlated_with` | Gene → Disease; Gene → Gene | 1,764 |
| `reduces` | Drug → Disease | 1,091 |
| `upregulates` | Drug → Gene | 1,199 |
| **Total** |  | **13,451** |

For example, `downregulates` allows $40\times30=1,200$ Drug–Gene
combinations. Removing 37 known `downregulates` triples leaves 1,163 candidates.

For Gene–Gene signatures, the 30 self-pairs are excluded. Direction is retained:
`(Gene A, relation, Gene B)` and `(Gene B, relation, Gene A)` are distinct when
both are absent.

### 7.4 Candidate output before fusion

For each model, candidate triples are converted to integer IDs, scored in
batches, sorted by:

1. score descending;
2. head ID ascending;
3. relation ascending; and
4. tail ID ascending.

The lexical tie breakers make ranks deterministic. Rank 1 is the model's
highest-scoring absent, schema-valid triple.

The model-specific files preserve:

```text
head, relation, tail, head_type, tail_type, known_link, score, rank
```

Every `known_link` value is false by construction.

## 8. NodePiece

### 8.1 Why NodePiece was selected

NodePiece is a compositional knowledge-graph representation method. Instead of
learning one unrelated entity-ID embedding per node, it represents an entity
through a small vocabulary of structural tokens. This makes it suitable for
testing whether local graph structure can produce useful link-prediction
representations.

Its advantages for this module are:

- explicit use of graph anchors and incident relation types;
- compact, inspectable 64-dimensional entity representations;
- native support in PyKEEN with reproducible training and scoring APIs;
- direct export of entity and relation embeddings; and
- a graph-specific model that complements ULTRA's zero-shot transfer.

The graph has only 100 entities, so the experiment does not demonstrate
NodePiece's original large-scale parameter-efficiency advantage. Here it is used
mainly for its compositional structural inductive bias and because it is one of
the two target model families for the proof of concept.

### 8.2 Exact implementation

The code instantiates `pykeen.models.NodePiece` version 1.11.1 with:

| Parameter | Value |
|---|---:|
| Entity embedding dimension | 64 |
| Selected anchor nodes | 20 |
| Anchor tokens per entity | 5 |
| Relation tokens per entity | 4 |
| Token aggregation | trainable MLP |
| Triple interaction | DistMult |
| Epochs | 300 |
| Batch size | 128 maximum |
| Negatives per positive | 32 |
| Negative sampler | PyKEEN basic, filtered |
| Optimizer | Adam |
| Learning rate | 0.005 |
| Loss | margin ranking, margin 1.0 |
| Seed | 42 |

This is the native PyKEEN NodePiece class, not an embedding proxy renamed as
NodePiece.

### 8.3 Anchor and relation tokenization

PyKEEN's default anchor selector is degree-based. Twenty graph nodes are chosen
as anchors. For each entity $e$, the anchor tokenizer finds its five closest
anchors by shortest-path distance.

The relation tokenizer builds a bag of incident directed relation types:

- an outgoing edge contributes its direct relation ID;
- an incoming edge contributes the corresponding inverse relation ID; and
- up to four relation tokens are sampled without replacement, with padding when
  fewer are available.

Because the graph has eight direct relations, NodePiece internally creates
direct and inverse representations. The exported relation matrix contains
$2\times8=16$ rows.

Let $A(e)=(a_1,\ldots,a_5)$ be anchor tokens and
$Q(e)=(q_1,\ldots,q_4)$ be relation tokens. Each token has a learned
64-dimensional representation. With MLP aggregation, the nine token vectors
are concatenated into a $9\times64=576$ dimensional input and projected to one
entity vector:

$$
\mathbf{x}_e=
\operatorname{MLP}
\left([
\mathbf{a}_{1};\cdots;\mathbf{a}_{5};
\mathbf{q}_{1};\cdots;\mathbf{q}_{4}
]\right)
\in\mathbb{R}^{64}.
$$

This means entities with similar anchor proximity and incident relation
patterns can receive similar representations even though their IDs differ.

### 8.4 DistMult scoring

NodePiece supplies the entity representation; DistMult supplies the triple
decoder. For entity vectors $\mathbf{x}_h,\mathbf{x}_t$ and relation vector
$\mathbf{y}_r$, the score is:

$$
f_{NP}(h,r,t)
=\langle\mathbf{x}_h,\mathbf{y}_r,\mathbf{x}_t\rangle
=\sum_{i=1}^{64}x_{h,i}y_{r,i}x_{t,i}.
$$

Larger values mean greater model compatibility. The score is an uncalibrated
logit, not a probability.

DistMult is symmetric in its head and tail entity vectors for a fixed relation.
Typed relation directions and explicitly created inverse relations help the
pipeline represent direction, but the symmetric decoder remains a modeling
limitation for strongly asymmetric biomedical relations.

### 8.5 Training objective

Training uses stochastic local closed-world assumption (sLCWA). For each known
positive triple, 32 head- or tail-corrupted triples are sampled. The filtered
sampler avoids treating another known positive as a negative.

For a positive score $s^+$, negative score $s^-$, and margin $\gamma=1$, the
default PyKEEN margin-ranking term is:

$$
\mathcal{L}_{pair}
=\max(0,\gamma-s^+ + s^-).
$$

The loss is averaged over sampled pairs and optimized with Adam at learning
rate 0.005. There is no early stopping or validation-driven hyperparameter
selection; the run uses a fixed 300 epochs.

### 8.6 Two NodePiece phases

The evaluation and discovery models are separate fresh instances:

1. **Evaluation model:** tokenized and trained only on the 198 training triples;
   used to compute the 74 held-out ranks.
2. **Discovery model:** random seeds are reset, a new NodePiece model is
   tokenized and trained on all 259 known triples; used to score candidates and
   export embeddings.

This design avoids training the evaluation model on test links. The full-graph
model is used only after reported test metrics are fixed.

Recorded losses were:

| Phase | First loss | Best loss / epoch | Final loss |
|---|---:|---:|---:|
| Evaluation, train only | 0.970553 | 0.009119 / 289 | 0.030097 |
| Discovery, full graph | 0.924379 | 0.008694 / 181 | 0.129486 |

The final loss is higher than the best observed loss, especially in discovery.
Because there is no early stopping, the final epoch is not necessarily the
best optimization point. Training loss alone also cannot establish held-out
generalization.

### 8.7 NodePiece outputs

The discovery phase saves:

- `candidate_scores.csv`: 13,451 candidate logits and ranks;
- `entity_embeddings.npy`: shape `(100, 64)`;
- `entity_embedding_index.csv`: entity-to-array-row mapping;
- `relation_embeddings.npy`: shape `(16, 64)`;
- `relation_embedding_index.csv`: direct/inverse relation-to-row mapping;
- `loss.csv`: both 300-epoch loss traces;
- `test_ranks.csv`: one row per held-out query;
- `metrics.json`: evaluation, hyperparameters, graph hash, and output shapes; and
- `model.pt`: regenerable full-graph discovery state and ID mappings.

The model checkpoint is ignored by Git because it is regenerable, while the
small numerical artifacts are kept for analysis.

## 9. ULTRA-4g

### 9.1 Why ULTRA was selected

ULTRA is an inductive, pretrained knowledge-graph reasoner. It is designed to
transfer to graphs whose entity IDs and relation IDs were not seen during
pretraining. That property is useful here because the biomedical vocabulary is
specific to the constructed Alzheimer graph.

ULTRA complements NodePiece:

- NodePiece learns graph-specific embeddings from the 198 training links;
- ULTRA tests whether pretrained structural reasoning transfers without
  biomedical fine-tuning; and
- agreement can identify candidates supported by two different modeling
  regimes.

The comparison is functional, not an architecture leaderboard: NodePiece is
trained on this graph, whereas ULTRA is zero-shot.

### 9.2 Official source identity

The implementation loads the official `DeepGraphLearning/ULTRA` repository:

| Item | Recorded value |
|---|---|
| Repository | `https://github.com/DeepGraphLearning/ULTRA.git` |
| Commit | `427966ad8ed60420eef034063d44f3153addff90` |
| Checkpoint | `ckpts/ultra_4g.pth` |
| Checkpoint SHA-256 | `48a046e708adf5632d87c30eacae01f5f51466b2301effdc2cb42358d22854e0` |
| Biomedical fine-tuning | None |

The source commit and checkpoint hash are pinned in `external/ultra.lock`.

### 9.3 Graph representation

For every input triple $(h,r,t)$, the adapter adds:

- direct edge $(h,r,t)$; and
- inverse edge $(t,r^{-1},h)$.

The evaluation graph therefore contains $2\times198=396$ directed edges; the
discovery graph contains $2\times259=518$. Eight direct relations become 16
direct/inverse relation IDs.

ULTRA then constructs its relation graph, whose nodes are relation types and
whose edges describe fundamental ways relation types co-occur around entity
endpoints. This relation graph lets the model produce a query-conditioned
representation for a relation ID it never encountered during pretraining.

### 9.4 Two-level reasoning architecture

The used `ultra_4g` architecture has:

- one relation-level NBFNet with six 64-dimensional hidden layers; and
- one entity-level NBFNet with six 64-dimensional hidden layers.

Both use:

- DistMult messages;
- sum aggregation;
- layer normalization;
- ReLU activation; and
- residual shortcuts.

First, the relation reasoner computes query-specific relation
representations:

$$
\mathbf{R}_q=F_{rel}(G_R,q),
$$

where $G_R$ is the relation graph and $q$ is the query relation.

Second, the entity reasoner initializes the source entity with the query
representation and propagates over the entity graph. A schematic DistMult
message from $u$ to $v$ along relation $r$ at layer $\ell$ is:

$$
\mathbf{m}_{u\rightarrow v}^{(\ell)}
=\mathbf{h}_u^{(\ell)}\odot
\mathbf{r}_{q,r}^{(\ell)},
$$

where $\odot$ is elementwise multiplication. Incoming messages and the fixed
boundary condition are summed:

$$
\mathbf{a}_v^{(\ell)}
=\sum_{(u,r,v)\in E}
\mathbf{m}_{u\rightarrow v}^{(\ell)}
+\mathbf{b}_v.
$$

The official layer then concatenates the previous node state and aggregate,
applies a linear transformation, layer normalization, ReLU, and a residual
connection when dimensions match. After six entity layers, an MLP maps the
query-conditioned candidate feature to the final logit:

$$
f_U(h,q,t)=\operatorname{MLP}
\left([\mathbf{h}^{(6)}_t;\mathbf{q}]\right).
$$

These equations summarize the active configuration; they are not a
reimplementation. Inference calls the official checkpoint and official model
classes.

### 9.5 Windows portability path

The host has CUDA-enabled PyTorch but no `nvcc` compiler for ULTRA's optional
custom `rspmm` extension. The adapter therefore routes propagation through the
official materialized PyTorch Geometric `message` and `aggregate` operations.

This route preserves:

- the checkpoint weights;
- DistMult elementwise messages;
- sum aggregation;
- layer structure; and
- the same mathematical score computation.

It changes the execution path, not the model definition. Small floating-point
round-off differences from operation ordering remain possible. The materialized
path can consume more memory than the optional fused sparse kernel but is
practical for this 100-node graph.

### 9.6 Evaluation and discovery regimes

One frozen pretrained model is used in both regimes:

- **Evaluation:** inference graph contains only 198 training links.
- **Discovery:** inference graph contains all 259 known links.

No gradient update or biomedical fine-tuning occurs. The graph changes between
regimes, but the checkpoint remains unchanged.

ULTRA scores all entities in one head or tail query during evaluation. During
candidate discovery, triples are scored in batches of 64. The adapter converts
the shared `(head, relation, tail)` column order to ULTRA's expected
`(head, tail, relation)` batch order.

### 9.7 ULTRA outputs

ULTRA saves:

- `candidate_scores.csv`: 13,451 zero-shot logits and ranks;
- `test_ranks.csv`: the 74 filtered ranks; and
- `metrics.json`: metrics, commit, checkpoint identity, graph hash, regime, and
  device.

No graph-specific embedding matrix or trained checkpoint is exported because
ULTRA is not fine-tuned in this module.

## 10. Evaluation protocol and mathematics

### 10.1 Leakage boundary

During reported evaluation, both models use only the 198 training triples as
message-passing or tokenization structure. Validation and test edges are not
given to either scoring model.

All known triples—including validation and test—are used only by the evaluator
to filter alternative correct answers. Filtering does not reveal their scores
to the model; it prevents the metric from penalizing a model for ranking another
known positive above the designated test target.

### 10.2 Query construction

Each of the 37 test triples $(h,r,t)$ creates:

- tail query $(h,r,?)$ with target $t$; and
- head query $(?,r,t)$ with target $h$.

Therefore:

$$
Q=2\times37=74\text{ queries}.
$$

Every query initially scores all 100 entities. This is full-entity evaluation,
not evaluation against a small set of sampled negatives. Unlike discovery
enumeration, the evaluator does not apply type constraints, so an invalid-type
entity can outrank the target and hurt the model.

### 10.3 Filtered rank

For tail query $(h,r,?)$, let:

$$
T_{h,r}=\{t':(h,r,t')\in K\}
$$

be all known correct tails. Every $t'\in T_{h,r}\setminus\{t\}$ receives score
$-\infty$ before ranking. Head filtering uses:

$$
H_{r,t}=\{h':(h',r,t)\in K\}.
$$

For target score $s_*$, the implemented integer midpoint tie policy is:

$$
\operatorname{rank}
=1+|\{i:s_i>s_*\}|
+\left\lfloor\frac{|\{i:s_i=s_*\}|-1}{2}\right\rfloor.
$$

Exact score ties are uncommon, but the explicit rule ensures deterministic
ranks.

### 10.4 Metrics

For ranks $r_1,\ldots,r_Q$:

**Mean Rank**

$$
MR=\frac{1}{Q}\sum_{i=1}^{Q}r_i.
$$

Lower is better. MR is intuitive but sensitive to a few very poor ranks.

**Mean Reciprocal Rank**

$$
MRR=\frac{1}{Q}\sum_{i=1}^{Q}\frac{1}{r_i}.
$$

Higher is better. It strongly rewards ranks near 1 and is the primary summary
for single-answer ranking queries.

**Hits at K**

$$
Hits@K=\frac{1}{Q}\sum_{i=1}^{Q}\mathbf{1}[r_i\le K].
$$

Hits@1 measures exact first-place recovery. Hits@3 measures a short shortlist.
Hits@10 matches the practical use case of passing a manageable shortlist to a
human reviewer.

### 10.5 Exact filtered random reference

Filtering leaves between 62 and 100 eligible entities per query, with mean
95.095. For uniform random ranking with $n_i$ eligible candidates:

$$
\mathbb{E}[MR_i]=\frac{n_i+1}{2},
$$

$$
\mathbb{E}[MRR_i]=\frac{1}{n_i}\sum_{r=1}^{n_i}\frac{1}{r},
$$

$$
\mathbb{E}[Hits@K_i]=\frac{\min(K,n_i)}{n_i}.
$$

Averaging over the exact 74 filtered query sizes gives:

| Reference metric | Expected value |
|---|---:|
| MR | 48.0473 |
| MRR | 0.05447 |
| Hits@1 | 0.01064 |
| Hits@3 | 0.03193 |
| Hits@10 | 0.10644 |

This is an analytical reference, not a trained or repeatedly sampled baseline.
A future experiment should still include an explicit seeded random baseline and
simple frequency baselines in the result table.

### 10.6 Why not classification metrics?

Accuracy, precision, recall, F1, ROC-AUC, and PR-AUC require negatives or a
classification threshold. Biomedical knowledge graphs are open-world: an
unobserved triple is usually **unknown**, not known false. Artificial negative
sampling can make AUC appear strong without showing that the model ranks useful
unknown links well.

MAP and NDCG are valuable when a query has several graded relevant answers.
Here each test query evaluates one target after filtering other known answers,
so MRR and Hits@K are simpler and directly aligned with the task. Training loss
is reported as an optimization diagnostic, not compared across NodePiece and
ULTRA because their architectures and score scales differ.

## 11. Consensus ranking

### 11.1 Why ranks are fused instead of scores

NodePiece and ULTRA return raw logits with different scales and meanings. A
NodePiece score of 5 is not comparable to a ULTRA score of 5. The pipeline
therefore preserves raw scores but fuses only ranks over the identical candidate
universe.

Let $N=13{,}451$ and let $r_m(c)\in\{1,\ldots,N\}$ be candidate $c$'s rank under
model $m$. The rank percentile is:

$$
p_m(c)=1-\frac{r_m(c)-1}{N-1}.
$$

Thus the best candidate has percentile 1 and the worst has percentile 0. The
consensus score is the unweighted mean:

$$
s_{cons}(c)=\frac{p_{NP}(c)+p_U(c)}{2}.
$$

This is a Borda-style rank fusion. It gives both models equal weight and makes
no probability-calibration claim.

Candidates are sorted by:

1. consensus score descending;
2. ULTRA rank ascending;
3. NodePiece rank ascending;
4. head, relation, and tail IDs ascending.

### 11.2 Agreement rule

The top-decile cutoff is:

$$
k=\lceil0.10N\rceil=1{,}346.
$$

`models_agree = true` exactly when:

$$
r_{NP}(c)\le1{,}346
\quad\text{and}\quad
r_U(c)\le1{,}346.
$$

There are 143 such candidates globally. Agreement therefore means both models
place a triple in their broad top 10%; it does not mean they assign the same
rank, agree on probability, or independently verify biology.

### 11.3 Primary Alzheimer-neighborhood list

Let $a$ be the Alzheimer disease entity and $N_G(a)$ its neighbors in the known
graph. The closed one-hop neighborhood is:

$$
U_a=\{a\}\cup N_G(a).
$$

There are 65 direct neighbors and 66 entities in $U_a$. The primary candidate
filter is:

$$
C_{hood}=\{(h,r,t)\in C:h\in U_a\land t\in U_a\}.
$$

It contains 5,879 candidates. The primary Top-10 is simply the first ten after
consensus sorting within this subset. Agreement is not a required filter, but
all ten selected rows happen to satisfy the top-decile agreement rule.

### 11.4 Direct Alzheimer supplement

The direct-endpoint subset is:

$$
C_{direct}=\{(h,r,t)\in C:h=a\lor t=a\}.
$$

It contains 142 candidates. Its Top-10 is written separately because forcing
every primary candidate to touch Alzheimer disease would remove potentially
useful drug–gene and gene–gene bridge hypotheses.

None of the ten direct-endpoint supplement rows satisfies the two-model
top-decile agreement rule. This is one reason the supplement should be treated
as exploratory rather than equivalent to the primary list.

## 12. Results

### 12.1 Overall filtered link-prediction metrics

| Model / reference | MR ↓ | MRR ↑ | Hits@1 ↑ | Hits@3 ↑ | Hits@10 ↑ | Queries |
|---|---:|---:|---:|---:|---:|---:|
| NodePiece | **35.1757** | **0.07445** | 0.01351 | 0.02703 | **0.21622** | 74 |
| ULTRA-4g zero-shot | 43.8243 | 0.06323 | 0.01351 | **0.04054** | 0.12162 | 74 |
| Exact filtered uniform-random expectation | 48.0473 | 0.05447 | 0.01064 | 0.03193 | 0.10644 | 74 |

Count interpretation:

| Model | Rank 1 | Rank ≤ 3 | Rank ≤ 10 | Median rank | Rank range |
|---|---:|---:|---:|---:|---:|
| NodePiece | 1 / 74 | 2 / 74 | 16 / 74 | 31 | 1–96 |
| ULTRA | 1 / 74 | 3 / 74 | 9 / 74 | 48 | 1–90 |

NodePiece's mean head rank is 32.838 and mean tail rank is 37.514. ULTRA's mean
head rank is 47.216 and mean tail rank is 40.432. The reversal shows that
performance depends on which endpoint is predicted; the total metric averages
both query directions.

![Held-out ranking metrics](results/figures/link_prediction_metrics.png)

### 12.2 Relation-level diagnostic

Only four relations have test triples. Because each test triple produces two
queries, their query counts are twice their test-triple counts.

| Model | Test relation | Queries | MR ↓ | Hits@10 | Top-10 hits |
|---|---|---:|---:|---:|---:|
| NodePiece | `associated_with` | 18 | 32.11 | 0.278 | 5 |
| NodePiece | `downregulates` | 12 | 46.42 | 0.000 | 0 |
| NodePiece | `increases` | 12 | 25.75 | 0.417 | 5 |
| NodePiece | `reduces` | 32 | 36.22 | 0.188 | 6 |
| ULTRA | `associated_with` | 18 | 34.33 | 0.444 | 8 |
| ULTRA | `downregulates` | 12 | 47.67 | 0.000 | 0 |
| ULTRA | `increases` | 12 | 42.92 | 0.000 | 0 |
| ULTRA | `reduces` | 32 | 48.06 | 0.031 | 1 |

These relation-specific numbers are descriptive and based on very small
samples. They are still important because they show that overall metrics hide
large differences between relation types.

### 12.3 Primary consensus Top-10

The primary list is restricted to the closed one-hop Alzheimer neighborhood.
All rows are absent from train, validation, and test, and all obey a declared
type signature.

| # | Predicted missing triple | NodePiece rank | ULTRA rank | Consensus |
|---:|---|---:|---:|---:|
| 1 | aducanumab — `downregulates` — APOE | 66 | 47 | 0.99587 |
| 2 | masitinib — `downregulates` — PTGS2 | 127 | 68 | 0.99283 |
| 3 | Galantamine — `downregulates` — BCHE | 86 | 131 | 0.99201 |
| 4 | Galantamine — `downregulates` — APP | 40 | 180 | 0.99190 |
| 5 | Docosahexaenoic Acids — `downregulates` — PTGS2 | 230 | 28 | 0.99048 |
| 6 | APP — `associated_with` — CTSD | 101 | 229 | 0.98781 |
| 7 | Lithium — `downregulates` — PTGS2 | 151 | 211 | 0.98662 |
| 8 | lecanemab — `downregulates` — PTGS2 | 236 | 129 | 0.98651 |
| 9 | TNF — `associated_with` — PTGS2 | 336 | 38 | 0.98617 |
| 10 | masitinib — `downregulates` — APP | 11 | 364 | 0.98613 |

Eight of the ten rows are `downregulates`; two are `associated_with`. The
consensus score is a mean rank percentile, not a probability that the relation
is true.

### 12.4 Direct Alzheimer endpoint supplement

The separate `top10_direct_alzheimer.csv` file contains:

| # | Predicted missing triple | NodePiece rank | ULTRA rank | Consensus |
|---:|---|---:|---:|---:|
| 1 | Escitalopram — `associated_with` — Alzheimer Disease | 1,902 | 2,062 | 0.85271 |
| 2 | lecanemab — `associated_with` — Alzheimer Disease | 3,405 | 716 | 0.84688 |
| 3 | Fatty Acids Omega-3 — `associated_with` — Alzheimer Disease | 2,699 | 1,466 | 0.84524 |
| 4 | Eicosapentaenoic Acid — `associated_with` — Alzheimer Disease | 1,514 | 2,931 | 0.83483 |
| 5 | suvorexant — `associated_with` — Alzheimer Disease | 2,427 | 2,701 | 0.80944 |
| 6 | Memantine — `associated_with` — Alzheimer Disease | 2,602 | 2,620 | 0.80595 |
| 7 | pimavanserin — `associated_with` — Alzheimer Disease | 2,752 | 2,519 | 0.80413 |
| 8 | gantenerumab — `associated_with` — Alzheimer Disease | 4,020 | 1,306 | 0.80208 |
| 9 | Cycloserine — `associated_with` — Alzheimer Disease | 2,595 | 2,769 | 0.80067 |
| 10 | Quetiapine Fumarate — `associated_with` — Alzheimer Disease | 2,766 | 2,753 | 0.79491 |

All are absent exact triples, but none is in both models' top decile. Some
entity pairs may already have a different known relation; candidate absence is
always checked at the exact `(head, relation, tail)` level.

### 12.5 Known versus predicted records

The project keeps known and predicted statuses explicit:

| Status | Example |
|---|---|
| Known Link | APP — `associated_with` — Alzheimer Disease; supported by 18 PMIDs |
| Known Link | MAPT — `associated_with` — Alzheimer Disease; supported by 17 PMIDs |
| Known Link | Donepezil — `reduces` — Alzheimer Disease; supported by 12 PMIDs |
| Predicted Missing Link | aducanumab — `downregulates` — APOE; model scores only |

`known_vs_predicted.csv` is designed to prevent predicted rows from being
mistaken for evidence-backed graph facts.

## 13. Interpretation and analysis

### 13.1 What the overall metrics support

Relative to the exact filtered random expectation:

- NodePiece improves MR from 48.05 to 35.18, MRR from 0.0545 to 0.0745, and
  Hits@10 from 10.64% to 21.62%.
- ULTRA improves MR to 43.82, MRR to 0.0632, and Hits@10 to 12.16%.
- NodePiece produces approximately twice the random expected Hits@10.
- ULTRA's Hits@10 improvement is small.
- Both models have one rank-1 success, barely above the 1.06% random
  expectation.

The appropriate summary is therefore:

> NodePiece learns useful but limited graph-specific ranking signal; ULTRA shows
> modest zero-shot transfer; neither is a strong exact predictor on this test.

### 13.2 Why NodePiece appears stronger here

NodePiece is trained directly on this graph for 300 epochs, while ULTRA receives
no biomedical fine-tuning. NodePiece can adapt anchor, relation-token, and
DistMult representations to the exact entity/relation distribution. ULTRA must
transfer generic structural rules from other graphs.

This does not prove NodePiece is generally better. The regimes differ, the
dataset is small, and no repeated seeds or hyperparameter search were run.

### 13.3 Model agreement is limited

Across all 13,451 candidates, Spearman rank correlation between model ranks is
only 0.115. Within the 5,879 Alzheimer-neighborhood candidates, it is 0.104.
The models therefore order most candidates quite differently.

| Compared prefix | Candidate overlap | Jaccard overlap |
|---:|---:|---:|
| Individual model Top-10 | 0 | 0.000 |
| Individual model Top-100 | 1 | 0.005 |
| Individual model Top-500 | 36 | 0.037 |
| Individual model Top-1,346 | 143 | 0.056 |

The consensus Top-10 is not the intersection of each model's Top-10. It is a
rank-fusion list whose rows fall within both broad top deciles. This is useful
for prioritization, but “agreement” must not be described as independent
experimental validation.

![Candidate rank agreement](results/figures/candidate_rank_agreement.png)

### 13.4 Important downregulation warning

Eight primary Top-10 hypotheses use `downregulates`. However, both NodePiece
and ULTRA achieve zero Hits@10 on the 12 held-out `downregulates` queries.

This tension matters. Possible explanations include:

- high discovery scores driven by drug/gene hubs or relation frequency;
- different difficulty between the held-out triples and the ranked candidate
  subset;
- score patterns learned from graph topology without reliable relation-specific
  generalization; and
- the loose top-decile agreement threshold.

The downregulation hypotheses should therefore receive especially careful
external evidence review. Their high consensus rank is not supported by good
held-out recovery for the same relation.

### 13.5 Candidate-list biases

The graph and candidate universe contain many more possible
`associated_with` triples than any other single relation, while the primary
neighborhood ranking contains many high-scoring `downregulates` triples. Models
can exploit:

- entity degree and graph hubs;
- relation frequency;
- dense Alzheimer-neighborhood connectivity;
- repeated appearances of well-studied genes such as APP, APOE, and PTGS2; and
- publication frequency rather than mechanistic plausibility.

The entity-selection score itself favors connectivity, evidence, and Alzheimer
adjacency. That is appropriate for a compact Alzheimer POC but introduces an
explicit topicality and hub bias.

### 13.6 Embedding visualization

The NodePiece discovery embeddings are projected from 64 dimensions to two
principal components using PCA.

![NodePiece entity representations](results/figures/nodepiece_embeddings.png)

The plot is a qualitative sanity check that representations exist and can be
inspected by entity type. PCA is linear and discards most dimensions; visible
clusters must not be presented as evidence of biological classes or embedding
quality.

### 13.7 Final verdict

| Claim level | Supported conclusion |
|---|---|
| Engineering | The complete pipeline runs reproducibly and its invariants/tests pass. |
| Representation learning | NodePiece captures useful structural signal on one split. |
| Transfer learning | ULTRA transfers modest signal without fine-tuning. |
| Candidate prioritization | Rank fusion produces a traceable shortlist with both model ranks. |
| Biological truth | Not established. |
| Global novelty | Not established. |
| Clinical or causal relevance | Not established. |

## 14. Components and functions

### 14.1 `paths.py`

| Component | Function |
|---|---|
| `MODULE_ROOT` | Resolves the `thinh/` directory from installed source location. |
| `REPOSITORY_ROOT` | Resolves the shared OpenGap root. |
| `SHARED_CORPUS` | Points to `data/alzheimer_pubmed.csv`. |
| `RAW_DIR`, `PROCESSED_DIR`, `RESULTS_DIR` | Centralized default locations. |
| `CACHE_DIR` | Keeps third-party caches under repository `.cache/`. |
| `ensure_local_cache_environment()` | Sets PyStow and Torch extension cache locations if not already set. |

### 14.2 `pubtator.py`

| Function | Responsibility |
|---|---|
| `read_pmids()` | Read a case-insensitive PMID column; remove duplicates in input order. |
| `batched()` | Yield positive-sized PMID batches. |
| `_request_json()` | Call fixed NCBI endpoint with timeout, user agent, and retries. |
| `download_annotations()` | Fetch all documents, validate coverage, add manifest, gzip JSON. |
| `load_annotations()` | Read the fixed gzip snapshot. |

### 14.3 `gene.py`

| Function | Responsibility |
|---|---|
| `gene_ids_from_annotations()` | Collect valid normalized gene IDs from PubTator passages. |
| `download_gene_taxonomy()` | Query ESummary, verify all IDs, record organism metadata. |
| `load_gene_taxonomy()` | Read the fixed taxonomy snapshot. |

### 14.4 `graph.py`

| Function / constant | Responsibility |
|---|---|
| `TYPE_MAP` | Convert Chemical/Gene/Disease source types to graph types. |
| `RELATION_MAP` | Convert supported BioREx type/label combinations and directions. |
| `RELATION_SIGNATURES` | Declare allowed head/tail types per graph relation. |
| `_entity()` | Build normalized typed entity records and IDs. |
| `_extract()` | Apply confidence/validity mapping and create PMID evidence rows. |
| `_aggregate()` | Group evidence into unique triples with summary statistics. |
| `_select_entities()` | Apply the degree/evidence/Alzheimer score and type quotas. |
| `_split_triples()` | Relation-stratified seeded split with training-coverage repair. |
| `build_graph()` | Orchestrate filters, selection, outputs, split TSVs, and manifest. |
| `validate_graph()` | Check duplicates, IDs, types, coverage, schema, and split overlap. |

### 14.5 `evaluation.py`

| Function / class | Responsibility |
|---|---|
| `Scorer` protocol | Common interface for NodePiece and ULTRA scoring. |
| `_known_maps()` | Build known-tail and known-head filters from every split. |
| `_rank()` | Apply positive filtering and deterministic tie rank. |
| `evaluate_filtered()` | Generate head/tail ranks and aggregate metrics. |
| `enumerate_candidates()` | Cartesian schema enumeration minus known/self triples. |
| `score_candidates()` | Convert IDs, score rows, apply deterministic sort and rank. |

### 14.6 `nodepiece.py`

| Function / class | Responsibility |
|---|---|
| `NodePieceScorer` | Adapt PyKEEN head, tail, and triple scores to shared interface. |
| `_load_factories()` | Create stable entity/relation mappings and split/full factories. |
| `_build_model()` | Instantiate native NodePiece with exact tokenizer configuration. |
| `_train_model()` | Run sLCWA, Adam, 32 filtered negatives, and fixed epochs. |
| `run_nodepiece()` | Execute separate evaluation/discovery phases and save artifacts. |

### 14.7 `ultra.py`

| Function / class | Responsibility |
|---|---|
| `_sha256()` | Stream checkpoint hash calculation. |
| `_load_official_ultra()` | Import pinned source and select portable PyG propagation. |
| `_build_graph()` | Build direct/inverse PyG graph and relation graph. |
| `UltraScorer` | Adapt official ULTRA batches to shared scorer interface. |
| `run_ultra()` | Load checkpoint, evaluate train graph, score full-graph candidates. |

### 14.8 `report.py`

| Function | Responsibility |
|---|---|
| `_merge_candidates()` | One-to-one merge of identical model candidate universes. |
| `_metric_table()` | Normalize saved JSON metrics into one comparison CSV. |
| `_graph_statistics()` | Flatten graph manifest counts. |
| `_plot_graph()` | Draw full graph and Alzheimer neighborhood. |
| `_plot_metrics()` | Draw MRR and Hits bars. |
| `_plot_embeddings()` | PCA-project NodePiece entity embeddings. |
| `_plot_rank_agreement()` | Compare model ranks on log axes and label consensus rows. |
| `_write_report()` | Create LaTeX metric and Top-10 tables. |
| `generate_report()` | Merge, rank, select lists, create files/figures/manifest. |

### 14.9 `cli.py` and PowerShell scripts

`cli.py` exposes `download`, `download-genes`, `build`, `validate`,
`nodepiece`, `ultra`, and `report`. Heavy model/report imports are delayed until
their commands run, keeping graph-only commands fast.

`setup_ultra.ps1` clones the official repository if needed, fetches the pinned
commit, and checks it out in detached mode. `run_pipeline.ps1` sets local cache
and pytest environment variables, optionally refreshes sources, and executes
the full pipeline in fail-fast order.

## 15. Output artifacts

### 15.1 Processed data

| File | Important columns / meaning |
|---|---|
| `entities.csv` | `entity_id`, `name`, `entity_type`, `database`, `normalized_id` |
| `triples.csv` | triple IDs, evidence count, PMIDs, years, max/mean score, source relation, split |
| `evidence.csv` | one retained PMID extraction per row |
| `train.tsv`, `valid.tsv`, `test.tsv` | headerless ID triples for models |
| `*_readable.tsv` | headerless human-readable names for inspection |
| `manifest.json` | provenance, thresholds, counts, signatures, seed, triple hash |

### 15.2 Per-model evaluation

`test_ranks.csv` contains:

```text
head, relation, tail, side, rank
```

`side` distinguishes head and tail queries. `metrics.json` adds model identity,
protocol, metrics, graph hash, device, and model-specific metadata.

### 15.3 Candidate files

`results/nodepiece/candidate_scores.csv` and
`results/ultra/candidate_scores.csv` contain the shared candidate keys plus each
model's raw score and global rank.

`candidate_comparison_all.csv` adds:

- model-specific scores and ranks;
- model-specific rank percentiles;
- consensus score;
- top-decile agreement flag and its explicit definition;
- human-readable head/tail labels;
- `Predicted Missing Link` status;
- direct-Alzheimer flag; and
- Alzheimer-neighborhood flag.

`top10_missing_links.csv` and `top10_direct_alzheimer.csv` preserve the same
columns plus `consensus_rank`.

### 15.4 Supporting outputs

| File | Purpose |
|---|---|
| `model_metrics.csv` | Direct model comparison table. |
| `graph_statistics.csv` | Compact graph/entity/split counts. |
| `known_vs_predicted.csv` | Explicit status examples. |
| `report_manifest.json` | Candidate count, absence/schema checks, agreement count, figure count. |
| `report/results.tex` | Booktabs-ready metrics and Top-10 tables. |
| `references.bib` | BibTeX entries for NodePiece, ULTRA, and PubTator3. |

## 16. Visualizations

### 16.1 Knowledge graph

![Knowledge graph](results/figures/knowledge_graph.png)

The left panel uses a seeded NetworkX spring layout for all 100 entities and
259 triples. Node color represents entity type, and size increases with graph
degree; Alzheimer disease is emphasized. Labels are limited to Alzheimer
disease and high-degree nodes to reduce clutter.

The right panel shows Alzheimer disease plus up to 34 highest-degree direct
neighbors. It is a visual summary, not the exact 66-entity closed neighborhood
used by candidate filtering.

### 16.2 Metric plot

![Metric plot](results/figures/link_prediction_metrics.png)

The grouped bars show MRR and Hits@1/3/10. MR is excluded from the plot because
its scale and lower-is-better direction differ from the other metrics; it
remains in the tables.

### 16.3 NodePiece PCA

![NodePiece PCA](results/figures/nodepiece_embeddings.png)

PCA maps 64-dimensional discovery embeddings to two dimensions. Selected
well-known entities are annotated. The figure is descriptive only.

### 16.4 Rank agreement

![Rank agreement](results/figures/candidate_rank_agreement.png)

This log-log plot contains Alzheimer-neighborhood candidates. Lower ranks are
better; the diagonal indicates equal rank. Red points are the consensus
Top-10. Their distance from the diagonal shows that good consensus does not
require identical model ranks.

## 17. Tests and validation

The suite currently contains nine tests.

### Graph tests

- the frozen graph passes all validation invariants;
- it has exactly 100 entities with the 40/30/30 type balance;
- evidence rows are at least as numerous as triples;
- all selected genes have taxonomy ID 9606; and
- every triple follows a declared relation signature.

### Evaluator tests

- another known positive is filtered before rank calculation; and
- candidate enumeration excludes known triples and respects type signatures.

### Result tests

- all primary Top-10 rows are absent, schema-valid, and model-agreed;
- NodePiece and ULTRA score exactly the same 13,451 candidates;
- both evaluate exactly 74 queries;
- model artifacts record the frozen graph hash and full-graph discovery regime;
  and
- exported entity/relation embedding arrays match their index files and expected
  shapes.

Run tests with:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
.\.venv\Scripts\python.exe -m pytest thinh\tests -q
```

The expected result is `9 passed`.

## 18. Reproduction

### 18.1 Recorded environment

| Component | Version / hardware |
|---|---|
| Operating system | Windows with PowerShell |
| Python | 3.10 |
| PyTorch | 2.5.1 + CUDA 12.4 |
| PyTorch Geometric | 2.6.1 |
| PyKEEN | 1.11.1 |
| GPU | NVIDIA RTX A2000, 8 GB |
| Full runtime | approximately eight minutes |

The package accepts Python 3.10 or 3.11, but the recorded run used 3.10.

### 18.2 One-time installation

From the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
.\.venv\Scripts\python.exe -m pip install -e ".\thinh[test]"
.\thinh\scripts\setup_ultra.ps1
```

CPU execution is possible with matching CPU PyTorch/PyG wheels, but it is not
the recorded environment and will be slower.

### 18.3 Full run

```powershell
.\thinh\scripts\run_pipeline.ps1
```

The script performs, in order:

1. optional source refresh;
2. graph build;
3. graph validation;
4. NodePiece evaluation and discovery;
5. ULTRA evaluation and discovery;
6. combined table/figure/LaTeX generation; and
7. tests.

### 18.4 Individual commands

```powershell
$kg = ".\.venv\Scripts\opengap-kg.exe"
& $kg build
& $kg validate
& $kg nodepiece --epochs 300 --device auto
& $kg ultra --device auto --batch-size 64
& $kg report
```

Refresh the live NCBI inputs with:

```powershell
.\thinh\scripts\run_pipeline.ps1 -RefreshSources
```

A refresh intentionally changes dataset provenance and may change all
downstream hashes, counts, splits, metrics, and candidates.

### 18.5 Smoke test

A short NodePiece code-path test should use a separate output directory:

```powershell
.\.venv\Scripts\opengap-kg.exe nodepiece --epochs 2 --output .\thinh\results_smoke\nodepiece
```

Two-epoch metrics are not comparable to the reported 300-epoch experiment and
must not overwrite checked results.

## 19. Limitations and threats to validity

### 19.1 Data validity

- The original PubMed retrieval query, fetch date, and selection rule are not
  yet documented.
- The 219-paper corpus is small compared with the Alzheimer literature.
- PubTator3/BioREx annotations are automated and can contain normalization,
  direction, and relation errors.
- Confidence $\ge0.80$ reduces but does not eliminate extraction noise.
- `Chemical` is renamed `Drug`, although not every chemical is an approved
  drug.
- Correlation labels do not establish intervention, causality, treatment, or
  mechanism.
- Publication frequency and well-studied entities can dominate the graph.

### 19.2 Graph-construction validity

- Entity selection explicitly favors weighted degree, evidence, and Alzheimer
  proximity, causing topicality and hub bias.
- The selection graph is an undirected simple projection; parallel relation
  types between an entity pair collapse for selection degree.
- Only three entity types and eight extracted relations are represented.
- Rare relations have one or six examples and cannot support reliable
  relation-specific evaluation.
- No curated ontology hierarchy, synonym audit, or manual edge verification is
  incorporated.

### 19.3 Evaluation validity

- Only one deterministic split and one seed are reported.
- Thirty-seven test triples are too few for stable architecture comparisons.
- Two queries from the same triple are statistically related.
- The validation set is not used for tuning or early stopping.
- Evaluation ranks all entity types, while discovery applies schema types; this
  is a deliberate but imperfect protocol mismatch.
- No uncertainty interval, repeated split, temporal split, or external test
  graph is reported.
- Random expectation is analytical; explicit random and frequency controls are
  not trained baselines.

### 19.4 Model validity

- NodePiece can overfit a 198-triple graph and uses a fixed final epoch rather
  than validation selection.
- DistMult has a symmetric scoring limitation.
- ULTRA is not biomedical-fine-tuned, so its pretrained reasoning patterns may
  transfer poorly to these semantics.
- NodePiece and ULTRA use different learning regimes, so the comparison is not
  a controlled architecture ablation.
- A standalone DistMult baseline is absent, so the gain attributable to
  NodePiece tokenization cannot be isolated.

### 19.5 Candidate validity

- Absence is checked only against this graph snapshot.
- The generator cannot propose unseen relation types, new entities, or type
  signatures outside the declared schema.
- Scores are uncalibrated logits and provide no probability or uncertainty.
- Consensus gives equal model weight without validation-based weighting.
- Overall model rank correlation is low, and the agreement threshold is a broad
  top decile.
- The downregulation-heavy Top-10 conflicts with zero relation-specific
  Hits@10 on held-out `downregulates` queries.
- No external literature, curated database, temporal, or expert novelty review
  has yet been performed.

## 20. Recommended next steps

### Highest priority: validate candidates

1. Search each Top-10 exact triple in PubMed and curated databases.
2. Separate candidates into already known elsewhere, supported indirectly,
   contradicted, and genuinely unsupported.
3. Preserve evidence snippets, PMID provenance, and reviewer decisions.
4. Ask blinded domain experts to rate plausibility and usefulness.

### Establish real baselines

1. Uniform random and degree/frequency ranking.
2. Standalone DistMult using the same split and negatives.
3. TransE and ComplEx.
4. A simple relational GNN.
5. If feasible, a biomedical KG-pretrained model.

### Strengthen evaluation

1. Repeat several seeds and stratified splits.
2. Prefer a temporal split: train on older evidence and predict later links.
3. Report mean, standard deviation, and confidence intervals.
4. Report type-constrained and full-entity metrics side-by-side.
5. Report per-relation metrics only when sample size is adequate.
6. Tune epochs and hyperparameters using validation, never test.

### Improve data and graph quality

1. Complete corpus search-query and selection provenance.
2. Increase corpus coverage or integrate curated Alzheimer KGs.
3. Manually audit a sample of normalized entities and relations.
4. Preserve more precise causal/experimental relation semantics.
5. Reduce hub bias or report degree-controlled evaluation.
6. Version every refreshed raw snapshot and processed graph hash.

### Improve candidate fusion

1. Calibrate each model on validation data when sufficient.
2. Learn or justify fusion weights instead of assuming 50/50.
3. Add uncertainty and disagreement columns.
4. Compare Borda fusion with reciprocal-rank fusion and Pareto selection.
5. Require relation-specific competence before promoting candidates of that
   relation.

## 21. Suggested report structure

A written report can follow this order:

1. **Research objective:** use graph structure to prioritize absent biomedical
   links for evidence review.
2. **Dataset:** 219 papers, PubTator3/BioREx, taxonomy filtering, fixed
   snapshots, provenance limitation.
3. **Graph construction:** normalization, relation mapping, evidence
   aggregation, selection score, 100/259/419 graph.
4. **Methods:** candidate-set equation, NodePiece tokenization/DistMult/loss,
   ULTRA two-level zero-shot reasoning.
5. **Experimental design:** relation-stratified split, training coverage,
   filtered full-entity ranking, two-phase evaluation/discovery.
6. **Metrics:** MR, MRR, Hits@K, exact filtered random expectation.
7. **Candidate fusion:** shared universe, model ranks, percentile consensus,
   neighborhood and direct filters.
8. **Results:** overall and relation-level metrics, Top-10 tables, figures.
9. **Discussion:** NodePiece signal, modest ULTRA transfer, low model
   correlation, downregulation warning, limits.
10. **Future work:** external validation, baselines, temporal evaluation,
    uncertainty, expert review.

Recommended claim:

> This work establishes a reproducible end-to-end proof of concept for
> literature-derived biomedical graph construction and two-model candidate-gap
> prioritization. NodePiece shows useful structural signal and ULTRA modest
> zero-shot transfer, but the small test set and lack of external validation
> mean the ranked links remain hypotheses rather than discoveries.

Claims to avoid:

- “The model discovered a new treatment.”
- “Both models confirmed the biological mechanism.”
- “The candidate is novel because it is missing.”
- “NodePiece is universally better than ULTRA.”
- “A high consensus score is a probability of truth.”

## References

The module's BibTeX file is [references.bib](references.bib). Core sources are:

- Galkin et al., **NodePiece: Compositional and Parameter-Efficient
  Representations of Large Knowledge Graphs**, ICLR 2022.
- Galkin et al., **Towards Foundation Models for Knowledge Graph Reasoning**
  (ULTRA), ICLR 2024.
- Wei et al., **PubTator 3.0: an AI-powered literature resource for unlocking
  biomedical knowledge**, *Nucleic Acids Research*, 2024.

The official model identities used by this module are also recorded in
`results/nodepiece/metrics.json`, `results/ultra/metrics.json`, and
`external/ultra.lock`.
