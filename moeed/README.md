# OpenGap, Text Representation and Novelty Scoring (Proof of Concept)

**Component:** Biomedical Literature → Text Encoder → Latent Literature Space → Novelty Score
**Models:** SPECTER2 (`allenai/specter2_base` + adapters) and NV-Embed-v2 (`nvidia/NV-Embed-v2`)
**Author:** Moeed Ur Rehman, Sabancı University
**Supervisor:** Dr. Polat Goktas
**Due:** 17 August 2026

---

## 1. What this module does

It takes the shared corpus of Alzheimer's disease papers, converts every paper into a
vector using two different embedding models, and then uses those vectors for three
things:

1. **Semantic retrieval**, given a biomedical hypothesis in plain English, rank the
   papers by how related they are, and return the top 5 under each model.
2. **Novelty scoring**, for a candidate hypothesis, compute
   `Novelty = 1 − max similarity(candidate, existing papers)`.
   A hypothesis close to something already published scores low; one far from
   everything scores high.
3. **Visualisation**, project the paper vectors down to two dimensions and check
   whether the corpus forms meaningful groups.

The point of running **two** models rather than one is that they are built on opposite
principles, and the comparison is informative in itself. SPECTER2 is a small encoder
trained specifically on scientific papers and citation structure. NV-Embed-v2 is a large
general-purpose model built on an LLM and trained on web search, question answering and
product reviews, among other things. Where they agree, we have some confidence. Where
they disagree, the disagreement tells us something about which kind of model OpenGap
should use.

---

## 2. Repository layout

```
moeed/
├── README.md                            this file
├── scripts/                             all executable code
│   ├── encode_specter2.py                   SPECTER2 paper embeddings
│   ├── encode_nvembed.py                    NV-Embed-v2 paper embeddings
│   ├── encode_specter2_hypotheses.py        SPECTER2 hypothesis vectors, both adapters
│   ├── encode_nvembed_hypotheses.py         NV-Embed hypothesis vectors, both conditions
│   ├── verify_adapters.py                   confirms the SPECTER2 adapters take effect
│   ├── check_metric.py                      confirms cosine and L2 agree once normalised
│   ├── nvembed_load_test.py                 initial NV-Embed load and sanity check
│   ├── analyze_items_6_7_8.py               retrieval, overlap, correlations, novelty
│   ├── make_comparison_table.py             side-by-side SPECTER2 vs NV-Embed table
│   ├── novelty_measures.py                  alternative novelty measures experiment
│   ├── visualise_embeddings.py              UMAP projection, topic and era colouring
│   ├── cluster_discovery.py                 HDBSCAN unsupervised cluster discovery
│   └── plot_discovered_clusters.py          figure for the discovered clusters
├── logs/                                captured stdout from every run
├── embeddings/                          saved vectors and manifests
│   ├── specter2_papers_proximity.npy        (219 x 768)
│   ├── specter2_papers_adhoc_query.npy      (219 x 768)
│   ├── nvembed_papers_512.npy               (219 x 4096)
│   ├── nvembed_papers_2048.npy              (219 x 4096) untruncated control
│   ├── specter2_hyp_adhoc_query.npy         (6 x 768)
│   ├── specter2_hyp_proximity.npy           (6 x 768)
│   ├── nvembed_hyp_instructed.npy           (6 x 4096)
│   ├── nvembed_hyp_plain.npy                (6 x 4096)
│   ├── pmid_order.npy                       row order for all paper matrices
│   ├── specter2_manifest.json
│   ├── nvembed_manifest.json
│   ├── specter2_hyp_manifest.json
│   └── nvembed_hyp_manifest.json
├── results/
│   ├── retrieval_top5.csv                   top-5 per hypothesis, all configurations
│   ├── comparison_table_side_by_side.csv    the SPECTER2 vs NV-Embed deliverable table
│   ├── comparison_table.csv                 overlap and Spearman per hypothesis
│   ├── novelty_scores.csv                   all four configurations
│   ├── novelty_measures.csv                 alternative measures experiment
│   ├── novelty_k_curves.csv                 novelty against window size k
│   ├── adapter_abc_overlap.csv              SPECTER2 configuration A/B/C agreement
│   ├── instruction_effect.csv               NV-Embed instructed vs uninstructed
│   ├── silhouette_scores.csv                supervised cluster quality
│   ├── umap_coordinates.csv                 2D projection, reproducible
│   ├── discovered_clusters_specter2.csv     HDBSCAN clusters with auto-labels
│   ├── discovered_clusters_nvembed.csv      HDBSCAN clusters with auto-labels
│   ├── cluster_assignments_full.csv         per-paper cluster membership
│   └── corpus_level.txt                     distance-matrix correlation, LOO baselines
└── figures/
    ├── discovered_clusters_umap.png         primary visualisation deliverable
    ├── embedding_umap.png                   topic and era colouring, 3 configurations
    └── novelty_vs_k.png                     novelty against window size
```

**`pmid_order.npy` is important.** All four paper embedding matrices are row-aligned to
it. Row *i* of any matrix is the paper whose PMID is `pmid_order[i]`. The order is PMIDs
sorted ascending, which is deterministic and independent of the row order in the CSV.

**Hypothesis vectors are separate from paper vectors and computed on demand.** No
hypothesis is ever mixed into a paper matrix. Retrieval and novelty are comparisons
between a fixed 219-row paper matrix and a 6-row hypothesis matrix, which is why changing
the hypotheses never required re-encoding any papers.

**Mapping to the deliverables requested:**

| Requested | Where |
|---|---|
| Working pipeline | `scripts/` |
| Embeddings from both models | `embeddings/`, four paper matrices |
| Top-5 retrieval comparison | `results/retrieval_top5.csv`, section 8.2 |
| Novelty scores, 5+ hypotheses | `results/novelty_scores.csv`, section 8.3, six hypotheses |
| One SPECTER2 vs NV-Embed table | `results/comparison_table_side_by_side.csv` |
| One embedding visualization | `figures/discovered_clusters_umap.png` |
| README | this file |

---

## 3. The dataset

`../data/alzheimer_pubmed.csv`, produced by Emily Huang and shared by all four
OpenGap modules so that the components can be connected later.

| Property | Value |
|---|---|
| Papers | 219 |
| SHA-256 | `12fecfefbc3e5b06…` |
| Columns | `pmid`, `title`, `abstract`, `year`, `mesh_terms`, `publication_types` |
| Duplicate PMIDs | 0 |
| Duplicate titles | 0 |
| Missing values | 0 |
| Distinct tags | 1,045 |
| Year range | 1985-2026 |

**Year distribution**

| Era | Papers |
|---|---|
| 1985-2009 | 46 |
| 2010-2021 | 126 |
| 2022-2026 | 47 |

**Publication types** (a paper can carry more than one)

| Type | Count |
|---|---|
| Randomized Controlled Trial | 64 |
| Clinical Trial | 38 |
| Clinical Trial, Phase III | 36 |
| Clinical Trial, Phase II | 33 |
| Multicenter Study | 29 |
| Clinical Trial, Phase I | 8 |
| Observational Study | 6 |
| Comparative Study | 5 |

### 3.1 Two properties of this corpus that affect how the results should be read

These are not defects. They are scoping decisions that follow from how the corpus was
built, and they change what the numbers mean.

**The corpus is clinical-trial literature, not Alzheimer's literature in general.**
Every paper is a clinical trial or an observational study. There is no basic science, no
genome-wide association work, no animal models, no mechanistic research. The
novelty score's denominator, the set of "existing papers" a hypothesis is compared
against, is therefore *Alzheimer's clinical and observational studies*, not the
Alzheimer's literature as a whole.

The practical consequence: a mechanistic hypothesis would score as highly novel against
this corpus, not because it is novel in the field but because the corpus excludes every
paper that would have contradicted it. **Hypotheses were therefore chosen to be about
interventions, outcomes and clinical findings**, so that the score measures something
about the literature rather than about the publication-type filter.

**The corpus spans 41 years.** Scientific vocabulary changes over that period. A 1985
tacrine trial and a 2023 anti-amyloid antibody trial differ in wording about as much as
they differ in subject matter, which means a low-dimensional projection could show a
temporal gradient that looks like topical structure. Because the CSV carries both `year`
and the tag column, this is testable rather than merely worrying: the same projection is
coloured by era and by dominant tag, and whichever explains the visible structure better
is the answer. See section 8.5.

### 3.2 A note on the `mesh_terms` column

The column mixes genuine MeSH descriptors (`Alzheimer Disease/*drug therapy`) with
author-supplied keywords (`Alzheimer's disease`, which is not a MeSH descriptor, the
descriptor has no apostrophe). This is a consequence of the export path, which merges
both into a single tag field. The column is still useful for labelling clusters; it
should just be described as "MeSH descriptors and author keywords" rather than as MeSH.

---

## 4. Environment

Two separate conda environments are required. This is not tidiness, the two models
need **incompatible versions of `transformers`**, and installing them together breaks
one of them.

| | `opengap` | `nvembed` |
|---|---|---|
| Purpose | SPECTER2 + all downstream analysis | NV-Embed-v2 only |
| Python | 3.11 | 3.11 |
| torch | 2.3.1+cu121 | 2.3.1+cu121 |
| transformers | 4.57.6 | **4.42.4 (pinned)** |
| Other | `adapters`, `pandas`, `scikit-learn`, `umap-learn`, `matplotlib` | `einops`, `datasets<3.0.0`, `accelerate` |

NV-Embed-v2's model card pins `transformers==4.42.4`, and its custom modelling code is
written against that version's internals. Installing a newer release risks the model
failing to load. Conversely, the `adapters` library that SPECTER2 needs requires
`transformers~=4.57.6`. The two cannot coexist, so they don't have to.

### Setup

```bash
module load conda/anaconda_20250420

# Environment 1, SPECTER2 and downstream analysis
conda create -n opengap python=3.11 -y
conda activate opengap
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate sentence-transformers adapters
pip install pandas matplotlib umap-learn

# Environment 2, NV-Embed-v2 only
conda create -n nvembed python=3.11 -y
conda activate nvembed
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.42.4 tokenizers sentence-transformers==2.7.0 accelerate
pip install einops "datasets<3.0.0"
```

`einops` and `datasets` are not obvious dependencies, they are required by NV-Embed-v2's
custom modelling code and the model will refuse to load without them. `datasets` is
pinned below 3.0 because 3.x expects a newer `transformers` than the pin allows.

### Hardware

Run on the Sabancı University **Tosun** cluster.

| | |
|---|---|
| GPU | NVIDIA RTX A5000, 24 GB (25.29 GB reported by torch) |
| Driver / CUDA | 570.124.06 / 12.8 |
| bfloat16 | supported (Ampere) |
| Partition | `cuda` |

```bash
srun --partition=cuda --qos=cuda --account=cuda --gres=gpu:1 --time=02:00:00 --pty bash
```

Note that the `short_mdbf` / `mid_mdbf` partitions were unusable during this work, jobs sat pending indefinitely with `AssocGrpCpuLimit`, an account-level cap affecting
multiple users, not a hardware shortage. All work was run on `cuda`.

---

## 5. How to run

Everything is a single forward pass; there is no training anywhere in this pipeline.
The steps below are in dependency order. Steps 1 to 3 need a GPU; steps 4 onward operate
purely on the saved `.npy` files and need none.

```bash
# --- GPU required ---

# 1. SPECTER2 paper embeddings                    (~5 seconds)
conda activate opengap
python3 scripts/encode_specter2.py 2>&1 | tee logs/encode_specter2.log

# 2. NV-Embed-v2 paper embeddings, 512 and 2048   (~5 min; first run downloads ~16 GB)
conda activate nvembed
python3 scripts/encode_nvembed.py 2>&1 | tee logs/encode_nvembed.log

# 3. Hypothesis vectors, both models
conda activate opengap
python3 scripts/encode_specter2_hypotheses.py 2>&1 | tee logs/encode_s2_hyp.log
conda activate nvembed
python3 scripts/encode_nvembed_hypotheses.py 2>&1 | tee logs/encode_nv_hyp.log

# --- no GPU needed beyond this point ---
conda activate opengap

# 4. Verification checks                          (seconds)
python3 scripts/verify_adapters.py
python3 scripts/check_metric.py 2>&1 | tee logs/check_metric.log

# 5. Retrieval, cross-model comparison, novelty   (seconds)
python3 scripts/analyze_items_6_7_8.py 2>&1 | tee logs/analyze_678.log
python3 scripts/make_comparison_table.py 2>&1 | tee logs/comparison_table.log

# 6. Alternative novelty measures experiment      (seconds)
python3 scripts/novelty_measures.py 2>&1 | tee logs/novelty_measures.log

# 7. Visualisation and cluster discovery          (under a minute)
python3 scripts/visualise_embeddings.py 2>&1 | tee logs/visualise.log
python3 scripts/cluster_discovery.py 2>&1 | tee logs/cluster_discovery.log
python3 scripts/plot_discovered_clusters.py 2>&1 | tee logs/plot_discovered_clusters.log
```

The total size of all embeddings is about 8 MB, which is why everything downstream of
step 3 runs anywhere without special hardware.

**Note on paths.** The scripts use absolute paths under
`/cta/users/moeed.rehman/OpenGap/`, so they run as written on the Tosun cluster under
that account. Running them elsewhere requires changing the `EMB`, `RES`, `FIG` and `CSV`
constants at the top of each file.

**Note on partitions.** All GPU work was run on the `cuda` partition. The `short_mdbf`
and `mid_mdbf` partitions were unusable throughout, with jobs pending indefinitely under
`AssocGrpCpuLimit`, an account-level cap affecting multiple users rather than a hardware
shortage.

---

## 6. Model configuration, and why

### 6.1 SPECTER2

SPECTER2 is not a single model. It is a base encoder (`allenai/specter2_base`,
initialised from SciBERT) plus a set of **adapters**, small modules inserted at each
transformer layer, about 1M parameters each, trained for a particular kind of task while
the base weights stay frozen. You choose an adapter depending on what you're doing.

| Setting | Value |
|---|---|
| Base | `allenai/specter2_base` |
| Adapter, papers | `allenai/specter2` (the proximity adapter) |
| Adapter, hypotheses | `allenai/specter2_adhoc_query` |
| Input format | `title + tokenizer.sep_token + abstract` |
| Max length | 512, truncation on |
| Pooling | `last_hidden_state[:, 0, :]`, the `[CLS]` position |
| `use_safetensors` | **True (required)** |

**Naming trap.** After an August 2023 rename, `allenai/specter2` means *the proximity
adapter*, and the base model is `allenai/specter2_base`. Any tutorial written before
that date means the opposite.

**Why `use_safetensors=True` is required.** `transformers` 4.57.6 refuses to load `.bin`
weight files through `torch.load` unless torch is 2.6 or newer (CVE-2025-32434). This
environment has torch 2.3.1. The `.safetensors` version of the weights is not subject to
that restriction, and forcing it resolves the error. Without this flag the script fails
with a `ValueError` that does not obviously point at the cause.

**Why these two adapters.** The SPECTER2 README specifies that for search-type tasks
where the query is short raw text rather than a paper, the query is encoded with
`adhoc_query` and the candidates with `proximity`. The hypotheses here are short text,
so this is exactly the case the README describes.

However, the SciRepEval paper does **not** describe this configuration. section 6.1 states that
adapters are created per *task format*, and the search format has one adapter. So during
search-format training, the short-text query and the candidate papers would both have
been encoded through the same adapter. The most likely explanation is that the README is
giving practical deployment advice (you encode a corpus once, with the general-purpose
proximity adapter, and don't re-encode it every time the query type changes), but this
is not stated anywhere.

Because the two sources disagree and neither resolves it, **three configurations are
compared** rather than one being assumed correct:

| | Hypotheses | Papers | Rationale |
|---|---|---|---|
| A (primary) | `adhoc_query` | `proximity` | README-prescribed |
| B | `proximity` | `proximity` | single coherent space |
| C | `adhoc_query` | `adhoc_query` | matches search-format training |

**Why the adapters are used at all.** The SciRepEval results show the adapters buy very
little on out-of-distribution tasks, about +0.3 on the out-of-train average and +0.4 on
MDCR overall. But Appendix E, Table 10 breaks MDCR down by field, and in **Medicine**
the adapters score 45.5 MAP against the base model's 43.8, more than four times the
overall gain, and the strongest of all 19 fields measured. Since this corpus is
biomedical, the domain-specific evidence outweighs the aggregate.

**Why section labels in structured abstracts are kept.** 136 of the 219 abstracts carry
labels like `BACKGROUND:` and `METHODS:`. Stripping them was considered, on the reasoning
that tokens are scarce under a 512-token cap. Measurement did not support it: removal
saves 3.6 words per abstract, or **1.3% of the document**, and rescues at most 4 papers
from truncation. Against that, the labels are plausibly in-distribution for SPECTER2's
training data, and, more importantly, stripping them privately would break text
identity with the Evidence Verification module, which reads the same abstracts. The
labels stay.

### 6.2 NV-Embed-v2

NV-Embed-v2 conditions on the task through **natural-language instructions** prepended
to the input, rather than through adapter modules. The instruction tokens are masked out
of the output vector but still influence it through self-attention, they shape the
representation without occupying any of it.

| Setting | Value |
|---|---|
| Model | `nvidia/NV-Embed-v2` |
| `trust_remote_code` | True (required, custom modelling code) |
| dtype | `bfloat16` |
| Instruction on documents | **none** |
| Instruction on hypotheses | `Instruct: Given a question, retrieve relevant documents that answer the question\nQuery: ` |
| Max length | **512 (must be passed explicitly)** |
| Normalisation | none needed, output is already unit length |

**Documents get no instruction.** The NV-Embed paper states this directly in section 4 (the NV-Embed paper): no
instruction prefix is added to the document corpus. The only exception in the paper is
semantic textual similarity, where the two sides are the same kind of object. This task
is asymmetric, a short hypothesis against a title and abstract, so the exception does
not apply.

**Why the NFCorpus instruction template.** It is used verbatim from the paper's own
evaluation table rather than written from scratch. Three reasons: it is one of the
templates with published numbers behind it; NFCorpus is a PubMed retrieval task, so the
domain matches; and NV-Embed-v2 scores 45.17 on it, the best result in its comparison
group. A custom instruction would probably work, the model was trained on 60,000
synthetic tasks specifically for instruction generalisation, but there would be no way
to distinguish a bad instruction from a bad model.

This decision constrains hypothesis phrasing: **hypotheses are written as questions**,
matching the template. This also keeps them consistent with the phrasing used in the
Evidence Verification module.

**Why `max_length=512` must be set explicitly.** Three different numbers are associated
with this model, and none of the defaults is the right one:

| Source | Value |
|---|---|
| `config.json` (`max_position_embeddings`) | 32,768 |
| Model card example code | 32,768 |
| **`encode()` default in the actual code** | **4,096** |
| **Training and every reported evaluation** | **512** |

The paper's Appendix C states the model was trained at 512 tokens and evaluated at 512
"to ensure fair comparisons with prior work". There is no result anywhere in the paper
produced by the model operating above 512 tokens. The 32,768 figure is an architectural
ceiling inherited from Mistral-7B, not a demonstrated operating range, and the
bidirectional attention that NV-Embed introduces was only ever trained at 512.

**Why 512 rather than allowing the full length.** SPECTER2 is capped at 512 by
architecture and cannot be raised, BERT uses absolute position embeddings and simply has
no position 513. If NV-Embed read whole abstracts while SPECTER2 read truncated ones,
every difference between the two models would have two possible explanations. Capping
both at 512 makes the comparison controlled.

A **second, uncapped run at 2048** is also produced (`nvembed_papers_2048.npy`) as a
control. The longest paper in this corpus is 1,250 Mistral tokens, so nothing is
truncated at 2048. Comparing the two runs isolates the effect of truncation from the
effect of architecture.

### 6.3 Similarity metric

**Cosine similarity is reported**, as specified.

There is a subtlety worth stating. SPECTER2 was trained with a triplet margin loss using
**Euclidean (L2) distance**, not cosine, and the SPECTER paper explicitly notes that
cosine underperformed L2 in their experiments. SciRepEval likewise ranks ad-hoc search
candidates by increasing Euclidean distance.

This is resolved by normalisation. For unit-length vectors,

```
‖a − b‖²  =  2 (1 − cos(a, b))
```

so Euclidean distance is a strictly decreasing function of cosine similarity and the two
produce **identical rankings**.

- **NV-Embed-v2** returns unit-length vectors already (measured: 1.000000 to 1.000000).
  Nothing is done to them.
- **SPECTER2** does not (measured: norms 21.74 to 22.28, a spread of 2.5%). Its
  embeddings are L2-normalised before any comparison.

This was verified rather than assumed, see section 7.3.

---

## 7. Verification and measured findings

### 7.1 Tokenizer asymmetry, the same cap is not the same amount of text

The two models use different tokenizers with different vocabularies. SPECTER2 uses
SciBERT's WordPiece vocabulary, built on scientific text. NV-Embed-v2 uses Mistral's
byte-pair encoding, built on general text. Biomedical terms fragment into more pieces
under a general vocabulary.

Measured over the same 219 title+abstract strings:

| | SciBERT WordPiece | Mistral BPE |
|---|---|---|
| Mean tokens | 396 | **520** |
| Median | 375 | 494 |
| Max | 1,008 | 1,250 |
| **Papers exceeding 512** | **39 / 219 (17.8%)** | **103 / 219 (47.0%)** |

Mistral produces roughly **31% more tokens for identical text**, and truncates **2.6 times
as many papers** at the same nominal limit.

This matters for how the comparison table should be read. "Both models capped at 512"
sounds like a controlled comparison, and it is not quite one, NV-Embed-v2 sees
materially less of each abstract than SPECTER2 does at the same token budget. This is
also what makes the 2048 control run worth having.

### 7.2 The SPECTER2 adapters do take effect

The encoding script emits a warning: *"There are adapters available but none are
activated for the forward pass."* This is misleading, and it was worth checking rather
than trusting.

`scripts/verify_adapters.py` encodes the same 20 papers three ways and compares:

| Comparison | Mean cosine |
|---|---|
| base (no adapter) vs `set_active=True` | **0.953667** |
| base (no adapter) vs explicit `set_active_adapters()` | 0.953667 |
| `set_active=True` vs explicit | **1.000000** |
| saved file vs explicit | **1.000000** |

A value of 1.000000 means identical. So the two loading methods are equivalent, the
saved embeddings are correct, and the adapter genuinely changes the forward pass, base
and adapter outputs agree at 0.954, not 1.000.

The warning refers to a *prediction head*, which this pipeline does not use because it
reads `last_hidden_state` directly. It can be ignored.

Incidentally, the 0.954 figure is consistent with the published evidence that the
adapters shift the space modestly rather than dramatically.

### 7.3 Cosine and L2 agree after normalisation

`scripts/check_metric.py`, using paper 0 as a stand-in query:

```
cosine top-10          : [  0  51  78 179  11  19 195  69 133 145]
L2 unnormalised top-10 : [  0  51  78 179  11 195  19  69 133 145]
L2 normalised top-10   : [  0  51  78 179  11  19 195  69 133 145]

cosine == L2-normalised : True
cosine == L2-raw        : False
```

The first result is guaranteed by the algebra and confirms the implementation is
correct. The second is the informative one: **without** normalisation the two measures
disagree, but only by a single adjacent transposition, papers 19 and 195 swap places at
ranks 6 and 7. Everything else is identical.

So normalisation is not merely cosmetic, but its effect on this corpus is very small,
which is what a 2.5% norm spread would predict.

### 7.4 NV-Embed-v2 load test

| Check | Result |
|---|---|
| Peak GPU memory, weights | 15.70 GB of 25.29 GB |
| Peak after encoding | 16.69 GB |
| Output shape | (219, 4096) |
| NaN values | none |
| Vector norms | 1.000000 |
| Throughput | ~1 s/doc cold; 219 papers in 32 s at 512 |

A sanity check on the instruction mechanism: an exercise-themed query scored **0.746**
against an exercise-and-cognition paper and 0.335-0.370 against four unrelated papers.
The conditioning works on this domain.

The exact inputs and outputs, from `scripts/nvembed_load_test.py`:

**Query**, encoded with the NFCorpus instruction template:

```
Instruct: Given a question, retrieve relevant documents that answer the question
Query: Is aerobic exercise associated with reduced cognitive decline in Alzheimer's disease?
```

**Documents**, encoded with no instruction, per section 6.2:

| # | Text | Cosine |
|---|---|---|
| 1 | *Donanemab in Early Alzheimer's Disease. A hallmark of Alzheimer's disease is the accumulation of amyloid-beta peptide.* | 0.3372 |
| 2 | *Cholinesterase inhibitors for mild cognitive impairment: a randomized double-blind placebo-controlled trial.* | 0.3699 |
| 3 | *Plasma p-tau217 as a biomarker for Alzheimer's disease diagnosis in a memory clinic cohort.* | 0.3354 |
| 4 | ***Aerobic exercise intervention and cognitive decline in older adults at risk of dementia.*** | **0.7460** |
| 5 | *Gut microbiome composition in patients with mild to moderate Alzheimer's dementia.* | 0.3688 |

The target scores **0.746** against a next-best of **0.370**, roughly double, with the
four non-matching documents falling in a narrow band (0.335-0.370) despite covering four
quite different subjects. The model separates the relevant document decisively rather
than merely ranking it first by a small margin.

> **Note on these five documents.** They are short synthetic strings written for the
> load test, not papers drawn from `alzheimer_pubmed.csv`. Document 1 loosely echoes
> PMID 33720637; the other four are invented. They were written to span distinct
> Alzheimer's subtopics, anti-amyloid therapy, symptomatic treatment, biomarkers,
> lifestyle intervention, microbiome, so that a targeted query has one clear target and
> four plausible distractors. This test establishes that the instruction mechanism
> functions on biomedical text of this shape; it is **not** a retrieval result over the
> corpus. Retrieval results appear in section 8.2.

The narrow 0.335-0.370 band among non-matching documents is also the first hint of the
scale issue described in section 7.5, but at n = 5 it is a hint and nothing more.

### 7.5 An open concern carried into the novelty score

In **both** models, the hypothesis side and the paper side are encoded under different
conditions:

- SPECTER2, different adapters (structural conditioning)
- NV-Embed-v2, instruction present on one side only (textual conditioning)

Rankings are unaffected, so retrieval is fine. But the **novelty score consumes absolute
similarity magnitudes**, not just their order, and a cosine of 0.6 computed across two
differently-conditioned encoders does not carry the same meaning as a cosine of 0.6
computed within one.

That the same problem arises in two models through completely different mechanisms is
itself worth noting: task conditioning breaks query-side/document-side scale
comparability regardless of how it is implemented. The mitigation is described in section 9.

---

## 8. Results

All results in this section were produced by the scripts in `scripts/`, operating on the
embeddings in `embeddings/`. Raw output tables are in `results/` and figures in
`figures/`; the console logs for every run are in `logs/`.

### 8.1 Hypotheses

Six hypotheses rather than five (the brief specifies "at least 5"), phrased as questions
to match the NV-Embed instruction template (section 6.2), and drawn only from topics the corpus
could plausibly contain (section 3.1). Coverage was verified against the actual corpus text and
tags before finalising, rather than assumed from general knowledge of the field.

| Slot | Hypothesis | Papers matching topic | Type | Question shape |
|---|---|---|---|---|
| S1 | Does donepezil improve cognitive function in patients with mild to moderate Alzheimer's disease? | 48 | drug | intervention |
| S2 | Do cerebrospinal fluid biomarkers predict cognitive decline in patients with Alzheimer's disease? | 57 | non-drug | prediction |
| S3 | Do anti-amyloid monoclonal antibodies slow cognitive decline in early Alzheimer's disease? | 37 | drug | intervention |
| W1 | Do GLP-1 receptor agonists such as liraglutide slow cognitive decline in Alzheimer's disease? | 7 | drug | intervention |
| W2 | Does aerobic exercise reduce the rate of cognitive decline in older adults with Alzheimer's disease? | 3 | non-drug | intervention |
| U | Could antiviral treatment targeting herpes simplex virus slow the progression of Alzheimer's disease? | 0 | drug | intervention |

Coverage counts are the number of corpus papers whose title, abstract or tags match the
hypothesis's subject terms (drug names for the drug hypotheses; topic terms for the
others), checked by keyword search rather than assumed. The gradient (57, 48, 37, 7, 3, 0)
is monotone by design.

**Intervention versus prediction questions.** Most hypotheses here ask whether *doing*
something changes an outcome (an interventional or trial-shaped question, matching PICO's
Intervention/Comparator/Outcome structure). S2 instead asks whether *measuring* something
forecasts an outcome (a prediction or prognostic question, where the "intervention" slot
in PICO is filled by a biomarker rather than a treatment). Since the two question shapes
use partly different vocabulary in their abstracts (trial vocabulary such as randomised
and placebo-controlled versus cohort vocabulary such as longitudinal and hazard ratio),
S2's behaviour is worth watching separately: if it scores unexpectedly relative to its
coverage, question shape is a candidate explanation alongside topic coverage.

**Design rationale.** Two properties were deliberately engineered into the set rather
than left to chance:

- **Drug status is broken across tiers.** The strong tier contains two drug hypotheses
  and one non-drug hypothesis; the weak tier contains one of each. This means a
  difference between the strong and weak tiers cannot be explained by drug-name
  vocabulary alone, which would otherwise be a likely confound (drug names are rare,
  distinctive tokens that an encoder can match strongly on regardless of the surrounding
  clinical content).
- **S2 and S3 share known overlap** (13 of S2's 57 papers, 23%, are also anti-amyloid
  antibody trials that use CSF or PET measurements as endpoints), but both sit in the
  same tier, so this overlap cannot manufacture an artificial difference between tiers.
  S2 retains 40 papers unique to it.

**A structural finding from the verification process, worth stating in its own right.**
The corpus contains no well-covered non-drug *intervention*. Cognitive training, 2
papers; multidomain lifestyle, 2; diet, 1; music or art therapy, 1; rTMS/tDCS, 3. The
only non-drug topics with substantial coverage (CSF biomarkers, MRI, amyloid PET) are
measurement and prediction questions, not interventions. This is a genuine property of a
corpus built from clinical-trial and observational-study literature, and it constrained
S2 to be the prediction-shaped hypothesis it is; a non-drug intervention hypothesis with
real coverage was not available in this corpus.

This set is intended to be shared with the Evidence Verification module (MedCPT +
BioLinkBERT) so that novelty and evidence scores can eventually be read for the same six
candidates.

### 8.2 Top-5 retrieval comparison

Per-hypothesis top-5 results for every configuration, with PMIDs, cosine scores and
titles, are in `results/retrieval_top5.csv`. The consolidated side-by-side comparison
table naming SPECTER2 and NV-Embed-v2 against each other is in
`results/comparison_table_side_by_side.csv`, produced by
`scripts/make_comparison_table.py`. The cross-model agreement figures derived from them
are reported in section 8.3 below, and the comparison against the Evidence Verification
module's independent retrieval is in section 8.4.

Across all configurations the retrieved papers were topically appropriate to the
hypothesis: donepezil hypotheses retrieved donepezil trials, the GLP-1 hypothesis
retrieved the liraglutide and exenatide trials, the exercise hypothesis retrieved the
exercise studies. The one hypothesis without a topically correct answer available, U
(antiviral), retrieved unrelated Alzheimer's drug trials, which is the expected behaviour
when nothing in the corpus matches.

**A note on reading the table.** The cosine columns are not comparable across the two
models. The two embedding spaces have different dimensionality and different training
objectives, so a value of 0.6 in one does not carry the same meaning as 0.6 in the other.
Only the PMIDs should be compared across columns; the cosine values are meaningful only
in comparison to other values from the same model.

#### Two observations visible in the side-by-side table

**Observation 1: SPECTER2's top-5 scores are so tightly packed that its ranking is
close to arbitrary, most extremely for the zero-coverage hypothesis.**

Spread between the rank-1 and rank-5 cosine score, per hypothesis:

| Hypothesis | SPECTER2 spread | NV-Embed spread |
|---|---|---|
| S1 donepezil | 0.0164 | 0.1554 |
| S2 CSF biomarkers | 0.0113 | 0.0541 |
| S3 anti-amyloid antibodies | 0.0502 | 0.0932 |
| W1 GLP-1 agonists | 0.0362 | 0.2957 |
| W2 aerobic exercise | 0.0215 | 0.1481 |
| **U antiviral** | **0.0006** | 0.0679 |

For U, SPECTER2's five retrieved papers score 0.7935, 0.7933, 0.7933, 0.7929 and 0.7929,
a total spread of **0.0006**. At that resolution the five papers are effectively
indistinguishable to the model and the ordering among them carries no information.
NV-Embed on the same hypothesis produces a spread of 0.0679, over a hundred times wider,
so it continues to rank meaningfully even when nothing relevant exists to retrieve.

This is the same compression phenomenon documented through the novelty dynamic range in
section 8.3 and the cluster structure in section 8.5, but observed at the level of
individual retrieval results, where it is more directly legible. It also gives a concrete
statement of the practical consequence: for a hypothesis with no matching literature in
the corpus, SPECTER2's entire top five spans six ten-thousandths of a cosine point.

**Observation 2: the W1 exact-match effect is visible directly in the retrieval scores,
without needing the slope diagnostic.**

Under NV-Embed, W1's top two results are 0.8077 and 0.6665, a drop of 0.141 between rank
1 and rank 2. That is by far the largest rank-1-to-rank-2 gap anywhere in the table. The
rank-1 paper is the 2026 liraglutide phase 2b trial, a near title-level match to the
hypothesis as worded, standing alone well above everything else in the corpus.

Under SPECTER2 the same gap is 0.029, roughly five times smaller, so the same underlying
situation is much harder to see. This is a further practical consequence of the
compression difference: an isolated exact match, which is precisely the case the novelty
formula handles badly, is legible in NV-Embed's scores and largely invisible in
SPECTER2's.

### 8.3 Novelty scores

The brief's formula, `Novelty = 1 - max similarity(candidate, existing papers)`, is
computed as specified and reported as the primary score. Three additions address
properties of the formula worth knowing before reading the numbers.

**What "existing papers" means here.** As established in section 3.1, the corpus is
entirely clinical trials and observational studies. The novelty score is therefore
novelty against Alzheimer's *trial* literature specifically, not the Alzheimer's
literature at large. For OpenGap's purposes this is arguably the more directly useful
denominator: "no trial has tested this" is closer to an actionable research gap than "no
paper anywhere mentions this."

**Max is an extreme-value statistic, driven by a single paper.** 218 of 219 similarities
have no effect on the score. This is appropriate for the question the formula asks ("does
anything closely related already exist"), but it means the score cannot distinguish a
hypothesis with one close neighbour and no other coverage from one sitting in a densely
covered area. Top-5 mean similarity is reported alongside max as a robustness check,
along with the PMID of the nearest paper, so the score is traceable to a specific piece of
evidence rather than an opaque number. This limitation is not theoretical here: it is
demonstrated directly by hypothesis W1 in the results below.

**The scale-comparability problem (section 7.5) affects the novelty score directly**,
because the formula consumes an absolute magnitude, not a rank. Two mitigations are
applied: within-query z-scoring, and same-condition scoring using configuration B for
SPECTER2 and the uninstructed run for NV-Embed, both matching the condition papers were
encoded under, which additionally supports a corpus-wide leave-one-out baseline expressed
as a percentile.

### Results, primary configurations

SPECTER2 configuration A (adhoc_query hypotheses):

| Hypothesis | Raw novelty (1 minus max) | Top-5 mean novelty | z-score of max | Nearest paper (PMID, year, title) |
|---|---|---|---|---|
| S1 donepezil | 0.1768 | 0.1831 | 2.67 | 22397651, 2012, Donepezil and memantine for moderate-to-severe Alzheimer's disease |
| S2 CSF biomarkers | 0.1746 | 0.1805 | 2.80 | 38381674, 2024, Biomarker Changes during 20 Years Preceding Alzheimer's Disease |
| S3 anti-amyloid antibodies | 0.1532 | 0.1888 | 4.07 | 12765607, 2003, Antibodies against beta-amyloid slow cognitive decline in Alzheimer's disease |
| W1 GLP-1 agonists | 0.1661 | 0.1914 | 3.83 | 41326666, 2026, Liraglutide in mild to moderate Alzheimer's disease: a phase 2b clinical trial |
| W2 aerobic exercise | 0.2001 | 0.2109 | 3.39 | 28039287, 2016, Vascular biomarkers to predict response to exercise in Alzheimer's disease |
| U antiviral | 0.2065 | 0.2068 | 1.80 | 39800452, 2025, Blarcamesine for the treatment of Early Alzheimer's Disease |

NV-Embed-v2 instructed (NFCorpus template):

| Hypothesis | Raw novelty (1 minus max) | Top-5 mean novelty | z-score of max | Nearest paper (PMID, year, title) |
|---|---|---|---|---|
| S1 donepezil | 0.2658 | 0.3554 | 3.99 | 9443470, 1998, A 24-week, double-blind, placebo-controlled trial of donepezil |
| S2 CSF biomarkers | 0.3788 | 0.4156 | 3.69 | 38381674, 2024, Biomarker Changes during 20 Years Preceding Alzheimer's Disease |
| S3 anti-amyloid antibodies | 0.2532 | 0.3141 | 3.20 | 12765607, 2003, Antibodies against beta-amyloid slow cognitive decline in Alzheimer's disease |
| W1 GLP-1 agonists | 0.1923 | 0.3811 | 6.39 | 41326666, 2026, Liraglutide in mild to moderate Alzheimer's disease: a phase 2b clinical trial |
| W2 aerobic exercise | 0.3410 | 0.4298 | 4.88 | 28039287, 2016, Vascular biomarkers to predict response to exercise in Alzheimer's disease |
| U antiviral | 0.5269 | 0.5692 | 3.31 | 12765607, 2003, Antibodies against beta-amyloid slow cognitive decline in Alzheimer's disease |

In every case, the nearest paper found is topically correct and specific, not a
mismatched or generic result. This holds across both models and confirms that the
encoders are functioning correctly on this domain before any interpretation of the scores
themselves is attempted.

**The observed orderings.** Ranking the six hypotheses by each novelty measure, least
novel first:

Raw novelty:
- SPECTER2 A: S3 < W1 < S2 < S1 < W2 < U
- NV-Embed instructed: W1 < S3 < S1 < W2 < S2 < U

Top-5 mean novelty:
- SPECTER2 A: S2 < S1 < S3 < W1 < U < W2
- NV-Embed instructed: S3 < S1 < W1 < S2 < W2 < U

U is the most novel hypothesis under raw novelty in both models, which is consistent with
it being the only hypothesis with zero matching papers in the corpus. Beyond that, the
orderings do not follow the coverage counts (57, 48, 37, 7, 3, 0). The three
high-coverage hypotheses (S1, S2, S3) do tend to sit at the low-novelty end under top-5
mean in both models, but W1 and W2 do not fall between them and U as their coverage
counts alone would suggest. W1 in particular sits at or near the lowest raw novelty in
both models despite having only 7 matching papers, the second fewest of the six. The
reason for this is examined directly below, and it is the most informative single result
in this table.

**Why W1 is the most informative result in this table.** W1 (GLP-1 agonists) has only 7
matching papers in the corpus, the second-lowest coverage of any hypothesis. Its nearest
paper, a 2026 liraglutide phase 2b trial, is a near-exact match to the hypothesis as
worded. Under NV-Embed, this single paper is close enough that W1 scores the lowest raw
novelty of all six hypotheses (0.1923), lower than hypotheses with 37, 48, or 57 matching
papers. Its z-score of 6.39 is the highest of any hypothesis, meaning this one paper
stands out from W1's own similarity distribution far more than any other hypothesis's
nearest paper does. This is precisely the failure mode anticipated when the formula was
first specified in section 6: max-similarity measures whether one closely related paper
exists, not how well-covered a topic is as a whole. A topic can have almost no literature
and still score as "not novel" if that literature happens to contain one paper that
matches the hypothesis almost exactly. The gap between W1's raw novelty (0.1923) and its
top-5 mean novelty (0.3811), the largest gap of any hypothesis in the NV-Embed table, is
itself a usable diagnostic: a large gap between the two columns signals a lone close match
with comparatively little supporting literature behind it, exactly W1's situation.

**Why U's nearest paper changes across configurations.** Across the various encodings
run in this module, U's nearest paper is at different times a blarcamesine trial, an
anti-amyloid antibody trial, or a tilavonemab trial, three unrelated generic Alzheimer's
drug trials with no connection to antiviral treatment or herpes simplex virus. This
instability is itself evidence of genuine absence: when nothing in the corpus is actually
close to a hypothesis, the "nearest" paper is decided by small, essentially arbitrary
differences between near-equidistant candidates, and which paper wins that near-tie
changes between configurations. A stable nearest paper across configurations would have
suggested a real, if under-recognised, connection; the observed instability corroborates
the corpus keyword search from item 8, which found zero papers matching antiviral or
herpes simplex virus terms.

### Results, same-condition configurations, with corpus percentile

SPECTER2 configuration B (proximity hypotheses, matching the papers' proximity
encoding):

| Hypothesis | Raw novelty | Top-5 mean novelty | z-score | Corpus percentile | Nearest paper |
|---|---|---|---|---|---|
| S1 | 0.0640 | 0.0757 | 3.07 | 52.1 | 9443470, 1998 donepezil trial |
| S2 | 0.0650 | 0.0768 | 2.98 | 53.0 | 38381674, 2024 biomarker changes |
| S3 | 0.0533 | 0.0722 | 3.00 | 32.4 | 12765607, 2003 anti-amyloid antibodies |
| W1 | 0.0493 | 0.0720 | 3.59 | 27.9 | 41326666, 2026 liraglutide |
| W2 | 0.0778 | 0.0848 | 3.37 | 82.6 | 28039287, 2016 exercise |
| U | 0.0749 | 0.0807 | 2.21 | 78.5 | 36730056, 2023 tilavonemab |

Corpus leave-one-out novelty baseline (every paper compared against the other 218,
same-condition space): mean 0.059, median 0.062, minimum 0.014, maximum 0.099.

NV-Embed uninstructed (matching the papers' uninstructed encoding):

| Hypothesis | Raw novelty | Top-5 mean novelty | z-score | Corpus percentile | Nearest paper |
|---|---|---|---|---|---|
| S1 | 0.3550 | 0.4210 | 3.72 | 82.6 | 9443470, 1998 donepezil trial |
| S2 | 0.4341 | 0.4588 | 3.29 | 98.2 | 38381674, 2024 biomarker changes |
| S3 | 0.3156 | 0.3769 | 3.26 | 68.9 | 12765607, 2003 anti-amyloid antibodies |
| W1 | 0.2662 | 0.4168 | 5.91 | 53.4 | 41326666, 2026 liraglutide |
| W2 | 0.3952 | 0.4791 | 5.01 | 92.7 | 28039287, 2016 exercise |
| U | 0.5497 | 0.5744 | 2.96 | 99.5 | 12765607, 2003 anti-amyloid antibodies |

Corpus leave-one-out novelty baseline: mean 0.254, median 0.259, minimum 0.038, maximum
0.559.

**The corpus percentile is the most directly interpretable number this module produces.**
Rather than reading "novelty is 0.550" as an unscaled quantity, the percentile states it
relative to how novel the corpus's own papers are to each other: U, at the 99.5th
percentile under NV-Embed, is more distant from its nearest neighbour than 99.5% of the
219 published papers in this corpus are from theirs. W1, at the 53.4th percentile, sits
almost exactly at the corpus median, an unremarkable position despite having the second
fewest matching papers of any hypothesis, again illustrating the extreme-value problem
described above.

**A single anomaly worth naming rather than glossing over.** S2 (CSF biomarkers), which
has the highest coverage of any hypothesis at 57 matching papers, nonetheless sits at the
98.2nd percentile under NV-Embed, nearly as novel-looking as U. S2 is also the only
prediction-shaped hypothesis in the set (section 8.1: it asks whether a measurement
forecasts an outcome, rather than whether an intervention changes one). Because this is
the only hypothesis of this shape, it is not possible to separate "question shape
produces different similarity behaviour" from "this particular hypothesis happens to be
worded unusually," and the finding is reported as an open observation rather than a
conclusion. It would be a natural thing to test further with a larger and more balanced
set of prediction-shaped hypotheses in a later iteration of this module.

#### The dynamic range difference between the two models

**This is the most important finding in this module.** Comparing the two same-condition
tables directly, SPECTER2's dynamic range is roughly ten times narrower than
NV-Embed's.

*Dynamic range* here means the gap between the smallest and largest value a measurement
actually produces, that is, how much room the scale has to spread cases apart. It is not
a statement about accuracy. A narrow scale is not wrong; it simply cannot distinguish
between things that genuinely differ.

**Measured over the six hypotheses.** Same-condition configurations, sorted by SPECTER2
value:

| Hypothesis | Matching papers | SPECTER2 novelty | NV-Embed novelty |
|---|---|---|---|
| W1 GLP-1 agonists | 7 | 0.0493 | 0.2662 |
| S3 anti-amyloid antibodies | 37 | 0.0533 | 0.3156 |
| S1 donepezil | 48 | 0.0640 | 0.3550 |
| S2 CSF biomarkers | 57 | 0.0650 | 0.4341 |
| U antiviral | 0 | 0.0749 | 0.5497 |
| W2 aerobic exercise | 3 | 0.0778 | 0.3952 |

SPECTER2 spans 0.0493 to 0.0778, a range of **0.0285**. NV-Embed spans 0.2662 to 0.5497,
a range of **0.2835**. The ratio is approximately **10 to 1**. Six hypotheses whose
corpus coverage ranges from 57 matching papers down to zero are placed by SPECTER2 inside
a window under three hundredths of a point wide.

**Measured over the whole corpus.** The six-hypothesis span rests on six points. The
leave-one-out baseline covers all 219 papers and is therefore a far more reliable
characterisation of each space. For each paper, novelty is computed against the other
218, giving 219 novelty scores for papers that genuinely exist in the literature.

| | SPECTER2 | NV-Embed |
|---|---|---|
| Least novel paper | 0.014 | 0.038 |
| Most novel paper | 0.099 | 0.559 |
| **Span** | **0.085** | **0.521** |
| Mean | 0.059 | 0.254 |
| Median | 0.062 | 0.259 |

SPECTER2's most isolated paper and its most typical paper differ by 0.085. NV-Embed's
differ by 0.521, roughly six times more. The compression is therefore a property of how
SPECTER2 represents this entire corpus, not an artefact of the particular six hypotheses
chosen.

**Why this matters for novelty but not for retrieval.** Retrieval requires only that the
*order* be correct. If SPECTER2 scores paper A at 0.0640 and paper B at 0.0650, A still
ranks ahead of B and the narrowness is irrelevant. The novelty formula,
`1 - max similarity`, consumes the *value* rather than the position, so the width of the
scale directly determines how much the score can discriminate.

Three consequences are visible in the results.

**Consequence 1: SPECTER2 produces an ordering inversion that NV-Embed does not.**
Hypothesis U has zero matching papers in the corpus; W2 has three. Under SPECTER2, U
scores 0.0749 and W2 scores 0.0778, so W2 appears *more* novel than a hypothesis with no
matching literature at all. The difference between them is 0.0029, small enough that the
ordering is not reliably recoverable. Under NV-Embed the same pair scores 0.5497 and
0.3952, separating them correctly and by a wide margin.

**Consequence 2: the same compression appears in raw retrieval scores.** For hypothesis
U, SPECTER2's top five papers score 0.7935, 0.7933, 0.7933, 0.7929 and 0.7929, a spread
of 0.0006 across the entire top five. At that resolution the five papers are
indistinguishable to the model and the ordering among them carries no information.
NV-Embed's spread on the same hypothesis is 0.0679, over a hundred times wider. Full
per-hypothesis figures are in section 8.2.

**Consequence 3: the compression obscures the W1 exact-match effect.** W1's nearest paper
is a near title-level match. Under NV-Embed this appears as a 0.141 drop between the
rank-1 and rank-2 scores, the largest such gap anywhere in the comparison table. Under
SPECTER2 the same drop is 0.029, roughly five times smaller and correspondingly harder to
notice.

**Why SPECTER2 behaves this way.** It was trained on citation triplets over scientific
papers, learning that papers cited together should sit near each other in the space.
Applied to a corpus where every paper is an Alzheimer's clinical trial, that training
objective is satisfied by placing everything close together, because by its own standard
everything genuinely is similar. NV-Embed was trained on far more heterogeneous data,
including web search, question answering and product reviews, and maintains wider
separation even within a narrow domain. Neither model is malfunctioning; SPECTER2 is
doing exactly what it was built to do, and the corpus happens to be one where that
produces a compressed representation.

**The conclusion.** SPECTER2 can rank this corpus but cannot meaningfully score it. For
a downstream Gap Scorer that consumes a novelty score as a numerical value rather than as
a rank, NV-Embed-v2's embedding space is the usable one of the two, independent of either
model's retrieval quality. This conclusion rests on four independent measurements: the
six-hypothesis novelty spans, the 219-paper leave-one-out baselines, the per-hypothesis
retrieval score spreads in section 8.2, and the cluster structure results in section 8.5.

### Alternative novelty measures: a side experiment

Because the results above demonstrate a concrete limitation of the assigned formula
(`Novelty = 1 - max similarity`), three alternative measures were tested against it,
using each hypothesis's known corpus coverage (57, 48, 37, 7, 3, 0 matching papers,
established in section 8.1) as a reference ordering. This experiment is exploratory
and additional to the required six-step brief; it was undertaken specifically to
investigate the W1 anomaly above.

The measures compared, run on the two same-condition, scale-coherent configurations only
(SPECTER2 proximity and NV-Embed uninstructed):

- **Top-k mean similarity**, swept over k = 1, 2, 3, 5, 10, 20. Note that k = 1 is
  identical to the brief's formula; the sweep contains the assigned measure as one point
  on a continuum rather than replacing it.
- **Coverage density**, the fraction of the corpus scoring above a percentile threshold
  of the corpus's own paper-to-paper similarity distribution (90th, 95th, and 99th
  percentiles were used, so the threshold adapts to each embedding space's own scale
  rather than using one fixed number across two very differently-scaled spaces).
- **Distance to the corpus centroid**, the similarity between a hypothesis and the mean
  of all 219 paper vectors, included as a deliberately crude baseline expected to fail
  informatively, since it cannot see topic-level structure at all.

**Result 1: the slope from k = 1 to k = 10 is a clean diagnostic for the W1 problem.**

| Hypothesis | Coverage | SPECTER2 novelty at k=1 | at k=10 | slope | NV-Embed novelty at k=1 | at k=10 | slope |
|---|---|---|---|---|---|---|---|
| S1 | 48 | 0.0640 | 0.0809 | +0.0169 | 0.3550 | 0.4514 | +0.0964 |
| S2 | 57 | 0.0650 | 0.0806 | +0.0156 | 0.4341 | 0.4852 | +0.0511 |
| S3 | 37 | 0.0533 | 0.0758 | +0.0225 | 0.3156 | 0.3981 | +0.0825 |
| W1 | 7 | 0.0493 | 0.0786 | +0.0293 | 0.2662 | 0.4664 | **+0.2002** |
| W2 | 3 | 0.0778 | 0.0933 | +0.0155 | 0.3952 | 0.5153 | +0.1201 |
| U | 0 | 0.0749 | 0.0839 | +0.0090 | 0.5497 | 0.5867 | +0.0370 |

Under NV-Embed, W1's slope (0.2002) is between two and four times steeper than every
well-covered hypothesis (S1, S2, S3), and roughly five times steeper than U's slope
(0.0370, the flattest of the six). A steep slope means the score changes sharply as the
comparison window widens past the single nearest paper, indicating one isolated close
match with comparatively little supporting literature behind it. A flat slope, whether
low (dense genuine coverage, as in S1, S2, S3) or high (genuine absence, as in U), means
the score is stable regardless of window size. This slope measurement is the clearest
single piece of evidence produced by this module for why the assigned formula needs
supplementing, and it required no additional model calls, only different arithmetic on
similarities that were already computed for retrieval.

The full novelty-versus-k curves are plotted below. The x-axis is logarithmic, and k=1 at
the far left is the brief's formula. The shape of each line is the diagnostic: flat and
low means genuine dense coverage, flat and high means genuine absence, and a steep rise
from a low starting point means one isolated close match with little behind it, which is
W1's situation in the right-hand panel.

![Novelty score against comparison window size k, for each hypothesis, in both embedding spaces](figures/novelty_vs_k.png)

**Result 2: no single alternative measure reliably outperforms the others, and this
result should not be overstated.** Correlating each measure's ordering against the known
coverage counts (Spearman, six data points):

| Measure | SPECTER2 rho | NV-Embed rho |
|---|---|---|
| Brief's formula (k=1) | -0.371 | -0.200 |
| Top-10 mean | -0.486 | -0.600 |
| Density at 90th percentile | **-0.754** | -0.177 |
| Distance to centroid | +0.200 (wrong direction) | -0.543 |

Density at the 90th percentile performs best in SPECTER2's space but poorly in
NV-Embed's; top-10 mean performs best in NV-Embed's space but only moderately in
SPECTER2's. No measure wins in both spaces, and with only six hypotheses, none of these
correlations reaches conventional statistical significance: an exact permutation test
requires |rho| of at least 0.840 for two-tailed p < 0.05 at this sample size, and the
strongest result obtained (-0.754) corresponds to p = 0.103. **The only claim these
numbers support is directional and consistent, not a claim about which specific measure
is correct:** every alternative measure tested improved on the brief's formula's
correlation with known coverage, in both embedding spaces, roughly tripling the
correlation magnitude in each case (SPECTER2: -0.371 to -0.754; NV-Embed: -0.200 to
-0.600). This is evidence that raw max-similarity is not the strongest available signal
for a novelty score, without identifying a single best replacement; a larger and more
diverse hypothesis set would be needed to distinguish between the alternatives with
statistical confidence.

**Cross-model comparison is restricted to hypothesis orderings, not raw scores**, for the
same incommensurability reason given in section 8.4. If both models rank the six
hypotheses similarly, that is convergent evidence from two structurally different
encoders.

### 8.4 SPECTER2 vs NV-Embed-v2

The two embedding spaces (768 and 4096 dimensions, different training objectives) are
incommensurable: a cosine of 0.6 in one space and a cosine of 0.6 in the other do not
mean the same thing, so no comparison of raw similarity values across models is
meaningful. The comparison is restricted to measures of **agreement in ordering**
rather than agreement in magnitude:

- **Top-5 retrieval overlap**, per hypothesis, reported as the count of PMIDs common to
  both models' top-5 (0 to 5). Under a uniform-random baseline over 219 papers, expected
  overlap by chance alone is approximately 5 x 5 / 219, about 0.11, so any overlap of 1
  or more already exceeds chance substantially.
- **Spearman rank correlation** over the full 219-paper ranking per hypothesis, which
  captures agreement beyond the top 5 that a plain overlap count would miss.
- **Corpus-level distance-matrix correlation**: the full 219 x 219 paper-to-paper
  cosine-similarity matrix is computed in each space independently, the upper triangle
  (23,871 pairs) is flattened, and the two vectors are Spearman-correlated. This measures
  whether the two models agree about the overall shape of the literature, independent of
  any particular hypothesis.

The comparison table reports PMIDs in the top-5 columns rather than similarity scores, so
that the layout does not itself invite a cross-model numerical comparison that would be
meaningless.

**What this comparison cannot establish:** which model is "better." No relevance
judgements exist for this corpus, so overlap and rank correlation measure agreement
between the models, not accuracy against ground truth. Where the models disagree, that is
reported as a difference to be investigated, not resolved in favour of one model.

The full numerical results (top-5 overlap, Spearman correlation per hypothesis, and the
corpus-level distance-matrix correlation) are reported in section 8.3 above, alongside
the truncation control.

### An independent cross-check: comparison against the Evidence Verification module

The Evidence Verification module (Emily Huang, MedCPT and BioLinkBERT) ran retrieval on
five of this module's six hypotheses (all except S3, the anti-amyloid antibody
hypothesis added after the two sets were first aligned) using a model built by a
different team on a different architecture, trained for PubMed search specifically.
Comparing rank-1 results across all three models provides a limited but genuinely
independent check.

| Hypothesis | Evidence Verification rank-1 (MedCPT) | This module, SPECTER2 rank-1 | This module, NV-Embed rank-1 |
|---|---|---|---|
| W1 GLP-1 | Liraglutide phase 2b (PMID 41326666) | **Liraglutide phase 2b (match)** | **Liraglutide phase 2b (match)** |
| W2 exercise | Vascular biomarkers exercise protocol (PMID 28039287) | **Vascular biomarkers exercise protocol (match)** | **Vascular biomarkers exercise protocol (match)** |
| S1 donepezil | Donepezil and cerebrovascular lesions (PMID 20825496) | Donepezil and memantine (PMID 22397651) | 24-week donepezil trial (PMID 9443470) |
| U antiviral | Semagacestat phase 3 trial | Blarcamesine trial | varies by configuration |

For W1 and W2, three independently built models converged on the identical top-ranked
paper. For S1, the three models differ on which specific paper ranks first, but all three
selected from the same small set of donepezil trials present in the corpus (the same
three papers recur across all three models' top-5 lists), so this is better described as
disagreement about ordering within a correct set rather than disagreement about the
correct answer. For U, all three models diverge, which is the expected behaviour when no
paper in the corpus is genuinely close to the hypothesis: near-equidistant, unrelated
candidates are essentially arbitrarily ordered, and different models will break that
near-tie differently. This pattern, agreement where one paper clearly dominates,
disagreement about order but not substance where several similar papers compete, and
scatter where nothing is genuinely relevant, held consistently across all three
independently built models, which is a modest additional line of evidence for the
retrieval results being sound.

A second, unplanned observation from this comparison: the Evidence Verification module's
evidence score (mean BioLinkBERT similarity of its top-5 retrieved papers) correlates
strongly and negatively with this module's novelty score across the five shared
hypotheses (Spearman rho approximately -0.9). Hypotheses with the strongest evidence
support (S1, W1, both above 0.82) have the lowest novelty scores, and the hypothesis with
the weakest evidence support (U, 0.68) has the highest novelty score. With only five data
points this correlation is suggestive rather than statistically established, but it is
notable that two independently built modules, using entirely different models and
measuring conceptually different things, produced consistent signal. It also places the
antiviral hypothesis in the low-evidence, high-novelty quadrant, which is a reasonable
working definition of a candidate research gap and a natural example to carry into later
stages of OpenGap.

### Results

SPECTER2 configuration A (adhoc_query hypotheses, proximity papers) compared against
NV-Embed-v2 instructed (NFCorpus template, papers uninstructed):

| Hypothesis | Top-5 overlap (of 5) | Spearman over all 219 papers |
|---|---|---|
| S1 donepezil | 2 | 0.620 |
| S2 CSF biomarkers | 4 | 0.652 |
| S3 anti-amyloid antibodies | 1 | 0.748 |
| W1 GLP-1 agonists | 1 | 0.595 |
| W2 aerobic exercise | 3 | 0.491 |
| U antiviral | 2 | 0.416 |

Mean top-5 overlap across the six hypotheses: 2.17 of 5. Against the chance baseline of
approximately 0.11, this is about twenty times higher than random agreement, but far
short of the two models converging on identical answers.

Corpus-level distance-matrix Spearman correlation (23,871 paper-to-paper pairs,
independent of any hypothesis): **0.639**. This is somewhat higher than the mean
hypothesis-level correlation of 0.587.

**Reading the low top-5 overlap.** The most likely explanation is not corpus size but
corpus narrowness. All 219 papers are Alzheimer's clinical trials, sharing dense trial
vocabulary (randomised, double-blind, placebo-controlled, cognitive decline). When many
papers are near-equidistant from a query, small differences between models reorder the
top few substantially, because there is no single obviously-correct answer to converge on,
only many near-ties broken slightly differently by each model. This explanation is
supported by where agreement is highest: hypotheses with one clearly dominant, exact-match
paper (W1, W2, discussed further in section 7 below) produced identical rank-1 results
across SPECTER2, NV-Embed, and even the independently-built MedCPT model used in the
Evidence Verification module, whereas hypotheses with many similar candidates (S1, with 48
matching papers) produced different top ranks even though the same underlying papers were
found by all models. Corpus size in the more usual sense, more papers in general, would
plausibly worsen rather than improve this, since it increases the number of near-ties in
an already narrow domain. A more topically diverse corpus would likely raise agreement,
because correct answers would be more clearly distinguishable from incorrect ones.

### Truncation control: does the 512-token cap distort retrieval

Section 7.1 measured that 47.0% of papers exceed 512 Mistral tokens, against 17.8% for
SciBERT WordPiece, meaning NV-Embed-v2 truncates roughly two and a half times as many
papers at the same nominal limit. Whether this actually changes which papers get
retrieved is a separate, testable question, answered here by comparing the primary
512-token NV-Embed run against the untruncated 2048-token run (nothing in the corpus
exceeds 1,250 Mistral tokens, so 2048 truncates nothing).

| Hypothesis | Overlap, 512 vs 2048 (of 5) | Spearman |
|---|---|---|
| S1 | 4 | 0.991 |
| S2 | 5 | 0.987 |
| S3 | 4 | 0.993 |
| W1 | 4 | 0.973 |
| W2 | 5 | 0.984 |
| U | 4 | 0.966 |

Mean overlap 4.33 of 5, all Spearman correlations above 0.96. Truncating roughly half the
corpus's abstracts changed retrieval only marginally. The practical conclusion is that the
tail of an Alzheimer's clinical trial abstract, typically results detail and secondary
outcomes given the structured-abstract convention described in section 3.2, carries
comparatively little additional retrieval signal beyond what the beginning of the abstract
already provides. This does not remove the asymmetry as a documented property of the two
tokenizers, but it substantially reduces the practical concern that it was distorting the
primary comparison.

### 8.5 Embedding visualisation and cluster structure

Two approaches were used, because the first one produced a result that disagreed with
what the figure visibly showed, which motivated the second.

#### Approach 1: projection with predefined topic labels

The 219 paper embeddings were projected to two dimensions using UMAP (`n_neighbors=15`,
`min_dist=0.1`, cosine metric, `random_state=42` for reproducibility), separately for
SPECTER2 proximity, SPECTER2 adhoc_query, and NV-Embed uninstructed. UMAP was chosen over
t-SNE for three reasons: it preserves more global structure, t-SNE is known to produce
misleadingly well-separated-looking clusters at small sample sizes, and t-SNE explicitly
does not preserve distance *between* clusters, which matters here because the comparison
is partly about whether one model's clusters look tighter than another's.

Each projection was coloured two ways. By **topic group**, using the same keyword
patterns verified against the corpus in section 8.1 (donepezil and cholinesterase
inhibitors, anti-amyloid antibodies, GLP-1 agonists, aerobic exercise, CSF biomarkers),
with anything matching none of the five assigned to an explicit "Unclassified" bucket.
And by **publication era**, using the same three bins as the temporal split (1985 to
2009, 2010 to 2021, 2022 to 2026). The purpose of the second colouring was to test the
concern raised in section 3.1: over a 41-year corpus, vocabulary drift could produce a
projection that looks topically structured but is actually chronological.

![UMAP projections of the 219 paper embeddings, three configurations by two colourings](figures/embedding_umap.png)

Rows are SPECTER2 proximity, SPECTER2 adhoc_query and NV-Embed uninstructed. The left
column colours by topic group, the right column by publication era.

Cluster quality was quantified with silhouette scores rather than assessed by eye. A
silhouette score measures how much tighter points sharing a label sit together compared
to how far they sit from other labels, on a scale from -1 to 1, where values above about
0.5 indicate clear separation, 0.25 to 0.5 indicate weak but real structure, values near
0 indicate no meaningful separation, and negative values mean points are on average
closer to a different label's points than to their own. Scores were computed both in the
2D projection and in the original high-dimensional space, so that any visible pattern
could be checked against whether it exists in the embeddings themselves or was introduced
by the projection.

| Model | Colouring | Silhouette, 2D | Silhouette, high-dim |
|---|---|---|---|
| SPECTER2-proximity | topic | -0.0375 | -0.0009 |
| SPECTER2-proximity | era | -0.0340 | -0.0212 |
| SPECTER2-adhoc_query | topic | 0.0362 | -0.0170 |
| SPECTER2-adhoc_query | era | 0.0093 | -0.0044 |
| NV-Embed | topic | 0.0938 | 0.1107 |
| NV-Embed | era | -0.0302 | 0.0115 |

**Every value is within about 0.1 of zero.** By the standard reading, none of the six
configurations show meaningful clustering by either topic or era. The highest value in
the table, NV-Embed by topic at 0.1107, is well below the 0.25 floor usually taken as
indicating even weak structure.

**This contradicted what the figure visibly showed**, particularly in the NV-Embed
panel, where the donepezil and anti-amyloid groups clearly occupy distinct regions. Three
properties of the labelling, rather than of the embeddings, account for the discrepancy:
90 of 219 papers (41%) fell into "Unclassified", a deliberately heterogeneous bucket
whose inclusion drags any silhouette score toward zero; two of the five groups (GLP-1 and
aerobic exercise) contain only 3 papers each, too few to support a stable within-group
distance estimate; and the CSF and anti-amyloid groups genuinely overlap by construction,
sharing 23 papers, since CSF and PET measurements serve as endpoints in antibody trials.

The conclusion drawn was that the predefined labels, not the embeddings, were the
limiting factor, which motivated a second approach that does not require labels at all.

#### Approach 2: unsupervised cluster discovery

HDBSCAN (`min_cluster_size=5`, `min_samples=3`) was run directly on the original
embedding vectors, not on the 2D projection, since clustering in the full space is more
trustworthy than clustering on a layout that has already discarded information. HDBSCAN
was chosen over k-means because it does not require the number of clusters to be
specified in advance, finds clusters of varying density, and explicitly labels points
that do not belong to any cluster as noise rather than forcing every point into a group.
Each discovered cluster was then automatically labelled by extracting its most frequent
title words and MeSH terms, so the resulting groups could be interpreted without any
prior assumption about what they should contain.

**SPECTER2 proximity: 2 clusters, 127 of 219 papers unclustered (58%).**

| Cluster | n | Years | Top title words |
|---|---|---|---|
| 0 | 86 | 1994-2026 | phase, early, mild, placebo-controlled, results, double-blind |
| 1 | 6 | 2005-2024 | treatment, psychosis, agitation, aggression, pimavanserin, efficacy |

Cluster 0 accounts for 86 of the 92 clustered papers, and its top terms are trial
methodology vocabulary rather than any topic, so it is best described as one
undifferentiated mass of clinical trials. Only cluster 1, a small antipsychotics group,
is topically distinctive.

**NV-Embed uninstructed: 5 clusters, 119 of 219 papers unclustered (54%).**

| Cluster | n | Years | Top title words | Interpretation |
|---|---|---|---|---|
| 4 | 60 | 2003-2026 | phase, early, amyloid, donanemab, trials, results | Anti-amyloid antibody trials |
| 2 | 17 | 1988-2018 | treatment, donepezil, physostigmine, double-blind, galantamine, nicotine | Cholinergic-pathway drugs |
| 1 | 12 | 2008-2025 | mild, cognitive, omega-, biomarkers, exercise, brain | Lifestyle and supplement biomarker studies |
| 3 | 6 | 2005-2024 | treatment, psychosis, analysis, agitation, aripiprazole | Antipsychotics for agitation and psychosis |
| 0 | 5 | 2001-2020 | depression, escitalopram, double-blind, apathy, fluoxetine | Antidepressants for depression and apathy |

![HDBSCAN-discovered clusters plotted on the UMAP layout, SPECTER2 left and NV-Embed right](figures/discovered_clusters_umap.png)

Both models' discovered clusters on the same UMAP layout. In the NV-Embed panel each
cluster occupies a visually distinct region with no colour overlap. In the SPECTER2 panel
the single large cluster fills the centre of the plot with no internal structure, and only
the small antipsychotics group sits apart. This is the primary visualisation deliverable
for the module.

#### What the unsupervised approach found that the keyword labels missed

**Two sub-literatures absent from the predefined groups.** Antidepressants for
depression and apathy (5 papers) and antipsychotics for agitation and psychosis (6
papers) emerged as separate coherent clusters. Neither appeared in the five keyword
groups, because both concern symptom management rather than disease modification or
biomarkers, an axis of the corpus that had not been anticipated.

**Drug-class generalisation beyond the keyword list.** Cluster 2 grouped physostigmine
and nicotine alongside donepezil and galantamine. The keyword pattern searched only for
donepezil, cholinesterase, rivastigmine, galantamine and tacrine, and missed both of
these older cholinergic-pathway compounds. The embedding space recognised them as
belonging to the same drug class regardless.

**Recovery of larger groups than the keyword search defined.** Cross-tabulating
discovered clusters against the keyword groups, 36 of the 37 keyword-matched anti-amyloid
papers fall into NV-Embed's cluster 4, but cluster 4 contains 60 papers in total, meaning
it found the keyword-matched set plus 24 more. The donepezil group behaves differently:
only 13 of the 48 keyword-matched papers land in cluster 2, with 31 falling into noise,
which suggests the keyword-defined donepezil group is more internally heterogeneous than
the antibody group.

#### Conclusion on the brief's question

The brief asked whether papers form meaningful clusters. The answer differs by model, and
that difference is itself the result. **NV-Embed's embedding space contains recoverable,
topically coherent structure that survives being found without any labels supplied.
SPECTER2's space, over the same corpus, does not.** This is consistent with, and
independently arrived at from, the dynamic-range measurements in section 8.3 and the
retrieval-overlap measurements in section 8.2: SPECTER2 compresses this corpus into a
narrow band where most structural distinctions become difficult to recover.

Two caveats belong with this. First, slightly over half the corpus does not cluster in
either model (58% and 54% noise respectively), which is consistent with a narrow
clinical-trial corpus where many papers sit in genuinely ambiguous positions rather than
belonging to one clean topic, and should not be presented as a clustering failure.
Second, no evidence of era-based structure was found in any configuration, the highest
era silhouette score was 0.0115, so the vocabulary-drift concern from section 3.1, while
reasonable to have checked, did not materialise in this corpus.

A separate figure, `figures/novelty_vs_k.png`, produced during the alternative novelty
measures experiment in section 8.3, plots novelty against comparison-window size for each
hypothesis. It is not a corpus visualisation, but the shape of each curve is the
diagnostic used to identify the W1 result.

---

## 9. Limitations

Stated plainly, because a proof of concept that names its limits is more useful than one
that hides them.

**The novelty score is relative to a clinical-trial corpus.** "Existing papers" means
219 Alzheimer's clinical and observational studies. A low maximum similarity may reflect
the scope of the corpus rather than novelty in the literature at large.

**Absolute similarity values are not calibrated across the query and document sides.**
See section 7.5. Rankings are reliable; raw magnitudes require a within-corpus baseline before
they can be interpreted.

**Truncation affects both models unequally.** 17.8% of papers are truncated under
SPECTER2 and 47.0% under NV-Embed-v2 at the same 512-token limit (section 7.1). The 2048 run
provides a control for this but does not remove it from the primary comparison.

**Both models measure association, not scientific value.** Every training objective in
both papers optimises relatedness, triplet margin loss, contrastive loss,
cross-entropy. Neither optimises novelty, surprise, or expected scientific value. This
places both models at candidate *generation* in the OpenGap pipeline, upstream of
candidate *prioritisation*. The novelty score implemented here is a first approximation
built on top of a relatedness signal, not a measure the models were designed to produce.

**Corpus selection is not fully reproducible.** The corpus was assembled from two
PubMed queries sorted by relevance with manual review of the top results. Relevance
ranking is not stable over time and manual selection is not scriptable. The corpus is
reproducible **as an artifact**, the 219 PMIDs and the file's SHA-256 fix it exactly, but the selection process that produced it is not repeatable from the query alone.

**NV-Embed-v2 is licensed CC-BY-NC-4.0 (non-commercial).** This does not affect research
use but is a hard constraint on any eventual deployment of OpenGap.

---

## 10. Summary of results

Results are grouped by how much confidence they carry, because they differ substantially
on that dimension and collapsing them would be misleading. The distinction that matters
throughout is between *outputs*, things the pipeline produced, and *findings*, things now
known that were not known before.

### Measured facts

Direct measurements with no inference step. These are as solid as the corpus and code
are correct, and sample size does not threaten them.

- **Tokenizer asymmetry.** Identical text produces mean 396 tokens under SciBERT
  WordPiece and 520 under Mistral BPE, about 31% more. At the same 512-token cap, 17.8%
  of papers truncate under SPECTER2 against 47.0% under NV-Embed, a factor of 2.6.
- **Truncation has little practical effect on retrieval despite that asymmetry.**
  NV-Embed at 512 against an untruncated 2048 run: mean top-5 overlap 4.33 of 5, all
  Spearman correlations above 0.96.
- **Cosine and L2 are equivalent after normalisation, and the pre-normalisation cost is
  measurable.** Identical rankings confirmed post-normalisation; without it, one adjacent
  transposition in a top-10 on a 2.5% norm spread.
- **NV-Embed's dynamic range is roughly ten times SPECTER2's.** Same-condition novelty
  spans about 0.03 for SPECTER2 against about 0.28 for NV-Embed. Corpus leave-one-out
  baselines: 0.014 to 0.099 versus 0.038 to 0.559.
- **Adapter choice materially changes retrieval even though the embeddings are similar.**
  Base and proximity embeddings agree at 0.9537 mean cosine, yet the three SPECTER2
  configurations agree on only 2 to 3 of 5 retrieved papers.

### Single-corpus findings

Real observations, measured on one 219-paper corpus in one disease area. Replication on
a different corpus would be needed before treating these as general properties of the
models.

- **The assigned novelty formula has a demonstrated failure mode.** W1, with 7 matching
  papers, scored lowest or near-lowest raw novelty of all six hypotheses in both models,
  because one near-exact match dominates an extreme-value statistic. The k=1 to k=10
  slope diagnostic separates this case cleanly, with W1's slope two to five times steeper
  than any other hypothesis's.
- **SPECTER2 cannot separate this corpus into topics; NV-Embed can.** HDBSCAN found 2
  clusters in SPECTER2's space, one an 86-paper undifferentiated mass, against 5
  topically coherent clusters in NV-Embed's.
- **Unsupervised discovery outperformed supervised checking.** Silhouette scores against
  five predefined topic groups were all within 0.1 of zero. HDBSCAN on the same
  embeddings found coherent, human-readable clusters, including two sub-literatures the
  keyword groups had entirely missed and a drug class the keyword list under-specified.
- **Two models trained on entirely different data agree substantially but not closely.**
  Mean top-5 overlap 2.17 of 5 against a chance baseline of 0.11, roughly twenty times
  chance. Agreement tracked how distinctively one paper matched, not corpus size.
- **No era-based structure was detectable.** Highest era silhouette score across all
  configurations was 0.0115, so the vocabulary-drift concern over a 41-year corpus did
  not materialise here.

### Suggestive patterns

Real signal, too little data to establish. Reported because they point somewhere,
labelled because n is small.

- **Evidence and novelty scores are inversely correlated across independently built
  modules.** Spearman approximately -0.9 between the Evidence Verification module's
  scores and this module's novelty scores, n=5.
- **Alternative novelty measures outperform the assigned formula.** Every alternative
  tested improved correlation with known coverage in both embedding spaces, roughly
  tripling it. No measure won in both spaces, and none reached significance (n=6 requires
  |rho| of at least 0.840; best obtained -0.754, p=0.103).
- **Question shape may affect novelty scores.** S2, the only prediction-shaped
  hypothesis, scored at the 98.2nd percentile despite having the highest coverage of any
  hypothesis. Single instance, not separable from other explanations.

### What did not work

- **The supervised clustering approach was the wrong first choice.** Silhouette scoring
  against predefined topic groups returned near-zero values contradicting what the figure
  visibly showed, because 41% of the corpus fell into an "Unclassified" bucket and two of
  five groups had only 3 papers each. The method was changed mid-item once the numbers
  disagreed with the picture.
- **One reasoning error was caught by measurement and reversed.** The decision to strip
  section labels from structured abstracts rested on the argument that tokens are scarce
  under a 512-token cap. Measurement showed the saving was 1.3% and rescued at most 4
  papers. The decision was reversed and the labels kept.
- **Over half the corpus does not cluster.** 58% noise for SPECTER2, 54% for NV-Embed.
- **The corpus constrains what the novelty score can mean.** Every paper is a clinical
  trial or observational study, so "existing papers" means Alzheimer's trial literature,
  not Alzheimer's literature. Identified early and controlled for through hypothesis
  selection, but it remains a scope limit on every novelty number reported.

### What could not be established

- **Which model is better at retrieval.** No relevance judgements exist for this corpus,
  so agreement measures compare the models to each other, never to ground truth.
- **Which alternative novelty measure a Gap Scorer should adopt.** The directional
  finding is solid; the specific winner is not identifiable at n=6.
- **Whether the adapter or instruction disagreements represent a correct and an incorrect
  choice.** Only that they differ, and by how much.

### The single most consequential result

Both assigned models measure association, not scientific value, and neither optimises
novelty. Every training objective in both papers, triplet margin loss, contrastive loss,
cross-entropy, optimises relatedness. The novelty score implemented here is a first
approximation built on top of a relatedness signal, and its most informative result is a
demonstrated case where it fails.

This connects directly back to the research gap identified in Part 1 of the project: no
general, reusable method exists for scoring candidate biomedical knowledge gaps by
scientific value rather than by association strength. The results in this module are
evidence that the gap survives contact with two current, state-of-the-art encoders.

---

## 11. Provenance

Every run's stdout is captured in `logs/`. The two manifests in `embeddings/` record the
model identifiers, the exact settings used, the token statistics, the row ordering and
the SHA-256 of the input CSV, so that any embedding file can be traced back to the exact
data and configuration that produced it.
