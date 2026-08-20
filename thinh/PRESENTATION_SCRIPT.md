# OpenGap presentation script

**Target:** 3–5 minutes. *Italic text is a screen cue; do not read it aloud.*

## Introduction

*Show the title and pipeline.*

Good morning. My part of OpenGap was to build a biomedical knowledge graph
from Alzheimer literature and use graph models to suggest missing links. These
links are research hypotheses for later evidence review, not new medical facts.

The pipeline goes from PubMed papers, to entity and relation extraction, to a
knowledge graph, and finally to link prediction with NodePiece and ULTRA.

## Dataset and graph

*Scroll to “Dataset and graph.”*

I started with 219 unique PubMed papers published between 1985 and 2026, with
no missing titles or abstracts. PubTator3 provided normalized chemical, gene,
and disease entities, while BioREx provided relations between them.

I kept relations with confidence of at least 0.80 and removed non-human genes.
When multiple papers supported one link, I combined the link but retained every
supporting PMID. The final graph has 100 entities—40 drugs or chemicals, 30
genes, and 30 diseases—connected by 259 unique links with 419 PMID-level
evidence records.

One caution is that “Drug” represents PubTator's broader “Chemical” category.
Also, an extracted relation such as “reduces” does not automatically mean
“treats” or “cures.”

## Models

*Scroll to “Models.”*

I used two complementary graph models.

NodePiece learns specifically from this Alzheimer graph. It represents each
entity using nearby anchor nodes and relation tokens, combines them into a
64-dimensional vector, and uses DistMult to score a possible link. I trained
it for 300 epochs.

ULTRA is a pretrained graph reasoner. It transfers relation and path patterns
learned from other knowledge graphs. I used the official ULTRA-4g checkpoint
with no biomedical fine-tuning, so it runs zero-shot.

NodePiece therefore tests graph-specific learning, while ULTRA tests transfer
to an unseen biomedical graph. This was a feasibility study, so models such as
TransE and ComplEx remain future baselines.

## Execution and evaluation

*Scroll to “Execution and evaluation.”*

I split the graph into 198 training, 24 validation, and 37 test links. During
evaluation, both models saw only the training graph. Each test triple was used
for one head query and one tail query, giving 74 queries. Every query ranked all
100 entities, while other known correct answers were filtered out.

After fixing the test metrics, I ran discovery using all 259 known links. Both
models then scored the same 13,451 absent, type-valid candidates. The run uses
seed 42 and takes about eight minutes on the recorded GPU.

## Results

*Scroll to the results table and chart.*

The clearest metric is Hits at 10: how often the correct entity appears in the
top ten. NodePiece achieved 21.6 percent, or 16 of 74 queries. ULTRA achieved
12.2 percent, or 9 of 74. With about 100 possible entities, a rough random
reference is around 10 percent.

This shows useful graph-specific signal from NodePiece and modest zero-shot
transfer from ULTRA. However, both achieved only 1.35 percent Hits at 1, so
exact first-choice prediction remains weak.

For discovery, I combined rank percentiles rather than raw scores because the
models have different score scales. The primary list is limited to the one-hop
Alzheimer neighborhood. All ten primary candidates appeared within both
models' top ten percent. Examples include aducanumab downregulating APOE and
masitinib downregulating PTGS2.

These are model hypotheses. Model agreement does not prove a mechanism or
global novelty.

## Interpretation and next steps

*Scroll to “Interpretation,” then “Next steps.”*

My conclusion is that the engineering proof of concept is successful: the
literature-to-graph-to-prediction pipeline works reproducibly, and the models
detect some structural signal. It is not yet a validated scientific predictor
because the test set is small, automated extraction can be noisy, graph hubs
may affect rankings, and the predictions lack external validation.

Next, I would verify candidates against literature and curated databases, then
ask domain experts to review them. I would add random and classical graph
baselines, use repeated seeds or a temporal split, report uncertainty, and
complete the original PubMed search provenance.

To summarize: I built a reproducible Alzheimer knowledge graph and showed that
two complementary models can prioritize missing links. NodePiece gave the
stronger signal, but the candidates still require scientific validation.
