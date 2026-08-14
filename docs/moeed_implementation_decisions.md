# OpenGap, Implementation Decisions Record

**Module:** Text Representation + Novelty Scoring (Moeed)
**Purpose:** the reasoning behind every choice, the evidence that settled it, and what
remains open. The README says *what* was done; this says *why*, and what was rejected.

**Status:** items 1-5 settled. Items 6-10 open.

---

## Item 1, Dataset

### Decision
Consume the shared `data/alzheimer_pubmed.csv` produced by Emily Huang. Do not fetch
independently.

### Reasoning
Dr. Goktas assigned corpus collection to the Evidence Verification module ("Create a
small PubMed dataset", her Step 2) and assigned this module to "use the same dataset…
coordinate so that you both use exactly the same dataset". One owner, three consumers.

The word doing the work is **exactly**. Four people running the same query independently
produce *similar* datasets, not identical ones, because PubMed is a live index: records
are deposited daily, MeSH indexing arrives months after publication, and relevance
ranking is a model that changes. A shared file removes all of this. The file is the
contract; the query is only provenance.

### What was requested, and why
Requirements were framed as properties of the artifact, not instructions about method:

| Request | Reason |
|---|---|
| `mesh_terms` column | the only non-hand-wavy way to test whether UMAP clusters are meaningful rather than merely visible |
| `publication_types` column | allows post-hoc filtering without a second fetch |
| title and abstract in **separate** columns | the two models join them differently; pre-joining bakes one convention into a shared artifact |
| no empty abstracts | the abstract is the entire encoder input |
| no preprints | preprint and published versions are near-duplicates, and one such pair drives max-similarity to ~1.0 and novelty to ~0 for reasons unrelated to the literature |
| papers spread across years | the novelty denominator would otherwise mean "recent literature" rather than "the literature" |

All were delivered.

### What was audited on receipt
219 rows, 0 duplicate PMIDs, 0 duplicate titles, 0 nulls, 1,045 distinct tags, no
reviews, no preprints. Years 1985-2026.

### Two constraints identified that were not requested

**Publication-type restriction.** Every paper is a clinical trial or observational
study, RCT 64, Clinical Trial 38, Phase III 36, Phase II 33, Multicenter 29, Phase I 8,
Observational 6, Comparative 5. Confirmed by the tag distribution: Double-Blind Method
123, Treatment Outcome 88, Neuropsychological Tests 42.

This is the single most consequential property of the corpus for this module. The
novelty score's "existing papers" means *AD clinical trials*, so a mechanistic hypothesis
scores high novelty because the corpus excludes mechanism, not because the hypothesis is
novel. Left unstated, the score would be measuring a publication-type filter while
appearing to measure the literature.

**Decision: do not request a re-fetch.** Three other modules were already building on
the file and the deadline was four days out. Instead: constrain hypothesis selection to
match the corpus (item 8), state the scope in the README, and report it as a finding
about how corpus definition determines what a novelty score can mean.

**41-year span.** 1985-2009: 46 papers; 2010-2021: 126; 2022-2026: 47. Vocabulary drift
over that period risks producing a temporal gradient in the projection that reads as
topical structure. Mitigated by having both `year` and tags available, the projection is
coloured by each and compared (item 9).

### Rejected
Fetching independently and comparing row counts, equal counts with different membership
is precisely the kind of result that looks fine and is meaningless.

---

## Item 2, Hardware

### Decision
Sabancı Tosun cluster, `cuda` partition, RTX A5000 (24 GB), bfloat16, no quantisation.

### The original problem
NV-Embed-v2 is ~7.85B parameters. Weight memory:

| Precision | Weights | Fits 15 GB (Colab free T4)? |
|---|---|---|
| fp32 | 31.4 GB | no |
| **fp16 / bf16** | **15.7 GB** | **no, just over** |
| int8 | 7.9 GB | yes |
| 4-bit NF4 | ~4.4 GB | yes |

On a free-tier T4, quantisation would not have been an optimisation but the only way the
model loaded at all, and comparing 4-bit NV-Embed against fp32 SPECTER2 confounds model
with precision. Two further blockers: the T4 (Turing) cannot do bfloat16, and cannot run
FlashAttention-2.

### How it resolved
Cluster access was requested and granted. Of the three clusters, only **Tosun** has
usable GPUs, Sakura's are Tesla K20m and P4 (too old or too small), Tortoise has none.
The A5000 is Ampere: bfloat16 native, 24 GB.

**Measured:** peak GPU memory 15.70 GB against 25.29 GB available, matching the
predicted 15.7 GB exactly. The precision confound disappears entirely.

### Practical constraints discovered
- `short_mdbf` and `mid_mdbf` are effectively unavailable: jobs pend indefinitely with
  `AssocGrpCpuLimit`, an account-level cap affecting multiple users (two other users' jobs
  had been pending since job IDs ~200k lower). `cuda` allocates immediately.
- Compute nodes have outbound internet, so model downloads happen where the code runs;
  no login-node staging or offline-mode workaround needed.
- Home directory `/cta/users/moeed.rehman`, ~3.2 GB used, terabytes free.

### Architectural decision that follows
**Confine the GPU to encoding.** Two scripts produce `.npy` files; everything downstream
(retrieval, novelty, comparison, visualisation) is numpy over ~8 MB of arrays and needs
no GPU. This makes the expensive step a one-off and decouples the rest from cluster
availability.

---

## Item 3, SPECTER2 configuration

### Decision
`proximity` for papers, `adhoc_query` for hypotheses, with configurations B and C run as
comparison. Section labels kept. Truncate at 512.

### The adapter question, and why it isn't settled by the sources

The README prescribes: for search-type tasks with a short-text query, encode the query
with `adhoc_query` and the candidates with `proximity`.

The SciRepEval paper describes something different. section 4.1 of the SciRepEval paper: adapters are created **per task
format**, not per task, and the `[CLS]` output taken via the adapter is the document
representation. section 4.2 gives the search-format triplet loss over a query embedding and
candidate embeddings, where the query may be *a paper or raw text*.

Since a training instance belongs to one task, which belongs to one format, and the
format selects the adapter, **the search-format training would have encoded both the
raw-text query and the candidate papers through the same (search) adapter.** Nothing in
the paper describes mixing two adapters within one triplet.

The likeliest reconciliation is that the README gives deployment advice, a real system
encodes its corpus once with the general-purpose proximity adapter rather than
re-encoding per query type, but this is nowhere stated. It joins two other README/paper
discrepancies already on record for this model (results table vs Table 2;
hyperparameters vs Appendix B).

**Therefore: compare rather than assume.** A/B/C, cost ~2 minutes.

Also found in the paper, section 4.1, footnote 3,: for the Search training task, **publishing
venue and year were concatenated to title and abstract**. So the search adapter's
document-side inputs during training carried metadata this corpus does not have. A small
distribution mismatch, worth recording.

### Why use adapters at all
Base → Adapters is only +0.3 on the out-of-train average and +0.4 on MDCR overall. But
Appendix E Table 10 gives MDCR by field: **Medicine, Base 43.8, Adapters 45.5**, the
strongest of 19 fields and more than 4 times the aggregate gain. The corpus is biomedical, so the
domain-specific number governs.

**Measured afterwards:** base vs proximity agree at **0.9537** mean cosine. The adapter
shifts the space modestly, consistent with the published deltas. Note that this small
shift in the vectors did not translate into a small shift in retrieval: the A/B/C
comparison found only 2 to 3 of 5 papers in common between configurations. Vector
similarity and ranking similarity are different quantities, and the perturbation
introduced by switching adapters (0.046) is larger than SPECTER2's entire same-condition
novelty range across the six hypotheses (0.029), which is why the reshuffling is
substantial.

### Section labels, a decision reversed by measurement
Initially recommended dropping `BACKGROUND:`, `METHODS:` etc. from the 136 structured
abstracts, on the reasoning that tokens are scarce under a 512-token cap.

**Measured:** removal saves 3.6 words per abstract (median 4, max 15) = **1.3% of the
document**, and rescues 0-4 papers from truncation depending on the tokenisation rate.

The reasoning did not survive the measurement. Three reasons to keep them:
1. 1.3% is not "buying back budget"
2. labels are plausibly in-distribution for SPECTER2's training data (Semantic Scholar
   biomedical abstracts routinely carry them)
3. stripping privately would break text identity with the Evidence Verification module,
   which reads the same abstracts, undoing the entire point of a shared CSV

`TRIAL REGISTRATION:` strings (26 papers) are genuine non-semantic boilerplate, but sit
at the end of the abstract where truncation removes them anyway. Left in.

### Over-length abstracts
Truncate at 512. It is what the model was trained under (Appendix B: max length 512), and
the alternatives are worse: the SPECTER paper, section 2.2, footnote 5, records that encoding title and abstract
separately then combining was sub-optimal, which is evidence against chunk-and-average;
and averaging chunk-level `[CLS]` outputs produces a vector that is not a SPECTER2
embedding of anything.

The cost is real, truncation removes the tail, which in a structured abstract is usually
CONCLUSIONS. Reported rather than engineered around.

### Implementation traps recorded
- post-Aug-2023 rename: `allenai/specter2` **is** the proximity adapter
- `use_safetensors=True` mandatory (transformers 4.57.6 blocks `torch.load` for
  torch < 2.6 under CVE-2025-32434)
- the "no adapters activated" warning is about prediction heads, not adapters, **verified**, see README section 7.2
- two known bugs in the README's own code snippets

---

## Item 4, NV-Embed-v2 configuration

### Decision
No instruction on documents. NFCorpus template verbatim on hypotheses. `max_length=512`
explicit, with a 2048 control run. bfloat16.

### Documents get no instruction, settled by the paper
section 4 of the NV-Embed paper states it directly: no instruction prefix is added to the document corpus.
Instruction tokens are masked out of output embeddings during both training and
evaluation, though they still influence the result through self-attention. `<BOS>` and
`<EOS>` are appended to both queries and documents.

### The symmetry question does not apply
The STS exception exists because both sides are the same kind of object. This task is
asymmetric: a short hypothesis against a title+abstract. That is the retrieval shape.

This stays coherent across all three uses, retrieval and novelty instruct the hypothesis
only; the paper matrix is uninstructed and used everywhere, so paper-to-paper comparisons
are symmetric by default.

### Instruction choice
Candidates from Table 13 (evaluation templates):

| Task | Template | NV-Embed-v2 score |
|---|---|---|
| **NFCorpus** (PubMed) | Given a question, retrieve relevant documents that answer the question | **45.17, best in group** |
| TREC-COVID | Given a query on COVID-19, retrieve documents that answer the query | 88.44, best in group |
| SciFact | Given a scientific claim, retrieve documents that support or refute the claim | 80.13, mid |
| SCIDOCS | Given a scientific paper title, retrieve paper abstracts that are cited by the given paper | 21.90, near last |

**Use an evaluated template verbatim.** A bespoke instruction would probably work, the
model saw 60,000 synthetic tasks for instruction generalisation, but has no number
behind it, and there would be no way to distinguish a bad instruction from a bad model.

NFCorpus chosen: verbatim, PubMed domain, best-in-group. This constrains hypotheses to
**question form**, which also aligns with the Evidence Verification module's phrasing.

Note the shape of the score table: the two biomedical **query-to-document** tasks are
where this model is strongest, and the **paper-to-paper** task is where it collapses.
This module's task is the former shape.

### Length
Three numbers are associated with this model and none of the defaults is right:
`config.json` says 32,768; the model card example says 32,768; the actual `encode()`
default is **4,096**; all training and evaluation used **512** (Appendix C, explicitly
for fair comparison with prior work).

**512 chosen as primary**, because SPECTER2's 512 is an architectural ceiling that cannot
be raised, and an uneven input budget would confound model with input length.

**2048 run as control.** Longest paper is 1,250 Mistral tokens, so nothing truncates at
2048, this is a genuinely untruncated encoding, isolating truncation from architecture.

### Load test (measured)
Peak GPU 15.70 GB weights / 16.69 GB after encoding, of 25.29 GB. Shape (219, 4096). No
NaNs. Norms exactly 1.000000. ~1 s/doc cold; 219 papers in 32 s at 512.

Instruction sanity check: an exercise-themed query scored **0.746** against an
exercise-and-cognition paper versus 0.335-0.370 against four unrelated papers.

### Undocumented dependencies
`einops` and `datasets` are required by the custom modelling code and are not mentioned
in the obvious places. `datasets` pinned `<3.0.0` because 3.x expects a newer
`transformers` than the 4.42.4 pin allows.

---

## Item 5, Similarity metric

### Decision
Report cosine. L2-normalise SPECTER2. Leave NV-Embed alone.

### The tension
SPECTER2 was trained with triplet margin loss on **Euclidean distance**, margin 1, and
the SPECTER paper, section 2.3, footnote 6, records that normalised cosine **underperformed** L2. SciRepEval ranks
ad-hoc search candidates by increasing Euclidean distance. The supervisor specified
cosine.

### The resolution
For unit vectors, ‖a − b‖² = 2(1 − cos(a,b)). Euclidean distance is a strictly
decreasing function of cosine similarity, so the two induce **identical rankings**.
Normalisation makes the conflict disappear, for ranking. It does not make them the same
measure.

### Measured
- NV-Embed norms: 1.000000 to 1.000000, already unit length, nothing to do
- SPECTER2 norms: 21.74 to 22.28, a **2.5% spread**

`check_metric.py` on a stand-in query:
- `cosine == L2-normalised`: **True** (guaranteed by algebra; confirms implementation)
- `cosine == L2-raw`: **False**, one adjacent transposition, papers 19 and 195 swapping
  ranks 6 and 7. Everything else identical.

So normalisation is not cosmetic, but its effect here is minimal, which is what a 2.5%
spread predicts.

---

## Cross-cutting: the scale-comparability problem

Identified in item 3, reconfirmed in item 4, deferred to item 7.

In **both** models the hypothesis side and paper side are encoded under different
conditions, different adapters in SPECTER2, instruction-present-vs-absent in NV-Embed.
Different mechanisms, same consequence.

**Rankings are unaffected. Novelty is not**, because `1 − max similarity` consumes
absolute magnitude. A cross-conditioned cosine of 0.6 does not mean what a
within-condition cosine of 0.6 means.

Failure mode: cross-condition similarities come out uniformly lower, every hypothesis
scores 0.75+ novelty, and the numbers read as a claim about the literature when they are
an artifact of the encoder configuration.

Early hint from the 5-document load test, paper-to-paper cosines spanned 0.231-0.511
while non-matching query-to-paper cosines clustered narrowly at 0.335-0.370. Different
spread, not just a different centre. **n=5; a hint, not evidence.** The real test is the
distribution comparison over all 219 papers, which belongs to item 7.

That the same problem arises through two unrelated mechanisms is a finding in its own
right: task conditioning breaks query/document scale comparability regardless of
implementation, so any novelty score built on raw cosines inherits it.

---

## Findings banked for the poster

1. **Tokenizer asymmetry.** Identical text: SciBERT WordPiece mean 396 tokens, 17.8%
   over 512; Mistral BPE mean 520, 47.0% over 512. About 31% more tokens, 2.6 times the
   truncation rate. "Both capped at 512" is not a controlled comparison.
2. **Untruncated control exists, and truncation barely matters in practice.** Max
   Mistral length 1,250 tokens; nothing exceeds 2048, so the 2048-token run is genuinely
   untruncated. Comparing it against the primary 512-token run: mean top-5 overlap 4.33
   of 5, all Spearman correlations above 0.96. Truncating roughly half the corpus's
   abstracts changed retrieval only marginally.
3. **Metric equivalence, with a measured cost.** Cosine equals L2 ranking after
   normalisation; without it, one adjacent transposition in a top-10 on a 2.5% norm
   spread.
4. **Adapter effect on the embeddings is small, but its effect on retrieval is large.**
   Base versus proximity embeddings agree at 0.9537 mean cosine, yet the three SPECTER2
   configurations (README-prescribed, same-condition, search-format) agree on only 2 to
   3 of 5 top retrieved papers. Cosine similarity between the underlying vectors did not
   predict how much the adapter choice would change actual retrieval results.
5. **Instruction conditioning works on this domain.** 0.746 versus approximately 0.35
   separation on a targeted query in the initial load test.
6. **Both models measure association, not value.** Every objective in both papers
   optimises relatedness. Neither optimises novelty. Both sit at candidate *generation*,
   upstream of the prioritisation problem OpenGap exists to solve, which means the
   research gap identified in Part 1 survives contact with both assigned models.
7. **SPECTER2's novelty dynamic range is roughly ten times narrower than NV-Embed's.**
   Same-condition novelty spans about 0.03 for SPECTER2 against about 0.28 for
   NV-Embed across the same six hypotheses. Consequence, demonstrated rather than
   argued: under SPECTER2, a hypothesis with zero matching papers (U) scores lower raw
   novelty than one with three matching papers (W2), an inverted ordering that NV-Embed
   does not produce.
8. **The assigned novelty formula has a demonstrated failure mode.** Hypothesis W1 (7
   matching papers, the second-fewest of six) scored the lowest or near-lowest raw
   novelty of all six hypotheses in both models, because its one closest paper is a
   near-exact match. A slope diagnostic (novelty at k=1 versus k=10) separates this case
   cleanly: W1's slope is two to five times steeper than every other hypothesis's,
   confirming the cause as one isolated close match rather than genuine topic coverage.
9. **Two unplanned cross-model agreements corroborate the retrieval results.** Three independently built models (SPECTER2, NV-Embed, and the Evidence
   Verification module's MedCPT) picked the identical rank-1 paper for two of five
   shared hypotheses, and agreed on the same set of relevant papers, if not their exact
   order, for a third. The Evidence Verification module's evidence scores correlate with
   this module's novelty scores at Spearman rho approximately -0.9 across five shared
   hypotheses (n=5, suggestive rather than established), the first sign that two
   independently built OpenGap modules produce compatible signal on the same
   candidates.
10. **SPECTER2's retrieval scores are packed tightly enough that its ranking approaches
   arbitrary, most extremely where nothing relevant exists.** Spread between the rank-1
   and rank-5 cosine score for hypothesis U (zero matching papers): **0.0006** under
   SPECTER2 against 0.0679 under NV-Embed, a factor of over one hundred. Across all six
   hypotheses SPECTER2's top-5 spreads range 0.0006 to 0.0502, NV-Embed's 0.0541 to
   0.2957. This is the compression finding observed directly in individual retrieval
   results rather than through an aggregate, and it is the most legible single statement
   of it: for a hypothesis with no matching literature, SPECTER2's entire top five spans
   six ten-thousandths of a cosine point. The same compression also hides the isolated
   exact match behind the W1 result: NV-Embed shows a 0.141 drop between W1's rank-1 and
   rank-2 scores, the largest such gap in the table, while SPECTER2 shows 0.029 for the
   same papers.

---

## Item 6, Cross-model comparison

### Decision
No comparison of raw similarity values across models. Compare orderings only: top-5
overlap, Spearman rank correlation per hypothesis, and a corpus-level distance-matrix
correlation.

### Why raw comparison is impossible, not just inconvenient
768 and 4096 dimensions cannot be compared directly, but that is the easy half of the
problem. Even at equal dimensionality, the two spaces are incommensurable, a cosine of
0.6 under a citation-triplet objective and a cosine of 0.6 under a contrastive
instruction-tuning objective are not the same unit. There is no conversion. The
comparison has to be about order, not magnitude, unconditionally.

### The three measures, and what each is for
- **Top-5 overlap** answers the question actually asked in the brief ("compare whether
  the two models retrieve similar literature"). Chance baseline over 219 papers is
  approximately 0.11, so low-looking numbers (1 or 2) are already well above chance and
  should not be read as "the models disagree completely."
- **Spearman correlation over the full 219-paper ranking** catches agreement or
  disagreement that top-5 overlap is too blunt to see, a paper ranked 6th in one model
  and 5th in the other counts as total disagreement under overlap but not under
  correlation.
- **Distance-matrix correlation** (23,871 pairs, upper triangle of the 219x219 matrix,
  computed independently in each space, then Spearman-correlated) tests whether the
  models agree on the shape of the whole corpus, independent of hypothesis phrasing. This
  is the most robust of the three because it does not depend on the choice or wording of
  any hypothesis.

### Rejected
Procrustes alignment or CCA to learn a linear map between spaces, technically valid but
wrong at this scale: fitting a 768x4096 transformation from 219 points overfits
completely and produces false precision. Any direct cross-model similarity computation,
no interpretation exists regardless of dimensionality.

### What cannot be concluded
Which model is "better." No relevance judgements exist for this corpus, so agreement
measures compare the models to each other, not to ground truth.

### Results

Mean top-5 overlap across the six hypotheses: 2.17 of 5 (chance baseline approximately
0.11). Range 1 to 4. Mean hypothesis-level Spearman correlation: 0.587, range 0.416 to
0.748. Corpus-level distance-matrix correlation (23,871 paper-to-paper pairs): 0.639.

Truncation control (NV-Embed 512 versus 2048 tokens, same instruction): mean top-5
overlap 4.33 of 5, all Spearman correlations above 0.96. Truncating roughly half the
corpus's abstracts changed retrieval only marginally.

### Interpreting the low top-5 overlap

Agreement between models tracked how distinctively one paper matched a hypothesis, not
corpus size. Hypotheses with one clear, dominant match (W1 GLP-1, W2 exercise) produced
identical rank-1 results across SPECTER2, NV-Embed, and, independently, the Evidence
Verification module's MedCPT model, three separately built models reaching the same
answer. Hypotheses with many similar candidates (S1 donepezil, 48 matching papers)
produced different top ranks despite the same underlying set of papers being found by all
models. This suggests low overlap on a narrow, densely similar corpus reflects near-ties
being broken differently by each model rather than genuine disagreement about the
literature, and that a more topically diverse corpus would likely raise agreement, while
a larger but equally narrow corpus probably would not.

### Independent validation against the Evidence Verification module

Emily Huang's MedCPT-based retrieval, run independently on five of the six shared
hypotheses, provided an unplanned third data point. Rank-1 papers matched exactly for
W1 and W2 across all three models (SPECTER2, NV-Embed, MedCPT). For S1, all three models
selected from the same three donepezil papers in the corpus but ordered them
differently. For U, all three diverged, consistent with genuine absence rather than
model disagreement about a real signal. This pattern held consistently and is treated as
corroborating evidence that the retrieval results are sound, not as a formal validation,
since it was not planned as part of the experimental design and rests on only five
shared hypotheses.

A second, unplanned finding from the same comparison: Emily's evidence score (mean
BioLinkBERT similarity of her module's top-5) correlates with this module's novelty
score at Spearman rho approximately -0.9 across the five shared hypotheses. High
evidence pairs with low novelty and vice versa. With n=5 this is suggestive rather than
statistically established, but it is the first indication that two independently built
OpenGap modules produce compatible signal on the same candidates, which is the explicit
long-term goal stated in the pinned team message about connecting the four modules.

---

## Item 7, Novelty score

### Decision
Report the brief's formula (1 minus max similarity) as primary. Add top-5 mean
similarity and the nearest-paper PMID as robustness measures. Apply within-query
z-scoring and same-condition scoring to address the scale problem. Compare cross-model
results by hypothesis ordering only.

### What "existing papers" means
Established in item 1: 219 Alzheimer's clinical trials and observational studies. The
score is novelty against trial literature specifically. This is treated as a reasonable
denominator for OpenGap's purposes rather than purely a limitation, "no trial has tested
this" is closer to an actionable gap than "nothing has ever been published on this,"
though it should be stated explicitly rather than left implicit.

### Stability of max at n=219
Max similarity is an extreme-value statistic determined by a single paper; 218 of 219
similarities do not affect the score. This is appropriate to the question being asked but
produces a specific failure mode: a hypothesis with one close neighbour and otherwise
sparse coverage scores identically to one embedded in a densely covered area, if their
single nearest paper happens to be equally close. Top-5 mean similarity, reusing the
retrieval computation already required for item 6, distinguishes these cases at
essentially no extra cost.

### Boundary behaviour
Neither formula extreme is reachable. Novelty near 0 needs a near-duplicate, excluded by
the item 1 deduplication checks. Novelty near 1 needs near-zero similarity, and the
NV-Embed load test already shows the practical floor: unrelated documents scored
0.335 to 0.370, not near zero. Realised scores are expected in roughly 0.25 to 0.65.
Consequence: absolute values should not be read as percentages, only the relative
ordering across hypotheses is meaningful.

### The scale problem, applied
Carried from items 3 to 5 (see the cross-cutting section above). Because the formula
consumes a magnitude rather than a rank, this is the point in the pipeline where the
problem has to be actually addressed rather than merely flagged.

Two mitigations:
1. **Within-query z-scoring**, `(max - mean) / std` computed over each hypothesis's own
   219 similarities. This removes the query-side conditioning offset entirely, since all
   219 similarities for one hypothesis share the same conditioning and are therefore
   internally comparable even if not comparable across hypotheses or models.
2. **Same-condition scoring**, reusing configuration B from item 3 (proximity adapter on
   both sides) and the no-instruction NV-Embed run already planned as the item 4
   sensitivity control. These configurations are scale-coherent by construction, which
   additionally enables a **corpus baseline**: leave-one-out novelty for every paper
   against the other 218, giving a distribution that a hypothesis's novelty can be
   expressed against as a percentile. This was identified as the single most
   interpretable number the module can produce, valid only in the same-condition
   configurations, so computed and reported only there.

### Cross-model comparison
Same incommensurability as item 6. Raw novelty values are not comparable across models.
With only six hypotheses, a rank-correlation coefficient would be noise, so the two
orderings are reported side by side rather than reduced to a single statistic.

### Results

Full tables are in the README, section 8.3.

U scored the highest raw novelty in both models, consistent with it being the only
hypothesis with zero matching papers in the corpus. Beyond that, the orderings did not
follow the coverage counts (57, 48, 37, 7, 3, 0). The three high-coverage hypotheses did
tend to sit at the low-novelty end under top-5 mean similarity in both models, but W1 (7
matching papers, the second-lowest coverage) scored at or near the lowest raw novelty of
all six in both models, and W2 (3 matching papers) did not sit between the strong tier
and U as its coverage alone would suggest.

**W1's behaviour is the most informative single result in this item.** It is a direct,
data-backed demonstration of the extreme-value problem identified in the reasoning above:
it has a near-exact match (a 2026 liraglutide phase 2b trial) despite sparse overall
coverage, and the formula, which looks at only the single closest paper, cannot
distinguish "sparse coverage with one exact hit" from "dense coverage." Its z-score of
6.39 (NV-Embed) was the highest of any hypothesis, meaning its one close paper stood out
from its own similarity distribution far more than any other hypothesis's nearest paper
did. The gap between its raw novelty (0.1923) and top-5 mean novelty (0.3811), the
largest such gap among the six hypotheses, is a usable diagnostic in its own right: a
large raw-versus-top5mean gap flags exactly this situation.

What the formula actually tracks, on this evidence, is **how exact the single best match
is**, not how well covered a topic is. Comparing the two closest matches makes this
concrete. W1's hypothesis names liraglutide and its nearest paper is titled "Liraglutide
in mild to moderate Alzheimer's disease: a phase 2b clinical trial," a near title-level
correspondence. S1's hypothesis names donepezil and its nearest paper is "A 24-week,
double-blind, placebo-controlled trial of donepezil in patients with Alzheimer's
disease," close but less exact. That difference, not the 41-paper coverage gap between
them, is what the ordering reflects.

**The corpus percentile, computed in the same-condition configurations, is the most
interpretable single output of this module.** U sits at the 99.5th percentile under
NV-Embed (more distant from its nearest neighbour than 99.5% of the corpus's own papers
are from theirs), while W1 sits at the 53.4th percentile, almost exactly the corpus
median, despite having the second-fewest matching papers of any hypothesis. This
concretely demonstrates why "novelty is 0.55" is not directly interpretable but "more
novel than 99.5% of the corpus" is.

**One anomaly flagged rather than explained.** S2 (CSF biomarkers), with the highest
coverage of any hypothesis (57 papers), scored at the 98.2nd percentile under NV-Embed,
nearly as novel-looking as U. S2 is also the only prediction-shaped hypothesis in the
set (item 8). With only one hypothesis of this shape, "question shape affects the score"
cannot be separated from "this particular hypothesis is unusual for some other reason."
Reported as an open question for a future, larger hypothesis set, not as a conclusion.

**The headline finding of this item: SPECTER2's dynamic range is roughly ten times
narrower than NV-Embed's**, measured in the same-condition, scale-coherent
configurations. SPECTER2's raw novelty values span approximately 0.0493 to 0.0778 across
the six hypotheses (a range of about 0.03); NV-Embed's span approximately 0.1923 to
0.5497 (a range of about 0.28). SPECTER2's leave-one-out corpus baseline spans 0.014 to
0.099; NV-Embed's spans 0.038 to 0.559. The practical consequence is visible directly:
under SPECTER2, U (zero matching papers) scores lower raw novelty (0.0749) than W2
(three matching papers, 0.0778), an inverted ordering. NV-Embed shows no such inversion.
For a downstream Gap Scorer that consumes the numerical value of a novelty score, not
merely its rank, this is evidence that NV-Embed-v2's space is the more usable of the two
here, independent of either model's retrieval accuracy.

### Side experiment: alternative novelty measures

Undertaken specifically to investigate the W1 anomaly, and additional to the six-step
brief. Three alternatives to `1 - max similarity` were tested against each hypothesis's
known corpus coverage as a reference ordering, on the two same-condition configurations
only (since the measures below compare hypothesis-to-paper similarities against
paper-to-paper similarities, which requires one consistent scale):

- **Top-k mean similarity**, swept over k = 1 (identical to the brief's formula, so the
  sweep contains the assigned measure rather than replacing it), 2, 3, 5, 10, 20.
- **Coverage density**, the fraction of the corpus scoring above a percentile threshold
  of that space's own paper-to-paper similarity distribution (90th, 95th, 99th
  percentiles, chosen to be scale-free across the two very differently-scaled spaces
  rather than using one fixed cosine value for both).
- **Distance to the corpus centroid**, included as a deliberately weak baseline expected
  to fail informatively, since it cannot represent topic-level structure.

**Result 1, the slope diagnostic.** The change in novelty score from k=1 to k=10 cleanly
separated W1 from every other hypothesis. Under NV-Embed, W1's slope (+0.2002) was
between two and four times steeper than the three well-covered hypotheses (S1 +0.0964,
S2 +0.0511, S3 +0.0825) and roughly five times steeper than U's (+0.0370, the flattest of
the six). A steep slope indicates one isolated close match with little supporting
literature; a flat slope, whether low or high, indicates a stable situation, genuine
density or genuine absence respectively. This required no new model calls, only
different arithmetic over similarities already computed for retrieval, and it is the
single clearest piece of evidence produced by this module for why the assigned formula
needs supplementing in the eventual Gap Scorer.

**Result 2, the measure comparison, honestly bounded.** Spearman correlation between
each measure's ordering and the six known coverage counts:

| Measure | SPECTER2 | NV-Embed |
|---|---|---|
| Brief's formula (k=1) | -0.371 | -0.200 |
| Top-10 mean | -0.486 | -0.600 |
| Density, 90th percentile | -0.754 | -0.177 |
| Centroid distance | +0.200 (wrong direction) | -0.543 |

At n=6, an exact permutation test requires |rho| at least 0.840 for two-tailed p < 0.05;
the strongest result obtained (-0.754) corresponds to p = 0.103, not significant. No
single measure won in both spaces. The claim these results support is narrower than
"measure X is best": every alternative tested improved on the brief's formula's
correlation with known coverage, in both spaces, roughly tripling the correlation
magnitude each time (SPECTER2 -0.371 to -0.754, NV-Embed -0.200 to -0.600), without
identifying which specific alternative a Gap Scorer should adopt. A larger, more diverse
hypothesis set would be required to distinguish between the alternatives with
statistical confidence. This distinction, a defensible directional finding without an
overclaimed specific winner, is deliberate and should not be collapsed in any summary of
this work.

---

## Item 8, Hypothesis selection

### Decision
Six hypotheses (the brief specifies "at least 5"), all phrased as questions, drawn only
from topics verified to be present in the corpus, mirrored with the Evidence
Verification module.

### Constraints in force before selection began
Question form, from the NV-Embed instruction template (item 4). Clinical-trial subject
matter, from the item 1 corpus audit, otherwise the novelty score measures Emily's
publication-type filter rather than the literature. Strong/weak/unusual tiering, from
Emily's brief, adopted here for consistency even though this module's brief does not
specify it.

### Why mirror Emily's set
The two modules score different things (evidence, novelty) for what should be the same
candidate gap. A shared set turns the two outputs into two columns of one table rather
than two unrelated analyses, and removes a degree of freedom, if the sets differed, any
disagreement between modules would have two possible explanations rather than one.

### The corpus check that changed the set
Initial candidates were chosen by domain plausibility and checked afterward against the
actual corpus text and tags, a keyword search over title, abstract and tags for each
candidate's subject terms.

Two of five initial candidates failed the check:
- **Gut microbiome** (initially the unusual slot): 3 keyword matches, 1 genuine, a real
  2023 probiotic trial. Not unrepresented, so a novelty score for this hypothesis would
  have been driven by a single paper rather than reflecting a genuine absence.
- **Amyloid PET imaging** (considered as a second strong slot): 42 matches, but 55%
  (23 of 42) were the same anti-amyloid antibody trials being used for another
  hypothesis, since amyloid PET is the primary endpoint in those trials. Using it would
  have made two hypotheses non-independent, drawing on the same underlying papers.

Verified zero-coverage alternatives for the unusual slot: photobiomodulation and
near-infrared light therapy (0), focused ultrasound / blood-brain-barrier opening (0),
antiviral or herpes-targeted treatment (0). Antiviral chosen because it corresponds to a
real, actively debated causal hypothesis with an actual Phase 2 trial in progress
(valacyclovir) outside this corpus, so a high novelty score would point at something
real rather than at an absurd or nonsensical claim, and because it is a drug-repurposing
hypothesis, the same shape as the Swanson literature-based-discovery lineage this whole
project descends from.

### A confound identified and corrected
The first corpus-checked set (donepezil, anti-amyloid antibodies as the two strong
hypotheses; exercise and omega-3 as the two weak) had every strong hypothesis as a drug
and every weak hypothesis as not, meaning any strong/weak separation in the results could
have been explained by drug-name vocabulary rather than genuine coverage difference (drug
names are rare, distinctive tokens an encoder can match on strongly, independent of
broader clinical content). Corrected by ensuring each tier contains at least one drug and
one non-drug hypothesis. This required moving one weak-tier drug into the set (GLP-1
agonists, 7 papers) and finding a non-drug hypothesis in the strong tier, CSF biomarkers,
57 papers, which surfaced the shape distinction below.

### A structural corpus finding surfaced by the search for a non-drug strong hypothesis
No non-drug *intervention* has substantial coverage in this corpus: cognitive training 2
papers, multidomain lifestyle 2, diet 1, music/art therapy 1, rTMS/tDCS 3. The only
well-covered non-drug topics (CSF biomarkers 57, MRI 37, amyloid PET 42) are measurement
and prediction questions, not interventions. This is a genuine property of a corpus built
entirely from trial and observational-study literature (item 1), and it is the direct
reason the strong non-drug hypothesis (CSF biomarkers) has a different question shape
from every other hypothesis in the set.

### Intervention versus prediction questions
An intervention (or trial-shaped) question asks whether *doing* something changes an
outcome, matching PICO's standard Intervention/Comparator/Outcome structure with a
treatment in the Intervention slot. A prediction (or prognostic) question asks whether
*measuring* something forecasts an outcome, with a biomarker or measurement filling the
Intervention slot instead. The two shapes draw on different abstract vocabulary (trial
language: randomised, placebo-controlled, treatment arm, versus cohort language:
longitudinal, baseline, hazard ratio, predictive value). Since the CSF hypothesis is the
only prediction-shaped question in the six, its results are watched separately, if it
behaves unexpectedly relative to its coverage (57 papers, the highest of the six),
question shape is a candidate explanation alongside coverage.

### The final six

| Slot | Hypothesis | Papers | Type | Shape |
|---|---|---|---|---|
| S1 | Donepezil / cognitive function | 48 | drug | intervention |
| S2 | CSF biomarkers / predict decline | 57 | non-drug | prediction |
| S3 | Anti-amyloid antibodies / decline | 37 | drug | intervention |
| W1 | GLP-1 agonists / decline | 7 | drug | intervention |
| W2 | Aerobic exercise / decline | 3 | non-drug | intervention |
| U | Antiviral (HSV) / progression | 0 | drug | intervention |

Coverage gradient 57, 48, 37, 7, 3, 0, monotone by construction.

### Rejected
Choosing hypotheses by domain plausibility alone without checking the corpus, this is
exactly what produced the two failed candidates above and would have propagated into
misleading novelty numbers if not caught.

### Outcome

Full numbers are reported in item 7 above and in the README, section 8.3. The novelty
orderings did not follow the coverage gradient this set was constructed around. W1 (7
matching papers) scored as the least novel or near-least novel hypothesis of all six
under both models, which is the opposite of what its coverage would suggest, and this
turned out to be the most informative single result the module produced, since it
demonstrates the assigned formula's core limitation directly rather than through argument
alone.

The design choices made here are what allowed that result to be diagnosed rather than
left as an unexplained anomaly. Because each hypothesis's coverage had been measured
against the actual corpus rather than assumed, the mismatch between coverage and novelty
was visible. Because the drug-versus-non-drug confound had been deliberately broken
across tiers, drug-name vocabulary could be ruled out as the explanation. What remained
was the extreme-value mechanism: a single near-exact match dominating a statistic that
looks only at the closest paper.

---

## Item 9, Visualisation

### Decision
UMAP over t-SNE. Papers only, no hypotheses. Three embedding configurations plotted.
Coloured by predefined topic and by publication era, with silhouette scores computed in
both 2D and high-dimensional space. Then, after those scores contradicted the visible
figure, HDBSCAN run directly on the embeddings with no labels at all.

### Why UMAP
Three reasons, all relevant to what this figure needs to show. UMAP preserves more global
structure than t-SNE. t-SNE is known to produce misleadingly well-separated-looking
clusters at small sample sizes, and 219 points is small enough for that to be a real
concern rather than a theoretical one. And t-SNE explicitly does not preserve distance
*between* clusters, which matters because part of the point is comparing whether one
model's clusters look tighter than another's. UMAP with a fixed `random_state` is also
reproducible across runs, which t-SNE's stochastic optimisation is not.

The honest caveat, stated in the write-up rather than hidden behind a confident figure:
at 219 points both techniques are somewhat unstable, and neither preserves distance in a
fully interpretable way.

### Why hypotheses are excluded
The brief asks whether *papers* form meaningful clusters; hypotheses were never part of
that question, and 6 points against 219 would be visually negligible anyway. There is
also a technical reason: hypothesis vectors are differently conditioned (adapter or
instruction), and forcing them into the same projection as uniformly-encoded paper
vectors risks their position reflecting the encoding difference rather than a genuine
topical relationship, reintroducing the scale problem in a context where it could not be
easily diagnosed.

### Why all three SPECTER2 and NV-Embed configurations, corrected mid-item
The first version of this plan included only SPECTER2 proximity and NV-Embed
uninstructed. On review this was a default rather than a considered choice: SPECTER2's
adhoc_query papers were also fully encoded, and item 3 had found the two adapters produce
only 2 to 3 of 5 overlap in retrieval. If retrieval differs that much, cluster structure
might visibly differ too, and that would be a third independent line of evidence on the
adapter question. The adhoc_query row was added before running.

NV-Embed has no equivalent second configuration to compare, since item 4 established that
documents never receive an instruction, and 512 versus 2048 is a token-length variant
already tested in item 6.

### Why the approach changed partway through
Silhouette scores against the five predefined topic groups came back within 0.1 of zero
in every configuration, apparently indicating no structure at all. This contradicted what
the NV-Embed panel visibly showed, where the donepezil and anti-amyloid groups clearly
occupy separate regions.

Three properties of the *labelling*, not the embeddings, explain the discrepancy: 90 of
219 papers (41%) fell into a deliberately heterogeneous "Unclassified" bucket whose
inclusion drags any silhouette score toward zero; two of the five groups had only 3
papers each, too few for a stable within-group distance estimate; and the CSF and
anti-amyloid groups genuinely overlap by construction, sharing 23 papers, since CSF and
PET measurements are endpoints in antibody trials.

The conclusion was that the predefined labels were the limiting factor, which is what
motivated running an unsupervised method that requires no labels.

### Why HDBSCAN over k-means
K-means requires the number of clusters up front, which is exactly the assumption being
avoided, and forces every point into some cluster. HDBSCAN finds however many clusters
the data supports, handles varying density, and explicitly labels points that belong to
no cluster as noise. Given 41% of the corpus had already failed to match any keyword
pattern, having an honest noise category rather than a forced assignment mattered.

Clustering was run on the original embedding vectors, not the 2D projection, since
clustering on a layout that has already discarded information is less trustworthy.

### Results
SPECTER2 proximity: 2 clusters, 127 of 219 unclustered (58%). Cluster 0 holds 86 of the
92 clustered papers and its top terms are trial-methodology vocabulary, so it is one
undifferentiated mass rather than a topic.

NV-Embed uninstructed: 5 clusters, 119 of 219 unclustered (54%), each topically coherent
by inspection: anti-amyloid antibodies (60), cholinergic-pathway drugs (17), lifestyle
and supplement biomarker studies (12), antipsychotics for agitation (6), antidepressants
for depression and apathy (5).

Full tables and figures are in the README, section 8.5.

### What the unsupervised approach found that the keyword labels could not
Two sub-literatures absent from the five predefined groups, both concerning symptom
management rather than disease modification or biomarkers, an axis of the corpus that had
not been anticipated. Drug-class generalisation beyond the keyword list, with
physostigmine and nicotine grouped alongside donepezil and galantamine despite neither
appearing in the search pattern. And recovery of a larger anti-amyloid group than the
keyword search defined, 60 papers against 37 keyword-matched.

### The methodological point worth carrying forward
Testing whether an embedding space contains structure by scoring it against groups you
defined in advance only tests whether *your* groups are recoverable. It cannot see
structure the encoder found but your labels missed. Running the unsupervised method
second, after the supervised one produced a misleading near-zero result, turned out to be
the more informative of the two, and would be the better starting point next time.

---

## Item 10, What counts as a result

### Decision
Report results in three confidence tiers rather than as a flat list, and report failures
and unestablished questions explicitly alongside findings.

### Reasoning
A proof of concept that reports only "embeddings were generated, retrieval ran, here is a
projection" has demonstrated that code executes, which is not a finding. The distinction
that matters is between *outputs*, things the pipeline produced, and *findings*, things
now known that were not known before and that would change a decision.

The results from this module genuinely differ in confidence: some are direct measurements
where sample size is irrelevant, some are observations on a single 219-paper
single-disease corpus, and some rest on five or six data points. Presenting all three as
equivalent would be misleading in either direction, overstating the weak results or
understating the solid ones. The three tiers, measured facts, single-corpus findings, and
suggestive patterns, are carried through into the README so that anything quoted from it
carries its confidence level with it.

### What belongs in each tier
Measured facts: the tokenizer asymmetry, the truncation control result, the metric
equivalence and its measured cost, the dynamic-range difference between the two models,
and the adapter sensitivity of retrieval.

Single-corpus findings: the novelty formula's demonstrated failure mode on W1, the
clustering difference between the two models, the finding that unsupervised discovery
outperformed supervised checking, the degree of cross-model retrieval agreement, and the
absence of any detectable era structure.

Suggestive patterns: the evidence-versus-novelty correlation with the Evidence
Verification module (n=5), the alternative novelty measures outperforming the assigned
formula (n=6, none significant), and the possible question-shape effect on S2 (n=1).

### Why failures are reported rather than omitted
Three things went wrong in ways worth recording: the supervised clustering approach was
the wrong first choice and had to be replaced mid-item; the section-label stripping
decision was reversed after measurement contradicted the reasoning behind it; and over
half the corpus does not cluster in either model. Each is a real property of this work,
and a proof of concept that names its limits is more useful to whoever builds the next
stage than one that presents only what worked.

Equally, three questions could not be answered and are stated as such: which model
retrieves better (no relevance judgements exist), which alternative novelty measure a Gap
Scorer should adopt (not identifiable at n=6), and whether the adapter and instruction
disagreements have a correct answer (only that they differ, and by how much).

### The result that connects back to Part 1
Both assigned models measure association, not scientific value. Every training objective
in both papers optimises relatedness. The novelty score implemented here is a first
approximation layered on top of a relatedness signal, and its most informative result is
a demonstrated case where it fails.

That is direct evidence that the research gap identified in Part 1 of the project, the
absence of any general, reusable method for scoring candidate biomedical knowledge gaps
by scientific value rather than association strength, survives contact with two current
state-of-the-art encoders. This is the single most consequential output of the module and
the natural thing to carry into the next stage.
