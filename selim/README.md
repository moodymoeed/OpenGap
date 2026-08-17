# OpenGap Temporal PoC - Final Submission

**Researcher:** Yavuz Selim Baykal  
**Module:** Past Knowledge → Temporal Model → Predicted Missing Relations → Future Literature Validation  
**Primary model:** TLogic  
**Evaluation:** chronological / TGB-inspired

## What this package contains

This package is the final reproducible submission for the OpenGap temporal-evaluation proof of concept. It starts from the shared Alzheimer PubMed corpus, extracts normalized biomedical relations, builds a temporal knowledge graph, evaluates TLogic under chronological splits, and tests whether temporal rules can surface relations that later occur in held-out literature.

The main scientific report is:

`report/Selim_OpenGap_Temporal_Module_Final.md`

The compact machine-readable metric table is:

`results/FINAL_RESULTS.csv`

## Primary research question

Can temporal logical rules learned from biomedical relations published up to 2021 forecast relations that are observed in later literature?

“Observed later” means first observed later **within this 219-paper corpus**. It is not claimed to be the first discovery in biomedical science.

## Data and temporal split

Input corpus:

`data/alzheimer_pubmed.csv`

The final temporal graph uses normalized Chemical, Gene, and Disease entities and publication year as the timestamp.

Frozen chronological split:

- Train: <= 2021
- Validation: 2022
- Final test: >= 2023

The final graph produced during the experiment contained:

- 272 unique entities
- 740 source-level relation occurrences
- 698 unique temporal facts
- 545 unique typed triples
- 573 train facts
- 32 validation facts
- 93 final-test facts

## Frozen TLogic configuration

The configuration was selected using only historical validation/backtests before the 2023+ final test was opened.

```text
rule lengths      = 1, 2, 3
random walks      = 1000
transition        = exp
history window    = 0 (all earlier history)
processes         = 1
reference seed    = 12
PYTHONHASHSEED    = 0
```

Reference TLogic repository commit used during the experiment:

`9f6ffa3cc5c112226dc2537983b6bb33d4ef295e`

The core TLogic rule-learning and rule-application algorithm was not modified.

## Key final results

### Untouched 2023+ test - strict first-appearance relations

The strict subset contains exact triples that were not previously observed, while the head entity, tail entity, and relation type were already known historically.

| Metric | Result |
|---|---:|
| N | 22 |
| Candidate coverage | 90.9% |
| Target coverage | 54.5% |
| Hits@1 | 0.0% |
| Hits@5 | 18.2% |
| Hits@10 | 40.9% |
| MRR | 0.074 |

Nine Hits@10 were distributed across seven source PMIDs.

### Autonomous OpenGap gap generation

A one-shot 2023 forecast was also run without using future `(head, relation)` test-query contexts.

```text
Subject–relation contexts attempted: 1,008
Contexts producing candidates:         433
Unique missing triples generated:    10,359
```

Autonomous future-link hit rates:

| Top predictions | Future hits | FLHR |
|---|---:|---:|
| 10 | 1 | 10% |
| 25 | 2 | 8% |
| 50 | 3 | 6% |
| 100 | 5 after structural filtering | 5% |

Structural filtering removed 100 self-loops and 680 historically unsupported relation/type signatures, leaving 9,579 structurally admissible candidates.

### Hub sensitivity

Removing all historical edges incident to the Alzheimer Disease hub reduced non-hub strict Hits@10 from 45.4% to 13.8% (Δ = -31.5 percentage points).

This is an important limitation: a substantial fraction of the temporal signal is mediated by the domain-central disease hub.

## Main conclusion

**TLogic is better suited to OpenGap as an explainable temporal candidate generator than as a standalone scientific ranking model.**

The model can narrow the search space and often generate the eventual future entity among its candidates, but ranking quality on genuinely new relations is weaker. Automatic relation extraction and normalization also produce semantic artifacts. For this reason, TLogic predictions should feed downstream evidence retrieval, evidence verification, novelty/feasibility assessment, and final OpenGap ranking rather than being treated as scientific discoveries by themselves.

## Directory structure

```text
Selim_OpenGap_Temporal_PoC_Final/
├── README.md
├── CHECKSUMS.sha256
├── SUBMISSION_MANIFEST.md
├── data/
│   └── alzheimer_pubmed.csv
├── scripts/
│   ├── 01_extract_pubtator_relations.py
│   ├── 01_validate_extraction.py
│   ├── 02_build_temporal_layers.py
│   ├── 03_temporal_feasibility_audit.py
│   ├── 04_deep_structural_audit.py
│   ├── 05_prepare_official_tlogic_dataset.py
│   ├── 06_make_manual_relation_qc_sample.py
│   └── ... final TLogic evaluation / robustness scripts
├── results/
│   ├── FINAL_RESULTS.csv
│   ├── manual_relation_qc_sample_reviewed.csv
│   ├── manual_relation_qc_summary.txt
│   ├── deep_structural_audit.json
│   └── feasibility_audit.json
├── runtime_outputs/
│   ├── opengap_ad_final_frozen/
│   ├── *_rules.json
│   ├── *_cands_*.json
│   ├── *_FINAL_TEST_SUMMARY.json
│   ├── *_AUTONOMOUS_FLHR_REPORT.json
│   └── ... exact final runtime outputs
├── relation_outputs/
│   ├── relations_primary.csv
│   ├── evidence_occurrences.csv
│   ├── temporal_facts.csv
│   ├── first_appearance.csv
│   ├── entities.csv
│   └── ... extraction / audit outputs
├── methodology/
│   ├── EXPERIMENTAL_PLAN.md
│   ├── QUALITY_CONTRACT.md
│   ├── STEP1_METHOD_DECISIONS.md
│   ├── RELATION_SCHEMA.md
│   └── STEP1_README.md
└── report/
    └── Selim_OpenGap_Temporal_Module_Final.md
```

## Reproduction workflow

### A. Relation extraction and temporal graph preparation

Create a Python environment and install the extraction dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas requests
```

Then run:

```bash
python scripts/01_extract_pubtator_relations.py
python scripts/01_validate_extraction.py
python scripts/02_build_temporal_layers.py
python scripts/03_temporal_feasibility_audit.py
python scripts/04_deep_structural_audit.py
python scripts/06_make_manual_relation_qc_sample.py
python scripts/05_prepare_official_tlogic_dataset.py
```

The extraction pipeline preserves PMID/year provenance, keeps raw PubTator relation metadata, and does not treat co-occurrence as a semantic relation.

### B. Official TLogic environment

The official TLogic repository was run in a Python 3.10 Poetry environment.

The prepared dataset should be copied into:

`TLogic_official/data/opengap_ad/`

Run custom evaluation scripts from:

`TLogic_official/mycode/`

The final frozen experiment can be executed with:

```bash
PYTHONHASHSEED=0 poetry run python run_opengap_final_test.py \
  --source_dataset opengap_ad \
  --entities_csv /PATH/TO/outputs/entities.csv \
  --evidence_occurrences /PATH/TO/outputs/evidence_occurrences.csv \
  --confirm_final_test
```

Historical robustness analyses are implemented in the corresponding `run_opengap_*.py` scripts.

### C. Autonomous OpenGap evaluation

After producing the frozen final TLogic rules:

```bash
PYTHONHASHSEED=0 poetry run python generate_autonomous_opengap_flhr.py \
  --dataset opengap_ad_final_frozen \
  --rules YOUR_FROZEN_RULE_FILE.json \
  --cutoff 2023 \
  --evidence_occurrences /PATH/TO/outputs/evidence_occurrences.csv \
  --top_n 10 25 50 100
```

Then apply the post-hoc schema diagnostic:

```bash
PYTHONHASHSEED=0 poetry run python filter_autonomous_predictions_by_schema.py \
  --dataset opengap_ad_final_frozen \
  --predictions_csv /PATH/TO/AUTONOMOUS_GAP_PREDICTIONS.csv \
  --cutoff 2023 \
  --top_n 10 25 50 100
```

## Methodological safeguards

The package documents the following controls:

- source data are not edited in place;
- provenance is retained through PMID and publication year;
- train/validation/test chronology is fixed;
- test outcomes are not used for hyperparameter selection;
- repository-compatible and strict no-fallback evaluations are distinguished;
- multiple seeds and walk-count convergence were examined before the final test;
- hub and temporal-window sensitivity were audited;
- automatic future occurrence is not interpreted as biomedical truth;
- extracted relations receive separate semantic/manual QC.

See `methodology/QUALITY_CONTRACT.md` and `methodology/EXPERIMENTAL_PLAN.md`.

## Archival runtime state

This v2 package includes the exact local runtime artifacts used for the frozen final experiment under:

`runtime_outputs/`

These include:

- canonical frozen `train.txt`, `valid.txt`, and `test.txt`;
- `entity2id.json`, `relation2id.json`, and `ts2id.json`;
- the learned frozen TLogic rule JSON/TXT;
- the final candidate JSON;
- strict and first-appearance evaluation JSONs;
- query/provenance/paper-clustering tables;
- pre-test freeze and final-test manifests;
- query-conditioned FLHR outputs;
- autonomous prediction and FLHR outputs;
- schema-filtered autonomous prediction/report files.

The exact relation-extraction and temporal-layer outputs used upstream are also bundled under:

`relation_outputs/`

The external TLogic source repository itself is intentionally not vendored. The reference commit used during the experiment is recorded in this README and the frozen experiment manifest.

## Recommended file to read first

Start with:

`report/Selim_OpenGap_Temporal_Module_Final.md`

It contains the final interpretation, complete result tables, limitations, and poster-ready wording.
