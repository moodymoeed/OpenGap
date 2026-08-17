# Step 1 — Relation Extraction Design

## Goal

Convert the shared Alzheimer PubMed corpus into an **auditable temporal biomedical relation table**:

`head | relation | tail | publication_year | PMID`

This is not yet TLogic training. This is the data foundation on which TLogic will operate.

## Why PubTator3

PubTator3 provides precomputed normalized biomedical entities and BioREx relation annotations for PubMed literature. For this PoC we keep only:

- Chemical
- Gene
- Disease

in the primary graph so the temporal module stays compatible with the team's KG module.

## Quality rules

1. **No co-occurrence-as-relation shortcut.** Two entities appearing in one abstract are not automatically a biomedical relation.
2. **Keep provenance.** Every relation retains PMID, paper title and publication year.
3. **Prefer normalized IDs.** Synonyms such as different surface forms should map to the same ontology identifier where PubTator provides one.
4. **Keep raw extraction.** `relations_all.csv` is the audit layer.
5. **Build a stricter primary graph.** `relations_primary.csv` contains only Chemical/Gene/Disease relations with normalized identifiers.
6. **Do not hide extraction uncertainty.** A deterministic manual review sample is generated.
7. **Do not collapse repeated observations yet.** TLogic should be able to see temporal occurrences. A separate first-appearance table will be created in Step 2 for OpenGap's "emergence" evaluation.

## Output schema

Important columns:

- `pmid`: evidence source
- `year`: publication year; timestamp in the first temporal PoC
- `head_key`, `tail_key`: normalized graph entity keys
- `head_name`, `tail_name`: human-readable surface forms
- `head_type`, `tail_type`: Chemical/Gene/Disease
- `relation`: PubTator/BioREx relation label
- `relation_infons_json`: untouched relation metadata for auditability
- `orientation_changed`: whether the primary graph applied deterministic canonical orientation

## Before moving to Step 2

We require:

- no duplicated input PMIDs;
- no missing publication years;
- API coverage reported;
- relation distribution reported;
- entity-type pair distribution reported;
- 20–25 manually reviewed relation examples;
- questionable relation types identified before TLogic training.

Only after this QC do we freeze the Step-1 graph.
