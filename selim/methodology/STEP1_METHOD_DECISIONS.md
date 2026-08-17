# Step 1 Method Decisions

## Finding from the live PubTator3 response

In the current PubTator3 BioC JSON export, binary relation arguments are
embedded in `relation.infons.role1` and `relation.infons.role2`. The `nodes`
field can contain a single evidence/reference node. The parser therefore uses
the normalized role objects rather than assuming two BioC nodes.

## Directionality

PubTator3 relation extraction is based on BioREx/BioRED-style relation
annotations. We do not assume that `role1 -> role2` is a biological
subject/object direction.

For TLogic we need a stable head/tail ordering, so the primary graph uses a
deterministic *schema* orientation:

- Chemical -> Gene
- Chemical -> Disease
- Gene -> Disease
- same-type pairs: normalized-ID lexical order

This is explicitly not interpreted as causality.

## Relation labels

We preserve:
- raw PubTator label (`relation_raw`)
- canonical label (`relation`)
- PubTator relation score (`relation_score`)

For example:
- `Association` -> `ASSOCIATE`
- `Negative_Correlation` -> `NEGATIVE_CORRELATE`

No score threshold is imposed before seeing the corpus-wide distribution and
manual QC results.

## Next quality gate

Before the full TLogic graph is frozen:
1. run a temporally stratified smoke test;
2. inspect extracted relations manually;
3. run all 219 papers;
4. inspect relation-type and entity-pair support by split;
5. decide data-driven relation/score filters;
6. only then build train/validation/test temporal quadruples.


## v4 parser/filter correction

A live 9-paper smoke test produced 35/35 successfully parsed PubTator relations
but zero primary relations. The failure was not biomedical coverage: the
canonical relation-label function still emitted `ASSOCIATION` and
`NEGATIVE_CORRELATION`, while the strict primary vocabulary expected
`ASSOCIATE` and `NEGATIVE_CORRELATE`.

v4 fixes this alias mapping and adds pre-filter diagnostics so future schema or
vocabulary changes cannot silently collapse the primary graph to zero.


## v5 pilot findings and correction

The temporally stratified 9-paper pilot returned:
- 35 parsed relations;
- 34 admitted to the primary graph;
- 26 unique primary entities;
- 6/9 papers with at least one primary relation.

The one rejected relation was not an invalid biomedical record. PubTator used
the raw label `Comparison`, which the canonical vocabulary had not yet mapped
to `COMPARE`. v5 adds `COMPARISON -> COMPARE`.

The pilot relation mix was strongly imbalanced:
- 24 NEGATIVE_CORRELATE
- 8 ASSOCIATE
- 2 POSITIVE_CORRELATE
- 1 COMPARISON/COMPARE

This pilot is too small to decide the final TLogic relation vocabulary. v5
therefore adds corpus-wide diagnostics by chronological split, relation-score
bins, and temporal recurrence of typed triples. These statistics will be used
before any relation-type or confidence-score filtering is frozen.


## v6 data-governance correction

The full 219-paper run showed the live PubTator export contains labels such as
`Cotreatment` and `Bind` in addition to labels represented by the current API
vocabulary. A high-quality pipeline should not drop valid normalized
Chemical/Gene/Disease relations solely because a hard-coded vocabulary is
stale or differently named.

v6 therefore:
- maps obvious naming aliases (`Cotreatment -> COTREAT`,
  `Comparison -> COMPARE`);
- preserves `BIND` as `BIND` and flags its vocabulary status;
- makes entity validity/type/normalization the primary admission gate;
- defers semantic relation filtering to an explicit downstream analysis.

v6 also separates source-level evidence occurrences, unique temporal facts,
and first appearances, and adds an exhaustive TRAIN-only cyclic-path audit.
