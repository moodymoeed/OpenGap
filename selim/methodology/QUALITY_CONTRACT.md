# Quality Contract — OpenGap Temporal PoC

The target is a research/engineering-grade PoC, not a one-off demo.

## Non-negotiable controls

1. **Immutable source layer**
   - Original PubMed CSV is never edited in place.
   - PubTator raw responses are cached.
   - SHA-256 hashes identify the exact inputs/derived layers.

2. **Provenance**
   - Every extracted relation retains PMID and publication year.
   - Aggregated temporal facts retain all supporting PMIDs.

3. **No silent semantic invention**
   - Co-occurrence is not treated as a relation.
   - Canonical head/tail ordering is a storage convention, not causality.
   - Unknown/legacy PubTator relation labels are preserved and flagged, not silently discarded.

4. **Temporal leakage controls**
   - Train: <=2021
   - Validation: 2022
   - Test: >=2023
   - Body evidence for a query must precede the query timestamp.
   - Test link-level outcomes are not used for hyperparameter selection.

5. **Three temporal data layers**
   - evidence occurrence = source-level relation mention
   - temporal fact = unique (h,r,t,year), used for TLogic
   - first appearance = earliest year per (h,r,t), used for OpenGap emergence

6. **Pre-model feasibility audit**
   - entity/relation OOV
   - graph connectivity
   - exhaustive temporal cyclic paths of lengths 1/2/3 on TRAIN only
   - genuine future first appearances

7. **Robustness, not a single lucky run**
   - later TLogic experiments will use multiple random seeds
   - walk-count convergence sweep
   - extraction-score sensitivity analysis
   - rule-length ablation
   - simple forecasting baseline

8. **Auditability**
   - every transformation emits machine-readable QC
   - no unexplained dropped rows
   - deterministic sorting and random seeds
