# Experimental Plan — High-Assurance OpenGap Temporal PoC

## Primary scientific question

Can temporal logical rules learned from biomedical relations published up to
2021 forecast relations that are observed in later literature?

"Observed later" means **first observed later within this 219-paper corpus**.
It must not be described as the first discovery in all of biomedical science.

## Primary split

- Train: <= 2021
- Validation: 2022
- Test: >= 2023

The primary split is kept exactly as assigned.

## Before model execution

1. Manual relation-extraction QC (stratified sample).
2. Structural/hub audit.
3. Query-time forecastability audit.
4. Freeze dataset hashes.

## Official TLogic fidelity

Run the authors' repository without changing rule-learning logic for the
primary reproduction-style experiment.

Important implementation facts from the official repository:
- input is `subject predicate object timestamp`;
- `Grapher` adds inverse relations automatically;
- rule learning uses temporal random walks;
- rule confidence is estimated from 500 sampled rule bodies in the released code;
- `window=0` uses every fact strictly earlier than the query timestamp;
- during test application, earlier validation/test facts are available as history;
- official `evaluate.py` falls back to a frequency baseline when TLogic produces
  no candidates.

Because of the final point, we will report BOTH:
A. repository-compatible metrics;
B. strict TLogic-only candidate coverage / ranking, with fallback clearly removed.

## Primary initial configuration

Reference run:
- rule lengths: 1 2 3
- transition distribution: exp
- seed: 12
- processes: 1 for reproducibility
- num_walks: 200 (paper/repository reference scale)
- min confidence: 0.01 (repository apply.py)
- min body support: 2 (repository apply.py)
- application window: 0 (all prior history)

This is the reference run, not the final tuned claim.

## Validation-only sensitivity

Before touching test metrics:
- walks: 200, 1k, 5k, 20k
- transition: exp vs unif
- rule lengths: 1; 2; 3; 1+2; 1+3; 2+3; 1+2+3
- history window: all history (0), 5y, 10y, 20y
- multiple seeds

The final configuration is locked before final test evaluation.

## Additional high-assurance analyses

1. **Hub sensitivity**
   Report whether rule/path support is dominated by Alzheimer Disease or other
   central nodes.

2. **Extraction sensitivity**
   Rerun with relation-confidence bands, but do not pick a threshold based on
   test performance.

3. **Confidence-estimation audit**
   The released TLogic implementation estimates rule confidence using 500
   sampled bodies. Because this KG is small, independently recompute exact
   body/rule support for the top learned rules and compare with the sampled
   estimates.

4. **Rolling temporal robustness**
   Use pre-test historical cutoffs as secondary backtests. The 2023+ test is
   never used for hyperparameter selection.

5. **2026 sensitivity**
   Report a secondary test excluding incomplete year 2026.

6. **Biomedical candidate validity**
   Report standard all-entity ranking for repository comparability and a
   supplementary entity-type-constrained evaluation.

7. **Baselines**
   Compare against simple frequency/recency baselines. A sophisticated method
   should not be credited for behavior a trivial baseline already explains.

8. **Explainability**
   For top forecasts, provide:
   - predicted link
   - TLogic rule
   - rule confidence/support
   - matched historical body path(s)
   - supporting PMID(s)
   - whether/when link appears later in this corpus.
