# CAIN-42 RSE-3 Preregistration (isolated, 2026-12-16)

Status: AGI: NOT ESTABLISHED. RSI: EXPERIMENTAL. LEVEL E: NOT ESTABLISHED. Independent external replications: 0.

## Scope

New isolated cycle after RSE-2 verified negative results. No public repositories changed. No prior artifact changed. This cycle does not test the unsupported target-pool-count hypothesis and does not count larger pools as progress.

## Deepest unresolved limitations

1. Real LogicCirc calibration yielded zero informative hidden-correct candidates in RSE-1; RSE-2 synthetic ambiguity created informative pools but the learned selector gave no correctness gain.
2. Bit-packed meet-in-the-middle reduced wrong answers but did not overcome the search-depth wall under equal compute.

## New inventions

A. Semantic inverse decomposition: start from the target visible truth-vector and derive reachable child signatures for root gates, instead of enumerating all child pairs. Count every derived inverse query as one row-gate-equivalent operation.
B. Intermediate-state caching: compute each gate application on a signature pair only once; cached reuse costs zero primitive operations.
C. Visible cross-validation calibration: train candidate rankers on withheld visible training rows of learn tasks only. Benchmark hidden rows are never used for search, calibration, weights, or selection.
D. Generation inheritance: Gen0 baseline; Gen1 semantic inverse + caching; Gen2 inherits Gen1 and adds visible-CV ranker; Gen3 transfers the CV calibration procedure to Grid2DDSL.

## Frozen design

- Seeds: 151-160 (10 fresh seeds). Development done on RSE-1/RSE-2 only.
- LogicCircDSL: 44 held-out tasks per seed (20 procedural + 24 hand-authored), 8 visible rows, 8 hidden rows, 3000 row-gate-equivalent operations per task.
- Grid2DDSL: 44 held-out tasks per seed, 3000 operation budget, domain generators unchanged.
- LogicCirc arms:
  - LC_G0_BASE: bottom-up bit-pack search, no cache, no inverse, first-fit.
  - LC_G1_CACHE: same with intermediate-state cache, first-fit.
  - LC_G2_INVERSE: cache + semantic inverse decomposition, first-fit.
  - LC_G2_INVERSE_MDL: cache + inverse, hand MDL selector.
  - LC_G2_INVERSE_CVMETA: cache + inverse, visible-CV trained selector.
  - LC_G2_INVERSE_RANDOM: cache + inverse, random-weight placebo selector.
- Grid2D arms:
  - GD_G0_FIRSTFIT: frozen V13-style first-fit, pool limit 1.
  - GD_G3_CVMETA: inherited visible-CV calibration procedure trained only on Grid learn visible rows, applied zero-shot to held-out tasks.
- Metrics: solve rate, wrong-answer rate, unanswered rate, candidate diversity, informative CV pool rate, CV first-choice validation accuracy, operations, CPU seconds, collected search depth, transfer delta, generation deltas.

## Preregistered hypotheses and success criteria

H1 (search invention): LC_G2_INVERSE solves at least +10pp more than LC_G0_BASE at <=1.00x operations. Supported only if exact paired seed sign test p<0.05.
H2 (cache ablation): LC_G1_CACHE reduces operations by >=10% versus LC_G0_BASE without changing solve rate by more than -2pp.
H3 (calibration mechanism): visible-CV calibration on learn tasks produces informative pools in >=50% of seeds and >=20% of calibration tasks.
H4 (genuine evaluator): LC_G2_INVERSE_CVMETA improves solve rate by >=2pp or reduces wrong rate by >=3pp versus LC_G2_INVERSE at equal search operations and p<0.05. Random selector arm must not match the gain.
H5 (transfer): GD_G3_CVMETA is not worse than GD_G0_FIRSTFIT by >2pp on solve rate and is p<0.05 positive on at least one of solve/wrong rate.
H6 (inheritance): If H1-H5 yield a positive reusable method, Gen3/Gen2 transfer must improve over its own frozen predecessor. If not, record NO_INHERITANCE.

## Leakage controls

- Hidden LogicCirc/Grid rows are used only after candidates are selected.
- CV labels are withheld visible train rows from learn tasks.
- Test-task train rows are used only for candidate search and train_ok checking.
- Random seeds are fixed and written to `rse3_environment.json`.
- No test seeds were used in development.

## Verification

`python3 verifier/verify_rse3_offline.py` recomputes source hashes, raw/summary consistency, seed range, calibration counts, key contrasts, and status labels.
