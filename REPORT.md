# RSE-3 Final Report — Inverse Decomposition, Caching, and Visible-CV Calibration

Status: `AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED · INDEPENDENT EXTERNAL REPLICATIONS: 0`

Workspace: `/root/cain-work/rse3-inverse-cv-20261216`

## 1. Starting-state audit

- Prior artifacts were preserved in place; no historical result, source file, or report was overwritten.
- No git commit identifier exists because the active workspace root is not a git repository; exact source identity is recorded by SHA-256 in `raw/rse3_environment.json`.
- New isolated workspace contained copies of `domains.py`, `target_engine.py`, `base_v13_engine.py`, and `rse2_engine.py`.
- Frozen source hashes used for this run:
  - `PREREGISTRATION.md`: `b35907003908963e782877bb6b684a149cf8eda6b6f16557b339005a2932d2b7`
  - `domains.py`: `2834d6961dd9a8595828593200d68f4286d84190a983262786991f95bb2c5ff9`
  - `rse3_engine.py`: `4d057deee032bb3d6eff666ec74b1f423f64da98aa70be3d0eed8c9c7c9fb714`
  - `run_rse3.py`: `e4800214f8af8f3235809ed41de0e349addfe715664b23b0061218f7350cb136`
  - `target_engine.py`: `fffa4c6528ed15007bde7838a4ec1c740b3b96a464d15f8d2b40443115d3ccef`
- No publication, public repository modification, credential access, or external side effect occurred.

## 2. Bottleneck diagnosis

- RSE-2 established that bit-packed meet-in-the-middle reduced wrong answers but failed equal compute and did not cross the LogicCirc solve-rate wall.
- The decisive RSE-3 diagnostic is candidate-level, not ranking-level:
  - Across `440` LogicCirc evaluation tasks, only `10` tasks had any hidden-correct candidate in the generated pool.
  - In all `10` of those tasks, the first candidate was already hidden-correct.
  - Therefore the dominant failure is candidate-generation absence (`430/440` tasks), not evaluator selection loss.
- This directly explains why visible-CV calibration could not rescue the system: when hidden-correct candidates are absent, no evaluator architecture can rank them into the answer.

## 3. Competing hypotheses and rationale

- H1: inverse decomposition plus cache would raise solve rate by at least `+10pp` at equal operations.
- H2: intermediate-state caching would reduce operations by at least `10%` without solve loss.
- H3: visible held-out rows from learn tasks would produce enough informative pools to train a discriminator.
- H4: trained visible-CV evaluator would outperform first-fit and random ranking.
- H5: visible-CV evaluator procedure would transfer to Grid2DDSL without regression.
- H6: inheritance only if H1-H5 pass.
- Rationale: target pool expansion alone had already failed; candidate existence was the unresolved prerequisite.

## 4. Preregistered experiment plan

- File: `PREREGISTRATION.md`.
- Seeds: `151-160` (`10` seeds).
- Task split: procedural learn families disjoint from procedural test families; hand-authored LogicCirc tasks in held-out evaluation only.
- LogicCirc arms:
  - `LC_G0_BASE`: first-fit, no cache, no inverse.
  - `LC_G1_CACHE`: cache only.
  - `LC_G2_INVERSE`: cache plus inverse decomposition.
  - `LC_G2_INVERSE_MDL`: MDL selector ablation.
  - `LC_G2_INVERSE_CVMETA`: visible-CV trained selector.
  - `LC_G2_INVERSE_RANDOM`: random-weight control.
- Grid arms: `GD_G0_FIRSTFIT`, `GD_G3_CVMETA`.
- Operation budget: `3000` row-gate-equivalent operations per LogicCirc task; pool limit `8`.
- Success criteria and thresholds were frozen before execution in `PREREGISTRATION.md`.

## 5. Implemented changes

- `engine/rse3_engine.py` implements bit-packed truth-vector synthesis, unary/binary evaluation, cache instrumentation, inverse candidate derivation from target truth vectors, visible-CV calibration, feature extraction, weight fitting, MDL/random/meta selection, and a discovered NOT-involution pruning rule.
- `experiments/run_rse3.py` executes all preregistered arms and records per-task rows, per-seed summaries, provenance, environment, and source hashes.
- `experiments/probe_rse3_candidates.py` reruns the same search and records candidate-level train/hidden correctness to distinguish absent candidates from ranking failures.
- `experiments/analyze_rse3.py` computes arm metrics, paired seed deltas, exact two-sided sign tests, and inheritance criteria.
- `verifier/verify_rse3_offline.py` replay-verifies LogicCirc program statuses, source hashes, record counts, analysis consistency, and candidate-probe consistency.
- Engineering-agent note: the initial implementation had self-mutating expression lists and recursive AST stringification that caused runaway expression depth. This was fixed by snapshotting expression lists, caching AST utilities, and bounding expression cost. This is an engineering repair, not an autonomous CAIN discovery.

## 6. Full experiment results

### LogicCirc arms (`440` tasks each)

| Arm | Solve | Wrong | Mean pool | Ops | CPU s | Cache hits | Mean search depth |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LC_G0_BASE` | `0.0000` | `0.2977` | `2.3727` | `1,152,216` | `2.839` | `0` | `2.7432` |
| `LC_G1_CACHE` | `0.0227` | `0.3295` | `2.8182` | `1,127,704` | `3.462` | `34,002` | `3.2818` |
| `LC_G2_INVERSE` | `0.0227` | `0.3295` | `2.8182` | `1,127,704` | `3.457` | `34,002` | `3.2818` |
| `LC_G2_INVERSE_MDL` | `0.0227` | `0.3295` | `2.8182` | `1,127,704` | `3.436` | `34,002` | `3.2818` |
| `LC_G2_INVERSE_CVMETA` | `0.0227` | `0.3295` | `2.8182` | `1,127,704` | `3.485` | `34,002` | `3.2818` |
| `LC_G2_INVERSE_RANDOM` | `0.0227` | `0.3295` | `2.8182` | `1,127,704` | `3.488` | `34,002` | `3.2818` |

### Grid2DDSL arms (`440` tasks each)

| Arm | Solve | Wrong | Mean pool | Ops | CPU s |
|---|---:|---:|---:|---:|---:|
| `GD_G0_FIRSTFIT` | `0.7250` | `0.1205` | `0.8455` | `393,849` | `4.180` |
| `GD_G3_CVMETA` | `0.7318` | `0.1136` | `4.2295` | `1,062,106` | `11.320` |

### Candidate-level probe

| Arm | Mean hidden-correct candidates | Tasks with hidden-correct candidate | First candidate hidden-correct |
|---|---:|---:|---:|
| `LC_G0_BASE` | `0.0000` | `0/440` | `0` |
| `LC_G1_CACHE` | `0.1818` | `10/440` | `10` |
| `LC_G2_INVERSE` | `0.1818` | `10/440` | `10` |

## 7. Baseline, ablations, statistical and computational analysis

- H1: `LC_G2_INVERSE` vs `LC_G0_BASE` solve `+2.27pp`, sign-test `p=0.001953`; below preregistered `+10pp` threshold. Wrong rate worsened `+3.18pp`, `p=0.03125`. Verdict: NOT SUPPORTED.
- H2: cache operation ratio `0.9787` (`2.13%` reduction), below required `10%`; solve `+2.27pp`. Verdict: NOT SUPPORTED as efficiency discovery.
- H3 logic: `10` informative pools out of `131` multi-candidate pools (`7.63%`), informative in `6/10` seeds, mean first-candidate visible accuracy `0.8155`. Below required `20%` informative-pool rate; H3 NOT SUPPORTED.
- H3 Grid: `0` multi-candidate pools and `0` informative pools; evaluator fell back to prior. This is a calibration-design failure, not evidence of transfer.
- H4: visible-CV meta selector produced `0.00pp` solve and wrong-rate change versus inverse first-fit; random control identical. Verdict: NOT SUPPORTED.
- H5: Grid CV meta solve `+0.68pp`, wrong `-0.68pp`, sign-test `p=0.25`, with `2.70x` operations. Verdict: NOT SUPPORTED.
- All exact two-sided sign tests are in `raw/rse3_analysis.json`.
- Raw counts: `3,520` evaluation rows, `80` seed-arm summaries, `10` provenance records, `1,320` candidate-probe rows.
- Offline verifier: `18/18` checks passed.

## 8. New discoveries and retained primitives

- No primitive qualifies for retention under preregistered criteria.
- Diagnostic finding retained: candidate-generation absence is the dominant LogicCirc bottleneck; evaluator ranking was not the observed failure in this implementation.
- Engineering repair retained internally: bounded bit-packed expression generation with cached AST/canonical checks is required for feasible runtime.

## 9. Generational RSI findings

- G0: frozen first-fit baseline.
- G1: cache/inverse arm; small narrow solve gain but higher wrong rate and insufficient efficiency.
- G2: visible-CV evaluator; no measurable gain.
- G3: Grid transfer; statistically insignificant and costly.
- G4/G5: not authorized for promotion because G1-G3 did not meet inheritance criteria.
- Verdict: `NO_INHERITANCE`; no evidence of compounding recursive improvement.

## 10. Cross-domain transfer findings

- Grid solver baseline remained strong (`0.7250` solve), but visible-CV weights were never learned in Grid because no multi-candidate calibration pools were produced.
- The tiny Grid difference (`+0.68pp` solve, `-0.68pp` wrong) is not statistically supported and costs `2.70x` operations.
- No validated transfer of a discovery occurred.

## 11. Failures and unresolved limitations

- Correct programs remain absent for `430/440` LogicCirc tasks under the tested search representation.
- Visible-CV ambiguity informative rate was too low (`7.63%`) to train a reliable selector.
- Grid calibration failed at the candidate-generation prerequisite (`0` multi-candidate pools).
- Random-control and MDL arms were indistinguishable because the pool rarely contains multiple meaningfully different candidates.
- The hand-authored task slice accounts for all `10` observed LogicCirc solves; this is not broad problem-solving improvement.
- Initial implementation failure due runaway recursive expression construction was corrected before any recorded measurements; no fabricated results were retained.

## 12. Reproduction and verification instructions

```bash
cd /root/cain-work/rse3-inverse-cv-20261216
python3 -m py_compile engine/domains.py engine/target_engine.py engine/rse3_engine.py experiments/run_rse3.py
python3 experiments/run_rse3.py
python3 experiments/probe_rse3_candidates.py
python3 experiments/analyze_rse3.py
python3 verifier/verify_rse3_offline.py
```

- Full rerun should reproduce raw records, arm rates, and verdict.
- The offline verifier replay-evaluates all LogicCirc programs, checks source hashes, record counts, analysis consistency, and candidate-probe consistency.
- Tamper tests are implicit: changing a recorded program, status, count, or source file should produce a `FAIL` and non-zero exit.
- Independent external replication count remains `0`.

## 13. Next highest-value research cycle

- The next cycle should abandon evaluator tuning until candidate generation is solved.
- Highest-value direction: exact dynamic-programming or ROBDD/ANF-guided synthesis over the `256` reachable 8-row truth-table masks, with pruned minimal-expression reconstruction and equal-budget comparison against this cycle’s bit-packed enumerator.
- Required preregistration: ≥10 fresh seeds, held-out tasks, candidate-existence as the primary endpoint, solve/wrong secondary endpoints, operation-normalized comparisons, Grid or StrEditDSL transfer, and independent offline replay.

## 14. Precise determination

- CAIN-42 can now demonstrably diagnose that LogicCirc failure is primarily candidate-generation absence, not evaluator ranking, using candidate-level instrumentation.
- CAIN-42 can now implement and test bit-packed caching, inverse decomposition, visible-CV calibration, ablation arms, and offline replay verification inside an isolated cycle.
- CAIN-42 cannot yet demonstrably achieve broad LogicCirc improvement, a validated new primitive, evaluator learning, cross-domain transfer, or inherited recursive improvement.

AGI: NOT ESTABLISHED.

RSI: EXPERIMENTAL.

LEVEL E: NOT ESTABLISHED.

INDEPENDENT EXTERNAL REPLICATIONS: 0.
