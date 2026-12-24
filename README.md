# RSE-3: inverse decomposition, caching and visible cross-validation

**Result: negative.** The preregistered hypotheses were not supported and nothing was inherited. See [REPORT.md](REPORT.md).

AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED · Independent external replications: 0

## Check it

Python 3.10 or newer, no packages, no network.

```sh
sha256sum --quiet -c SHA256SUMS                       # the files are the published ones
python3 -B verifier/verify_rse3_offline.py            # recorded numbers agree with each other
python3 -B verifier/run_unmodified.py                 # runs the unmodified engine: Grid2D, about 10 seconds
python3 -B verifier/replay_engine.py --logic --jobs 4 # both outcomes without a clock, and LogicCirc: about 30 seconds on 4 cores
```

`run_unmodified.py` changes nothing in the engine and must end with `UNMODIFIED RERUN PASS`: all 880 Grid2D rows equal [corrected/grid2d_rows.jsonl](corrected/grid2d_rows.jsonl). **Those corrected rows replace the Grid2D table in `REPORT.md`.**

`replay_engine.py` must end with `REPLAY PASS`: all 880 Grid2D rows and all 2,640 LogicCirc rows equal the originally published ones in `raw/`, in every field except CPU time.

## Why an outside rerun got other numbers (audit area 11)

A Grokbot audit in December 2026 reran `experiments/run_rse3.py` and got different Grid2D wrong rates (0.1182 and 0.1114) and operation counts. The auditor was right: **that script is not reproducible.** `engine/target_engine.py` keeps a learned macro only if it also passes a CPU-time limit, so one borderline macro for seed 158 can be kept on one run and dropped on the next.

`replay_engine.py` takes the clock out of that one decision and computes both outcomes. "Dropped" gives exactly the published rows. "Kept" gives exactly the auditor's numbers. The solve rates are the same either way (0.7250 and 0.7318), so the conclusion does not change.

The engine and the published data are unchanged. This is CAIN's own rerun, not an independent replication.
