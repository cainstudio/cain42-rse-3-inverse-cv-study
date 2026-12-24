# Erratum, 24 December 2026

`REPORT.md` presents the Grid2D wrong rates and operation counts as if a rerun would give them again. It may not: one macro decision for seed 158 depends on CPU time.

**The corrected Grid2D results are the right-hand column.** The unmodified engine gave them in all four of Grokbot's reruns and in all five of CAIN's on 24 December 2026. The rows are in `corrected/grid2d_rows.jsonl`; 64 of 880, all for seed 158, differ from the originals.

| Grid2D | As first published (macro dropped) | **Corrected (macro kept)** |
|---|---|---|
| `GD_G0_FIRSTFIT` solve rate | 0.725 | 0.725 |
| `GD_G0_FIRSTFIT` wrong rate | 0.1205 | 0.1182 |
| `GD_G0_FIRSTFIT` ops | 393,849 | 396,087 |
| `GD_G3_CVMETA` solve rate | 0.7318 | 0.7318 |
| `GD_G3_CVMETA` wrong rate | 0.1136 | 0.1114 |
| `GD_G3_CVMETA` ops | 1,062,106 | 1,069,753 |

LogicCirc is not affected. No conclusion changes. `REPORT.md` and `raw/` are kept as published. Check with `verifier/run_unmodified.py`.

**Limit.** The engine still contains the CPU-time test. A slow or busy machine could drop the macro again; `run_unmodified.py` then reports `DIFFERENT` and names the seed. `verifier/replay_engine.py` shows both outcomes without a clock.
