#!/usr/bin/env python3
"""Run the unmodified engine on Grid2D and compare every row with corrected/grid2d_rows.jsonl (all fields except cpu_s).

Nothing in the engine is replaced, so its CPU-time test still decides one macro for seed 158. If your machine decides that
the other way, this reports DIFFERENT and names the seed; verifier/replay_engine.py then shows both outcomes without a clock.
usage: run_unmodified.py [--jobs N] [--repeat N] [--write FILE]     Exit 0 only if every run equals the corrected rows.
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from replay_engine import ROOT, grid, rates

SEEDS = sorted({json.loads(x)["seed"] for x in open(ROOT / "raw" / "rse3_rows.jsonl") if x.strip()})
FILE = ROOT / "corrected" / "grid2d_rows.jsonl"


def one(seed):
    return grid(seed, "NATURAL")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--write")
    a = ap.parse_args(); bad = 0
    want = [] if a.write else [json.loads(x) for x in open(FILE)]
    for n in range(a.repeat):
        with ProcessPoolExecutor(a.jobs) as ex: rows = [r for part in ex.map(one, SEEDS) for r in part]
        if a.write:
            open(a.write, "w").writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows); return
        differ = [x["seed"] for x, y in zip(want, rows) if x != y] + ["row count"] * (len(want) != len(rows)); bad += bool(differ)
        print(f"run {n + 1}: {len(rows)} rows, {len(differ)} different" + (f", in {sorted(set(map(str, differ)))}" if differ else ""))
        print(json.dumps(rates(rows)))
    print("UNMODIFIED RERUN PASS" if not bad else f"DIFFERENT in {bad} of {a.repeat} runs")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
