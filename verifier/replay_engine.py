#!/usr/bin/env python3
"""Re-run the RSE-3 engine and compare every row with the published ones.

Why this exists: engine/target_engine.py keeps a mined macro only if it also passes a CPU-TIME test
(`c_s <= base_c * 1.05`). CPU time differs between runs, so one borderline macro can be kept on one machine and
dropped on another. The frozen engine is unchanged; this script takes the clock out of that one decision and runs
both outcomes for each seed:
  KEEP  the time test never rejects a macro
  DROP  the time test always rejects a macro
  NATURAL (used by run_unmodified.py) nothing is replaced; the clock decides, as in the original run
Both are fully deterministic. A published seed is REPRODUCED if every row equals one of the two outcomes, in every field
except cpu_s.

usage: replay_engine.py [--jobs N] [--seeds 151,158] [--logic] [--rows FILE] [--json FILE]
Exit code 0 only if every requested seed is reproduced.
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "experiments")]


def strip(rows):
    return [{k: v for k, v in r.items() if k != "cpu_s"} for r in rows]


def grid(seed, mode):
    import run_rse3 as R
    import target_engine as T
    dom, real, clock = R.GRID_2D_DOMAIN, T.synthesize_task, [1.0]

    def timed(*a, **k):
        r = real(*a, **k)
        clock[0] *= 2.0
        r.search_cpu_s = 0.0 if mode == "KEEP" else clock[0]
        return r

    learn, proc = dom.generate_procedural(seed=seed, n_per_fam=2)
    alg = T.discover_algebraic_laws(dom)
    if mode != "NATURAL": T.synthesize_task = timed
    try:
        lib, _ = T.mine_improved_library(dom, learn, R.OP_BUDGET, alg, evaluator=None, prefix="m_r3", max_unary=3, max_binary=2, use_inverses=True)
    finally:
        T.synthesize_task = real
    cal = R.grid_calibration(dom, learn, alg, lib, seed)
    meta = T.MetaEvaluator(mode="evolved", weights=list(cal["weights"]), pool_limit=R.POOL_LIMIT, adaptive_pool=False)
    first = T.MetaEvaluator(mode="first_fit", pool_limit=1, adaptive_pool=False)
    rows = []
    for task in proc + dom.hand_authored_tasks():
        rows.append(R.evaluate_grid(dom, task, "GD_G0_FIRSTFIT", seed, alg, lib, first))
        rows.append(R.evaluate_grid(dom, task, "GD_G3_CVMETA", seed, alg, lib, meta))
    return strip(json.loads(json.dumps(rows))), sorted(lib.unary_macros) + sorted(lib.binary_macros)


def logic(seed):
    import random
    import run_rse3 as R
    dom = R.LOGIC_CIRC_DOMAIN
    prune = R.discover_bool_not_involution(dom)
    learn, proc = dom.generate_procedural(seed=seed, n_per_fam=2)
    cal = R.calibration_records(dom, learn, seed, op_budget=1500, pool_limit=R.POOL_LIMIT, prune_not_not=prune)
    rng = random.Random(seed + 777)
    rnd = [rng.uniform(-2.0, 2.0) for _ in cal["weights"]]
    specs = [("LC_G0_BASE", False, False, "first", None), ("LC_G1_CACHE", True, False, "first", None), ("LC_G2_INVERSE", True, True, "first", None),
             ("LC_G2_INVERSE_MDL", True, True, "mdl", None), ("LC_G2_INVERSE_CVMETA", True, True, "meta", cal["weights"]), ("LC_G2_INVERSE_RANDOM", True, True, "meta", rnd)]
    rows = [R.evaluate_logic(dom, R.logic_task(t), arm, seed, c, i, s, w, prune) for t in proc + dom.hand_authored_tasks() for arm, c, i, s, w in specs]
    return strip(json.loads(json.dumps(rows)))


def one(job):
    seed, mode = job
    return (seed, mode, logic(seed), []) if mode == "LOGIC" else (seed, mode, *grid(seed, mode))


def rates(rows):
    out = {}
    for r in rows:
        a = out.setdefault(r["arm"], dict(n=0, solved=0, wrong=0, ops=0))
        a["n"] += 1; a["solved"] += r["status"] == 1; a["wrong"] += r["status"] == -1; a["ops"] += r["ops"]
    return {k: dict(solve_rate=round(v["solved"] / v["n"], 4), wrong_rate=round(v["wrong"] / v["n"], 4), ops=v["ops"]) for k, v in sorted(out.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--seeds"); ap.add_argument("--logic", action="store_true")
    ap.add_argument("--rows", default=str(ROOT / "raw" / "rse3_rows.jsonl")); ap.add_argument("--json")
    a = ap.parse_args()
    published = [json.loads(x) for x in open(a.rows) if x.strip()]
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else sorted({r["seed"] for r in published})
    pub = lambda s, d: strip([r for r in published if r["seed"] == s and r["domain"] == d])
    jobs = [(s, m) for s in seeds for m in ("KEEP", "DROP") + (("LOGIC",) if a.logic else ())]
    with ProcessPoolExecutor(a.jobs) as ex:
        got = {(s, m): (rows, macros) for s, m, rows, macros in ex.map(one, jobs)}
    bad, report, keep, drop = 0, {}, [], []
    for s in seeds:
        want = pub(s, "Grid2DDSL"); keep += got[s, "KEEP"][0]; drop += got[s, "DROP"][0]
        d = {m: sum(x != y for x, y in zip(want, got[s, m][0])) + abs(len(want) - len(got[s, m][0])) for m in ("KEEP", "DROP")}
        hit = [m for m in d if d[m] == 0 and want]
        bad += not hit
        report[s] = dict(grid=hit or "NOT REPRODUCED", differing_rows=d, macros={m: got[s, m][1] for m in d})
        line = f"seed {s}  Grid2D {'REPRODUCED as ' + '/'.join(hit) if hit else 'NOT REPRODUCED'}  differing rows KEEP={d['KEEP']} DROP={d['DROP']} of {len(want)}"
        if a.logic:
            w = pub(s, "LogicCircDSL"); n = sum(x != y for x, y in zip(w, got[s, "LOGIC"][0])) + abs(len(w) - len(got[s, "LOGIC"][0]))
            bad += bool(n) or not w; report[s]["logic_differing_rows"] = n; line += f"  LogicCirc differing rows {n} of {len(w)}"
        print(line)
    out = dict(seeds=report, published=rates([r for r in published if r["domain"] == "Grid2DDSL" and r["seed"] in seeds]), all_keep=rates(keep), all_drop=rates(drop), reproduced=not bad)
    for k in ("published", "all_keep", "all_drop"):
        print(k, json.dumps(out[k]))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    print("REPLAY PASS" if not bad else f"REPLAY FAIL: {bad} mismatches")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
