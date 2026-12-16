#!/usr/bin/env python3
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

from domains import GRID_2D_DOMAIN, LOGIC_CIRC_DOMAIN, Task
from rse3_engine import (
    BoolTask,
    calibration_records,
    candidate_hidden_ok,
    candidate_train_ok,
    discover_bool_not_involution,
    extract_bool_features_from_nodes,
    fit_weights,
    select_candidate,
    synthesize_bool,
)
from target_engine import (
    MetaEvaluator,
    _synthesize_core,
    discover_algebraic_laws as grid_discover_algebraic_laws,
    expand_macros,
    extract_candidate_features,
    mine_improved_library,
    synthesize_task,
)

SEEDS = list(range(151, 161))
OP_BUDGET = 3000
POOL_LIMIT = 8


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def logic_task(task):
    return BoolTask(task.task_id, task.family, task.train, task.hidden, task.source)


def evaluate_logic(dom, task, arm, seed, use_cache, use_inverse, selector, weights, prune_not_not):
    result = synthesize_bool(
        dom,
        task,
        OP_BUDGET,
        use_cache,
        use_inverse,
        pool_limit=POOL_LIMIT,
        max_cost=5,
        prune_not_not=prune_not_not,
    )
    chosen = select_candidate(result.pool, selector, weights, seed)
    train_ok = False
    hidden_ok = False
    if chosen is not None:
        train_ok = candidate_train_ok(dom, chosen, task)
        hidden_ok = candidate_hidden_ok(dom, chosen, task)
    status = 1 if train_ok and hidden_ok else (-1 if train_ok else 0)
    return {
        "seed": seed,
        "domain": "LogicCircDSL",
        "arm": arm,
        "task_id": task.task_id,
        "family": task.family,
        "source": task.source,
        "status": status,
        "train_ok": train_ok,
        "hidden_ok": hidden_ok,
        "program": program_string(chosen),
        "pool_size": len(result.pool),
        "ops": result.ops,
        "cpu_s": result.cpu_s,
        "nodes": result.nodes,
        "search_depth": result.max_depth,
        "cache_hits": result.cache_hits,
    }


def program_string(node):
    if node is None:
        return None
    if isinstance(node, str):
        return node
    return "(" + " ".join(program_string(child) for child in node) + ")"


def summarize(rows):
    n = len(rows)
    solved = sum(1 for row in rows if row["status"] == 1)
    wrong = sum(1 for row in rows if row["status"] == -1)
    return {
        "seed": rows[0]["seed"],
        "domain": rows[0]["domain"],
        "arm": rows[0]["arm"],
        "n": n,
        "solved": solved,
        "wrong": wrong,
        "solve_rate": solved / n,
        "wrong_rate": wrong / n,
        "mean_pool": sum(row["pool_size"] for row in rows) / n,
        "ops": sum(row["ops"] for row in rows),
        "cpu_s": sum(row["cpu_s"] for row in rows),
        "nodes": sum(row["nodes"] for row in rows),
        "mean_search_depth": sum(row.get("search_depth", 0) for row in rows) / n,
        "cache_hits": sum(row.get("cache_hits", 0) for row in rows),
    }


def grid_calibration(dom, learn_tasks, alg, lib, seed, op_budget=1500, pool_limit=POOL_LIMIT):
    records = []
    informative = 0
    multi = 0
    any_correct = 0
    calibration_ops = 0
    macro_defs = lib.all_defs()
    for task in learn_tasks:
        rows = task.train
        if len(rows) < 4:
            continue
        split = max(2, len(rows) // 4)
        cv_task = Task(
            task_id=task.task_id + "_cv",
            domain=task.domain,
            family=task.family,
            train=rows[:-split],
            hidden=rows[-split:],
            source="visible_cv",
        )
        candidates, search_ops, _, _ = _synthesize_core(
            dom,
            cv_task,
            op_budget=op_budget,
            alg=alg,
            lib=lib,
            pool_limit=pool_limit,
            adaptive_pool=False,
            use_oe=True,
            use_inverses=True,
        )
        calibration_ops += search_ops
        if len(candidates) < 2:
            continue
        multi += 1
        features, feature_ops = extract_candidate_features(dom, candidates, macro_defs)
        calibration_ops += feature_ops
        valid_envs = [env for env, _ in cv_task.hidden]
        valid_ys = tuple(y for _, y in cv_task.hidden)
        outcomes = []
        for candidate in candidates:
            expanded = expand_macros(candidate, macro_defs) if macro_defs else candidate
            predicted, _ = dom.eval_batch(expanded, valid_envs, None)
            outcomes.append(predicted == valid_ys)
        if any(outcomes):
            any_correct += 1
        if any(outcomes) and not all(outcomes):
            informative += 1
            records.append((features, outcomes))
    weights, objective = fit_weights(records, seed)
    return {
        "informative": informative,
        "multi": multi,
        "any_correct": any_correct,
        "records": len(records),
        "ops": calibration_ops,
        "weights": weights,
        "objective": objective,
    }


def evaluate_grid(dom, task, arm, seed, alg, lib, evaluator):
    result = synthesize_task(
        dom,
        task,
        OP_BUDGET,
        alg,
        lib,
        evaluator,
        use_oe=True,
        use_inverses=True,
    )
    return {
        "seed": seed,
        "domain": "Grid2DDSL",
        "arm": arm,
        "task_id": task.task_id,
        "family": task.family,
        "source": task.source,
        "status": result.status,
        "train_ok": result.train_ok,
        "hidden_ok": result.hidden_ok,
        "program": result.program_str,
        "pool_size": result.pool_size,
        "ops": result.search_ops,
        "cpu_s": result.search_cpu_s,
        "nodes": 0,
        "search_depth": 0,
        "cache_hits": 0,
    }


def main():
    raw = ROOT / "raw"
    raw.mkdir(exist_ok=True)
    row_file = (raw / "rse3_rows.jsonl").open("w")
    summary_file = (raw / "rse3_seed_summaries.jsonl").open("w")
    provenance_file = (raw / "rse3_provenance.jsonl").open("w")
    wall_start = time.monotonic()
    for seed in SEEDS:
        seed_start = time.process_time()
        logic_dom = LOGIC_CIRC_DOMAIN
        prune_not_not = discover_bool_not_involution(logic_dom)
        learn, test_proc = logic_dom.generate_procedural(seed=seed, n_per_fam=2)
        test = test_proc + logic_dom.hand_authored_tasks()
        logic_tasks = [logic_task(task) for task in test]
        cal = calibration_records(
            logic_dom,
            learn,
            seed,
            op_budget=1500,
            pool_limit=POOL_LIMIT,
            prune_not_not=prune_not_not,
        )
        weights = cal["weights"]
        rng = __import__("random").Random(seed + 777)
        random_weights = [rng.uniform(-2.0, 2.0) for _ in weights]
        logic_rows = []
        logic_specs = [
            ("LC_G0_BASE", False, False, "first", None),
            ("LC_G1_CACHE", True, False, "first", None),
            ("LC_G2_INVERSE", True, True, "first", None),
            ("LC_G2_INVERSE_MDL", True, True, "mdl", None),
            ("LC_G2_INVERSE_CVMETA", True, True, "meta", weights),
            ("LC_G2_INVERSE_RANDOM", True, True, "meta", random_weights),
        ]
        for task in logic_tasks:
            for arm, use_cache, use_inverse, selector, selected_weights in logic_specs:
                logic_rows.append(
                    evaluate_logic(
                        logic_dom,
                        task,
                        arm,
                        seed,
                        use_cache,
                        use_inverse,
                        selector,
                        selected_weights,
                        prune_not_not,
                    )
                )
        for row in logic_rows:
            row_file.write(json.dumps(row, sort_keys=True) + "\n")
        for arm in [item[0] for item in logic_specs]:
            summary_file.write(
                json.dumps(
                    summarize([row for row in logic_rows if row["arm"] == arm]),
                    sort_keys=True,
                )
                + "\n"
            )

        grid_dom = GRID_2D_DOMAIN
        grid_learn, grid_test_proc = grid_dom.generate_procedural(seed=seed, n_per_fam=2)
        grid_test = grid_test_proc + grid_dom.hand_authored_tasks()
        grid_alg = grid_discover_algebraic_laws(grid_dom)
        grid_lib, _ = mine_improved_library(
            grid_dom,
            grid_learn,
            OP_BUDGET,
            grid_alg,
            evaluator=None,
            prefix="m_r3",
            max_unary=3,
            max_binary=2,
            use_inverses=True,
        )
        grid_cal = grid_calibration(grid_dom, grid_learn, grid_alg, grid_lib, seed)
        grid_evaluator = MetaEvaluator(
            mode="evolved",
            weights=list(grid_cal["weights"]),
            pool_limit=POOL_LIMIT,
            adaptive_pool=False,
            provenance={"source": "visible_cv", "seed": seed},
        )
        grid_first = MetaEvaluator(mode="first_fit", pool_limit=1, adaptive_pool=False)
        grid_rows = []
        for task in grid_test:
            grid_rows.append(evaluate_grid(grid_dom, task, "GD_G0_FIRSTFIT", seed, grid_alg, grid_lib, grid_first))
            grid_rows.append(evaluate_grid(grid_dom, task, "GD_G3_CVMETA", seed, grid_alg, grid_lib, grid_evaluator))
        for row in grid_rows:
            row_file.write(json.dumps(row, sort_keys=True) + "\n")
        for arm in ["GD_G0_FIRSTFIT", "GD_G3_CVMETA"]:
            summary_file.write(
                json.dumps(summarize([row for row in grid_rows if row["arm"] == arm]), sort_keys=True)
                + "\n"
            )

        provenance_file.write(
            json.dumps(
                {
                    "seed": seed,
                    "prune_not_not": prune_not_not,
                    "logic_cal_informative": cal["informative"],
                    "logic_cal_multi": cal["multi"],
                    "logic_cal_any_correct": cal["any_correct"],
                    "logic_cal_records": len(cal["records"]),
                    "logic_cal_ops": cal["ops"],
                    "logic_cv_first_accuracy": (
                        cal["cv_first_correct"] / cal["cv_total"] if cal["cv_total"] else 0.0
                    ),
                    "logic_weights": weights,
                    "logic_objective": cal["objective"],
                    "grid_cal_informative": grid_cal["informative"],
                    "grid_cal_multi": grid_cal["multi"],
                    "grid_cal_any_correct": grid_cal["any_correct"],
                    "grid_cal_records": grid_cal["records"],
                    "grid_cal_ops": grid_cal["ops"],
                    "grid_weights": grid_cal["weights"],
                    "grid_objective": grid_cal["objective"],
                    "cpu_s": time.process_time() - seed_start,
                },
                sort_keys=True,
            )
            + "\n"
        )
        summary = [row for row in logic_rows if row["arm"] == "LC_G2_INVERSE"]
        inverse_solved = sum(1 for row in summary if row["status"] == 1)
        print(
            f"seed {seed}: logic cal {cal['informative']}/{cal['multi']} inv_solved {inverse_solved}/{len(summary)} grid cal {grid_cal['informative']}/{grid_cal['multi']}",
            flush=True,
        )
    row_file.close()
    summary_file.close()
    provenance_file.close()
    source_paths = [
        ROOT / "engine" / "domains.py",
        ROOT / "engine" / "target_engine.py",
        ROOT / "engine" / "rse3_engine.py",
        Path(__file__),
        ROOT / "PREREGISTRATION.md",
    ]
    environment = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "platform": platform.platform(),
        "seeds": SEEDS,
        "op_budget": OP_BUDGET,
        "pool_limit": POOL_LIMIT,
        "wall_s": time.monotonic() - wall_start,
        "sha256": {path.name: sha256_file(path) for path in source_paths},
    }
    (raw / "rse3_environment.json").write_text(json.dumps(environment, indent=2, sort_keys=True))
    print("DONE", json.dumps(environment["sha256"], sort_keys=True))


if __name__ == "__main__":
    main()
