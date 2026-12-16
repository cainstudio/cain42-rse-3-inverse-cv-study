#!/usr/bin/env python3
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

from domains import LOGIC_CIRC_DOMAIN
from rse3_engine import (
    BoolTask,
    candidate_hidden_ok,
    candidate_train_ok,
    discover_bool_not_involution,
    synthesize_bool,
)


def program_string(node):
    if node is None:
        return None
    if isinstance(node, str):
        return node
    return "(" + " ".join(program_string(child) for child in node) + ")"


SEEDS = range(151, 161)
ARMS = {
    "LC_G0_BASE": (False, False),
    "LC_G1_CACHE": (True, False),
    "LC_G2_INVERSE": (True, True),
}


def main():
    raw = ROOT / "raw"
    rows = []
    for seed in SEEDS:
        _, test_proc = LOGIC_CIRC_DOMAIN.generate_procedural(seed=seed, n_per_fam=2)
        tasks = test_proc + LOGIC_CIRC_DOMAIN.hand_authored_tasks()
        prune = discover_bool_not_involution(LOGIC_CIRC_DOMAIN)
        for task in tasks:
            bool_task = BoolTask(task.task_id, task.family, task.train, task.hidden, task.source)
            for arm, (use_cache, use_inverse) in ARMS.items():
                result = synthesize_bool(
                    LOGIC_CIRC_DOMAIN,
                    bool_task,
                    3000,
                    use_cache,
                    use_inverse,
                    pool_limit=8,
                    max_cost=5,
                    prune_not_not=prune,
                )
                train_ok = [candidate_train_ok(LOGIC_CIRC_DOMAIN, item, bool_task) for item in result.pool]
                hidden_ok = [candidate_hidden_ok(LOGIC_CIRC_DOMAIN, item, bool_task) for item in result.pool]
                programs = [program_string(item) for item in result.pool]
                rows.append({
                    "seed": seed,
                    "arm": arm,
                    "task_id": task.task_id,
                    "family": task.family,
                    "pool_size": len(result.pool),
                    "unique_programs": len(set(programs)),
                    "train_correct": sum(train_ok),
                    "hidden_correct": sum(hidden_ok),
                    "first_train_correct": train_ok[0] if train_ok else False,
                    "first_hidden_correct": hidden_ok[0] if hidden_ok else False,
                    "ops": result.ops,
                    "max_depth": result.max_depth,
                })
    with (raw / "rse3_candidate_probe.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = defaultdict(lambda: defaultdict(float))
    for row in rows:
        item = summary[row["arm"]]
        item["n"] += 1
        item["pool_size"] += row["pool_size"]
        item["unique_programs"] += row["unique_programs"]
        item["train_correct"] += row["train_correct"]
        item["hidden_correct"] += row["hidden_correct"]
        item["any_hidden_correct"] += 1 if row["hidden_correct"] else 0
        item["first_hidden_correct"] += 1 if row["first_hidden_correct"] else 0
        item["ops"] += row["ops"]
    out = {
        arm: {
            "tasks": int(values["n"]),
            "mean_pool": values["pool_size"] / values["n"],
            "mean_unique_programs": values["unique_programs"] / values["n"],
            "mean_train_correct_candidates": values["train_correct"] / values["n"],
            "mean_hidden_correct_candidates": values["hidden_correct"] / values["n"],
            "tasks_with_hidden_correct_candidate": int(values["any_hidden_correct"]),
            "first_candidate_hidden_correct": int(values["first_hidden_correct"]),
            "ops": int(values["ops"]),
        }
        for arm, values in summary.items()
    }
    (raw / "rse3_candidate_probe_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
