#!/usr/bin/env python3
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

from domains import LOGIC_CIRC_DOMAIN


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl(name):
    return [json.loads(line) for line in (ROOT / "raw" / name).open() if line.strip()]


def parse_program(text):
    tokens = re.findall(r"\(|\)|[^\s()]+", text)
    position = 0

    def parse_expr():
        nonlocal position
        if position >= len(tokens):
            raise ValueError("unexpected end")
        if tokens[position] != "(":
            token = tokens[position]
            position += 1
            return token
        position += 1
        items = []
        while position < len(tokens) and tokens[position] != ")":
            items.append(parse_expr())
        if position >= len(tokens):
            raise ValueError("missing close paren")
        position += 1
        return tuple(items)

    result = parse_expr()
    if position != len(tokens):
        raise ValueError("trailing tokens")
    return result


def main():
    failures = []
    checks = []
    environment = json.loads((ROOT / "raw" / "rse3_environment.json").read_text())
    for name, digest in environment["sha256"].items():
        path = ROOT / name if name == "PREREGISTRATION.md" else ROOT / "engine" / name if name.endswith(".py") and name != "run_rse3.py" else ROOT / "experiments" / name
        actual = sha256_file(path)
        checks.append(("hash_" + name, actual == digest))
    rows = load_jsonl("rse3_rows.jsonl")
    summaries = load_jsonl("rse3_seed_summaries.jsonl")
    provenance = load_jsonl("rse3_provenance.jsonl")
    analysis = json.loads((ROOT / "raw" / "rse3_analysis.json").read_text())
    probe_rows = load_jsonl("rse3_candidate_probe.jsonl")
    probe_summary = json.loads((ROOT / "raw" / "rse3_candidate_probe_summary.json").read_text())
    checks.append(("rows_3520", len(rows) == 3520))
    checks.append(("summaries_80", len(summaries) == 80))
    checks.append(("provenance_10", len(provenance) == 10))
    checks.append(("probe_rows_1320", len(probe_rows) == 1320))
    checks.append(("seeds_151_160", sorted({row["seed"] for row in rows}) == list(range(151, 161))))
    checks.append(("logic_arms_6", len({row["arm"] for row in rows if row["domain"] == "LogicCircDSL"}) == 6))
    checks.append(("grid_arms_2", len({row["arm"] for row in rows if row["domain"] == "Grid2DDSL"}) == 2))

    tasks = {}
    for seed in range(151, 161):
        _, test_proc = LOGIC_CIRC_DOMAIN.generate_procedural(seed=seed, n_per_fam=2)
        for task in test_proc + LOGIC_CIRC_DOMAIN.hand_authored_tasks():
            tasks[(seed, task.task_id)] = task

    recomputed_logic = 0
    mismatches = 0
    parse_failures = 0
    for row in rows:
        if row["domain"] != "LogicCircDSL":
            continue
        task = tasks.get((row["seed"], row["task_id"]))
        if task is None:
            mismatches += 1
            continue
        recomputed_logic += 1
        if row["program"] is None:
            train_ok = False
            hidden_ok = False
        else:
            try:
                node = parse_program(row["program"])
                train_envs = [env for env, _ in task.train]
                train_ys = tuple(y for _, y in task.train)
                hidden_envs = [env for env, _ in task.hidden]
                hidden_ys = tuple(y for _, y in task.hidden)
                train_pred, _ = LOGIC_CIRC_DOMAIN.eval_batch(node, train_envs, None)
                hidden_pred, _ = LOGIC_CIRC_DOMAIN.eval_batch(node, hidden_envs, None)
                train_ok = train_pred == train_ys
                hidden_ok = hidden_pred == hidden_ys
            except Exception:
                parse_failures += 1
                continue
        status = 1 if train_ok and hidden_ok else (-1 if train_ok else 0)
        if not (row["train_ok"] == train_ok and row["hidden_ok"] == hidden_ok and row["status"] == status):
            mismatches += 1
    checks.append(("logic_rows_recomputed", recomputed_logic == 2640))
    checks.append(("program_status_match", mismatches == 0))
    checks.append(("program_parse_failures", parse_failures == 0))

    totals = defaultdict(lambda: defaultdict(int))
    for row in rows:
        totals[row["arm"]]["n"] += 1
        totals[row["arm"]]["solved"] += 1 if row["status"] == 1 else 0
        totals[row["arm"]]["wrong"] += 1 if row["status"] == -1 else 0
    stats_match = True
    for arm, values in totals.items():
        recorded = analysis["arms"][arm]
        if abs(recorded["solve_rate"] - values["solved"] / values["n"]) > 1e-9:
            stats_match = False
        if abs(recorded["wrong_rate"] - values["wrong"] / values["n"]) > 1e-9:
            stats_match = False
    checks.append(("analysis_arm_rates_match", stats_match))
    checks.append(("no_inheritance_verdict", analysis["hypotheses"]["H6_inheritance"]["verdict"] == "NO_INHERITANCE"))

    probe_recomputed = defaultdict(lambda: defaultdict(float))
    for row in probe_rows:
        item = probe_recomputed[row["arm"]]
        item["n"] += 1
        item["hidden_correct"] += row["hidden_correct"]
        item["any_hidden_correct"] += 1 if row["hidden_correct"] else 0
    probe_match = True
    for arm, values in probe_summary.items():
        if values["tasks_with_hidden_correct_candidate"] != int(probe_recomputed[arm]["any_hidden_correct"]):
            probe_match = False
        if abs(values["mean_hidden_correct_candidates"] - probe_recomputed[arm]["hidden_correct"] / probe_recomputed[arm]["n"]) > 1e-9:
            probe_match = False
    checks.append(("candidate_probe_match", probe_match))

    for name, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'} {name}")
    passed = sum(1 for _, value in checks if value)
    print(f"VERIFIER {passed}/{len(checks)}")
    if passed != len(checks):
        failures = [name for name, value in checks if not value]
        print("FAILURES", json.dumps(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
