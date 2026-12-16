from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable


BOOL_UNARY = {
    "NOT": lambda a, nmask: (~a) & nmask,
}

BOOL_BINARY = {
    "AND": lambda a, b, nmask: a & b,
    "OR": lambda a, b, nmask: a | b,
    "XOR": lambda a, b, nmask: a ^ b,
    "NAND": lambda a, b, nmask: (~(a & b)) & nmask,
    "NOR": lambda a, b, nmask: (~(a | b)) & nmask,
    "IMP": lambda a, b, nmask: ((~a) & nmask) | b,
}

COMMUTATIVE = {"AND", "OR", "XOR", "NAND", "NOR"}


@dataclass
class BoolTask:
    task_id: str
    family: str
    train: list
    hidden: list
    source: str = "proc"


@dataclass
class SynthResult:
    pool: list
    ops: int
    cpu_s: float
    nodes: int
    max_depth: int
    cache_hits: int


@lru_cache(maxsize=None)
def ast_to_str(node: Any) -> str:
    if isinstance(node, str):
        return node
    return "(" + " ".join(ast_to_str(c) for c in node) + ")"


@lru_cache(maxsize=None)
def ast_size(node: Any) -> int:
    if isinstance(node, str):
        return 1
    if node[0] == "if":
        return 2 + ast_size(node[2]) + ast_size(node[3])
    return 1 + sum(ast_size(c) for c in node[1:])


@lru_cache(maxsize=None)
def ast_depth(node: Any) -> int:
    if isinstance(node, str):
        return 0
    if node[0] == "if":
        return 1 + max(ast_depth(node[2]), ast_depth(node[3]))
    return 1 + max((ast_depth(c) for c in node[1:]), default=0)


@lru_cache(maxsize=None)
def ast_branch_count(node: Any) -> int:
    if isinstance(node, str):
        return 0
    if node[0] == "if":
        return 1 + ast_branch_count(node[2]) + ast_branch_count(node[3])
    return sum(ast_branch_count(c) for c in node[1:])


def ast_ops(node: Any) -> list:
    if isinstance(node, str):
        return []
    if node[0] == "if":
        return ["if", node[1]] + ast_ops(node[2]) + ast_ops(node[3])
    out = [node[0]]
    for child in node[1:]:
        out.extend(ast_ops(child))
    return out


def ast_terminals(node: Any) -> list:
    if isinstance(node, str):
        return [node]
    if node[0] == "if":
        return ast_terminals(node[2]) + ast_terminals(node[3])
    out = []
    for child in node[1:]:
        out.extend(ast_terminals(child))
    return out


def pack_bool_vec(values: list) -> int:
    out = 0
    for i, value in enumerate(values):
        out |= (1 if value else 0) << i
    return out


def make_masks(envs: list, terminals: tuple) -> dict:
    return {terminal: pack_bool_vec([1 if env[terminal] else 0 for env in envs]) for terminal in terminals}


@lru_cache(maxsize=None)
def expr_cost(node: Any) -> int:
    if isinstance(node, str):
        return 0
    if node[0] == "NOT":
        return 1 + expr_cost(node[1])
    return 1 + expr_cost(node[1]) + expr_cost(node[2])


def inverse_candidates(op_name: str, x_mask: int, target: int, nmask: int, reachable: list) -> list:
    out = []
    for y in reachable:
        if op_name == "AND":
            ok = (x_mask & y) == target
        elif op_name == "OR":
            ok = (x_mask | y) == target
        elif op_name == "XOR":
            ok = (x_mask ^ y) == target
        elif op_name == "NAND":
            ok = (~(x_mask & y) & nmask) == target
        elif op_name == "NOR":
            ok = (~(x_mask | y) & nmask) == target
        elif op_name == "IMP":
            ok = (((~x_mask) & nmask) | y) == target
        else:
            ok = False
        if ok:
            out.append(y)
    return out


def discover_bool_not_involution(dom: Any) -> bool:
    probes = dom.probe_inputs[:8]
    values = [env["a"] for env in probes]
    return all(dom.unary_ops["NOT"](dom.unary_ops["NOT"](value)) == value for value in values)


def synthesize_bool(
    dom: Any,
    task: BoolTask,
    op_budget: int,
    use_cache: bool,
    use_inverse: bool,
    pool_limit: int = 8,
    max_cost: int = 5,
    prune_not_not: bool = False,
) -> SynthResult:
    t0 = time.process_time()
    envs = [env for env, _ in task.train]
    ys = [y for _, y in task.train]
    n_rows = len(envs)
    nmask = (1 << n_rows) - 1
    target = pack_bool_vec(ys)
    masks = make_masks(envs, dom.terminals)
    ops = 0
    nodes = 0
    cache_hits = 0
    cache = {}
    sig_exprs = {}
    sig_order = []
    levels = []
    pool = []
    pool_strings = set()
    max_depth = 0

    def add_expr(mask: int, node: Any, level_index: int) -> None:
        nonlocal nodes
        if expr_cost(node) > max_cost:
            return
        nodes += 1
        key = ast_to_str(node)
        if mask not in sig_exprs:
            sig_exprs[mask] = []
            sig_order.append(mask)
        current = sig_exprs[mask]
        if key not in {ast_to_str(item) for item in current}:
            current.append(node)
            if len(current) > 4:
                current.pop(0)
        if level_index == len(levels):
            levels.append([])
        level_set = levels[level_index]
        if mask not in level_set:
            level_set.append(mask)

    def collect(node: Any) -> bool:
        nonlocal max_depth
        key = ast_to_str(node)
        if key in pool_strings:
            return len(pool) >= pool_limit
        pool_strings.add(key)
        pool.append(node)
        max_depth = max(max_depth, expr_cost(node))
        return len(pool) >= pool_limit

    def apply_unary(op_name: str, mask: int) -> int:
        nonlocal ops, cache_hits
        key = (op_name, mask)
        if use_cache and key in cache:
            cache_hits += 1
            return cache[key]
        ops += n_rows
        value = BOOL_UNARY[op_name](mask, nmask)
        cache[key] = value
        return value

    def apply_binary(op_name: str, left: int, right: int) -> int:
        nonlocal ops, cache_hits
        key = (op_name, left, right)
        if use_cache and key in cache:
            cache_hits += 1
            return cache[key]
        ops += n_rows
        value = BOOL_BINARY[op_name](left, right, nmask)
        cache[key] = value
        return value

    level0 = []
    for terminal in dom.terminals:
        mask = masks[terminal]
        add_expr(mask, terminal, 0)
        if mask not in level0:
            level0.append(mask)
        if mask == target:
            if collect(terminal):
                return SynthResult(pool, ops, time.process_time() - t0, nodes, max_depth, cache_hits)
    levels = [level0]

    for cost in range(1, max_cost + 1):
        if len(pool) >= pool_limit or ops >= op_budget:
            break
        while len(levels) <= cost:
            levels.append([])
        for mask in list(levels[cost - 1]):
            if ops >= op_budget or len(pool) >= pool_limit:
                break
            result = apply_unary("NOT", mask)
            for node in list(sig_exprs.get(mask, [])):
                if prune_not_not and not isinstance(node, str) and node[0] == "NOT":
                    continue
                child = ("NOT", node)
                if result == target:
                    if collect(child):
                        break
                add_expr(result, child, cost)
        for left_cost in range(0, cost):
            right_cost = cost - 1 - left_cost
            if right_cost < 0 or left_cost >= len(levels) or right_cost >= len(levels):
                continue
            left_masks = list(levels[left_cost])
            right_masks = list(levels[right_cost])
            for op_name in BOOL_BINARY:
                if ops >= op_budget or len(pool) >= pool_limit:
                    break
                for left_mask in left_masks:
                    if ops >= op_budget or len(pool) >= pool_limit:
                        break
                    for right_mask in right_masks:
                        if ops >= op_budget or len(pool) >= pool_limit:
                            break
                        result = apply_binary(op_name, left_mask, right_mask)
                        for left_node in list(sig_exprs.get(left_mask, [])):
                            for right_node in list(sig_exprs.get(right_mask, [])):
                                child = (op_name, left_node, right_node)
                                if result == target:
                                    if collect(child):
                                        break
                                add_expr(result, child, cost)
                            if len(pool) >= pool_limit:
                                break

    if use_inverse and len(pool) < pool_limit:
        reachable = sorted(set(sig_order), key=lambda m: (m.bit_count(), m))
        inverse_ops = 0
        for mask in reachable:
            if ops >= op_budget or len(pool) >= pool_limit:
                break
            if (~mask) & nmask == target:
                for node in list(sig_exprs.get(mask, [])):
                    if prune_not_not and not isinstance(node, str) and node[0] == "NOT":
                        continue
                    if collect(("NOT", node)):
                        break
            for op_name in BOOL_BINARY:
                if ops >= op_budget or len(pool) >= pool_limit:
                    break
                candidates = inverse_candidates(op_name, mask, target, nmask, reachable)
                for other_mask in candidates:
                    if ops >= op_budget or len(pool) >= pool_limit:
                        break
                    ops += n_rows
                    inverse_ops += 1
                    for node in list(sig_exprs.get(mask, [])):
                        for other_node in list(sig_exprs.get(other_mask, [])):
                            if BOOL_BINARY[op_name](mask, other_mask, nmask) != target:
                                continue
                            child = (op_name, node, other_node)
                            if collect(child):
                                break
                        if len(pool) >= pool_limit:
                            break
                    if op_name not in COMMUTATIVE:
                        for node in list(sig_exprs.get(mask, [])):
                            for other_node in list(sig_exprs.get(other_mask, [])):
                                if BOOL_BINARY[op_name](other_mask, mask, nmask) != target:
                                    continue
                                child = (op_name, other_node, node)
                                if collect(child):
                                    break
                            if len(pool) >= pool_limit:
                                break
    return SynthResult(pool, ops, time.process_time() - t0, nodes, max_depth, cache_hits)


FEATURE_NAMES = (
    "neg_size",
    "neg_depth",
    "neg_branches",
    "neg_const_ratio",
    "op_diversity",
    "input_sensitivity",
    "probe_consensus",
    "uses_not",
)

PRIOR_WEIGHTS = [1.0, 0.5, 1.0, 0.5, 0.25, 0.5, 1.0, 0.0]


def extract_bool_features(dom: Any, pool: list) -> list:
    probes = dom.probe_inputs[:12]
    vectors = []
    for candidate in pool:
        values, _ = dom.eval_batch(candidate, probes, None)
        vectors.append(tuple(values))
    features = []
    const_set = {"0", "1"}
    for index, candidate in enumerate(pool):
        size = ast_size(candidate)
        depth = ast_depth(candidate)
        branches = ast_branch_count(candidate)
        terminals = ast_terminals(candidate)
        const_ratio = sum(1 for term in terminals if term in const_set) / max(1, len(terminals))
        candidate_ops = ast_ops(candidate)
        op_div = len(set(candidate_ops)) / len(candidate_ops) if candidate_ops else 1.0
        outputs = set(vectors[index])
        sensitivity = min(1.0, max(0, len(outputs) - 1) / max(1, min(len(probes), 6) - 1))
        consensus = 0.5
        if len(pool) > 1:
            agreement = 0.0
            for other in range(len(pool)):
                if other == index:
                    continue
                agreement += sum(1 for a, b in zip(vectors[index], vectors[other]) if a == b) / len(probes)
            consensus = agreement / (len(pool) - 1)
        uses_not = 1.0 if "NOT" in candidate_ops else 0.0
        features.append([
            -size / 10.0,
            -depth / 5.0,
            -float(branches),
            -const_ratio,
            op_div,
            sensitivity,
            consensus,
            -uses_not * 0.1,
        ])
    return features


def fit_weights(records: list, seed: int) -> tuple:
    rng = random.Random(seed + 4242)
    dimensions = len(FEATURE_NAMES)

    def objective(weights):
        if not records:
            return 0.0
        hits = 0.0
        margin = 0.0
        for features, outcomes in records:
            scores = [sum(w * f for w, f in zip(weights, row)) for row in features]
            best = max(range(len(scores)), key=lambda i: scores[i])
            if outcomes[best]:
                hits += 1.0
            good = max(s for s, ok in zip(scores, outcomes) if ok)
            bad = max(s for s, ok in zip(scores, outcomes) if not ok)
            margin += max(-1.0, min(1.0, good - bad))
        return hits / len(records) + 0.20 * margin / len(records) - 0.01 * sum(w * w for w in weights)

    best = list(PRIOR_WEIGHTS)
    best_score = objective(best)
    starts = [
        list(PRIOR_WEIGHTS),
        [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.5, 0.0],
        [2.0, 1.0, 1.0, 0.5, 0.0, 0.0, 1.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    for _ in range(8):
        starts.append([rng.choice([0.0, 0.25, 0.5, 1.0, 1.5]) for _ in range(dimensions)])
    grid = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    for start in starts:
        current = list(start)
        current_score = objective(current)
        for _ in range(3):
            improved = False
            for dimension in range(dimensions):
                original = current[dimension]
                best_value = original
                best_dimension_score = current_score
                for value in grid:
                    current[dimension] = value
                    score = objective(current)
                    if score > best_dimension_score + 1e-9:
                        best_dimension_score = score
                        best_value = value
                        improved = True
                current[dimension] = best_value
                current_score = best_dimension_score
            if not improved:
                break
        if current_score > best_score + 1e-9:
            best_score = current_score
            best = list(current)
    return best, best_score


def select_candidate(pool: list, mode: str, weights: list | None = None, seed: int = 0):
    if not pool:
        return None
    if mode == "first":
        return pool[0]
    if mode == "mdl":
        return min(pool, key=lambda node: (ast_size(node), ast_depth(node), ast_to_str(node)))
    if mode == "random":
        return random.Random(seed + 777).choice(pool)
    if mode == "meta" and weights is not None and len(pool) > 1:
        features = extract_bool_features_from_nodes(pool)
        scored = []
        for index, node in enumerate(pool):
            score = sum(w * f for w, f in zip(weights, features[index]))
            scored.append((score, ast_size(node), ast_depth(node), ast_to_str(node), node))
        scored.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
        return scored[0][4]
    if mode == "meta" and weights is not None:
        return pool[0]
    return pool[0]


def extract_bool_features_from_nodes(pool: list) -> list:
    features = []
    for node in pool:
        size = ast_size(node)
        depth = ast_depth(node)
        branches = ast_branch_count(node)
        terminals = ast_terminals(node)
        const_ratio = sum(1 for term in terminals if term in {"0", "1"}) / max(1, len(terminals))
        candidate_ops = ast_ops(node)
        op_div = len(set(candidate_ops)) / len(candidate_ops) if candidate_ops else 1.0
        uses_not = 1.0 if "NOT" in candidate_ops else 0.0
        features.append([-size / 10.0, -depth / 5.0, -float(branches), -const_ratio, op_div, 0.5, 0.5, -uses_not * 0.1])
    return features


def candidate_hidden_ok(dom: Any, node: Any, task: BoolTask) -> bool:
    envs = [env for env, _ in task.hidden]
    ys = tuple(y for _, y in task.hidden)
    predicted, _ = dom.eval_batch(node, envs, None)
    return predicted == ys


def candidate_train_ok(dom: Any, node: Any, task: BoolTask) -> bool:
    envs = [env for env, _ in task.train]
    ys = tuple(y for _, y in task.train)
    predicted, _ = dom.eval_batch(node, envs, None)
    return predicted == ys


def calibration_records(dom: Any, learn_tasks: list, seed: int, op_budget: int = 1500, pool_limit: int = 8, prune_not_not: bool = False) -> dict:
    records = []
    informative = 0
    multi = 0
    any_correct = 0
    cv_total = 0
    cv_first_correct = 0
    calibration_ops = 0
    for task_index, task in enumerate(learn_tasks):
        rows = task.train
        if len(rows) < 4:
            continue
        split = max(2, len(rows) // 4)
        cv_train = rows[:-split]
        cv_valid = rows[-split:]
        cv_task = BoolTask(
            task_id=task.task_id + "_cv",
            family=task.family,
            train=cv_train,
            hidden=cv_valid,
            source="visible_cv",
        )
        result = synthesize_bool(dom, cv_task, op_budget, True, True, pool_limit=pool_limit, max_cost=5, prune_not_not=prune_not_not)
        calibration_ops += result.ops
        if len(result.pool) < 2:
            continue
        multi += 1
        features = extract_bool_features(dom, result.pool)
        outcomes = []
        valid_envs = [env for env, _ in cv_valid]
        valid_ys = tuple(y for _, y in cv_valid)
        for candidate in result.pool:
            predicted, _ = dom.eval_batch(candidate, valid_envs, None)
            outcomes.append(predicted == valid_ys)
        if any(outcomes):
            any_correct += 1
            first = select_candidate(result.pool, "first")
            first_index = result.pool.index(first)
            cv_total += 1
            cv_first_correct += 1 if outcomes[first_index] else 0
        if any(outcomes) and not all(outcomes):
            informative += 1
            records.append((features, outcomes))
    weights, objective = fit_weights(records, seed)
    return {
        "records": records,
        "informative": informative,
        "multi": multi,
        "any_correct": any_correct,
        "cv_total": cv_total,
        "cv_first_correct": cv_first_correct,
        "ops": calibration_ops,
        "weights": weights,
        "objective": objective,
    }
