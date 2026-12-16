#!/usr/bin/env python3
"""CAIN-42 Superorganism V13 — Domain-Agnostic G0->G6 RSI Engine (v13.2 — Frozen-Candidate).

Domain-agnostic recursive self-improvement architecture:
- G0_PLAIN: Frozen cost-ordered bottom-up synthesizer, no OE, no algebraic rules,
  no inverses, no macros, naive first-fit evaluator.
- G0_OE_ONLY: G0 + observational equivalence deduplication.
- G1_ALG_PRUNE: Autonomous Algebraic Identity & Exact-Inverse Discoverer
  (probing 8 unlabeled inputs -> O(1) unary pair pruning + binary commutativity/
  idempotence/annihilation pruning + certified exact inverses).
- G2_FLAT_LIB: G1 + naive frequency-only flat library (unpruned top-k, no learned
  operator priority, no Pareto gate — tests branching-bloat hypothesis).
- G3_IMPROVED_DISC: G1 + self-improved discovery machinery:
  * Exact bidirectional meet-in-the-middle inverse search
  * Zero-overhead learned operator priority ordering
  * Anti-unification (unary chains + binary/self-pattern templates)
  * MDL compression ranking + lean 4-task Pareto micro-gate
- G4_META_EVAL: G3 + self-improving evaluation machinery:
  * Adaptive suspicion-triggered candidate pooling (100% domain-agnostic trigger:
    conditional branch OR small output cardinality <= 2 OR complex AST size >= 5)
  * Autonomously evolved 8-feature Meta-Evaluator w* trained strictly on internal
    `learn` pools (parsimony, depth, branch penalty, constant ratio, op diversity,
    unlabeled input sensitivity, unsupervised probe consensus, validated macro bonus)
- G5_COMPOUND: Recursive compounding generation:
  * G4 Meta-Evaluator filters Round-1 learn solutions
  * Incremental Round-2 re-solves ONLY unsolved/flagged learn tasks at deeper reach
    using Round-1 macros + learned op order + G4 Meta-Evaluator
  * Extracts Round-2 composed abstractions + updates operator ordering under Pareto gate
- G6_ZERO_SHOT_TRANSFER: Frozen G5 meta-system + frozen w* (learned strictly on
  StrEditDSL, ZERO weight retuning) deployed zero-shot onto Grid2DDSL and LogicCircDSL.

Every single op and CPU second of discovery, probing, gating, calibration, and search
is tracked in full-ledger accounting. Zero domain-specific branches exist in this module.
"""
from __future__ import annotations

import collections
import random
import time
from dataclasses import dataclass, field
from typing import Any

from domains import (
    DomainSpec,
    Task,
    ast_branch_count,
    ast_depth,
    ast_ops,
    ast_size,
    ast_terminals,
    ast_to_str,
    expand_macros,
)


# =============================================================================
# Artifacts Discovered / Inherited Across Generations
# =============================================================================

@dataclass
class AlgebraicKnowledge:
    pruned_unary_pairs: set[tuple[str, str]] = field(default_factory=set)
    commutative_ops: set[str] = field(default_factory=set)
    idempotent_binary_ops: set[str] = field(default_factory=set)
    annihilating_binary_ops: set[str] = field(default_factory=set)
    exact_inverses: dict[str, str] = field(default_factory=dict)
    provenance: list[dict[str, Any]] = field(default_factory=list)
    discovery_ops: int = 0
    discovery_cpu_s: float = 0.0


@dataclass
class MacroLibrary:
    unary_macros: dict[str, Any] = field(default_factory=dict)
    binary_macros: dict[str, Any] = field(default_factory=dict)
    unary_order: list[str] | None = None
    binary_order: list[str] | None = None
    # G5 2nd-order Markov transition grammar: prev_op -> ordered outer unary ops (0 runtime overhead!)
    unary_transitions: dict[str, list[str]] | None = None
    provenance: list[dict[str, Any]] = field(default_factory=list)
    discovery_ops: int = 0
    discovery_cpu_s: float = 0.0

    def all_defs(self) -> dict[str, Any]:
        d = dict(self.unary_macros)
        d.update(self.binary_macros)
        return d


@dataclass
class MetaEvaluator:
    mode: str = "first_fit"  # "first_fit", "hand_mdl", "evolved", "random"
    weights: list[float] = field(default_factory=lambda: [0.0] * 8)
    pool_limit: int = 1
    adaptive_pool: bool = True
    calibration_ops: int = 0
    calibration_cpu_s: float = 0.0
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    task_id: str
    family: str
    source: str
    program_str: str | None
    expanded_ast_str: str | None
    train_ok: bool
    hidden_ok: bool
    status: int  # 1 = solved, -1 = wrong/overfit, 0 = unanswered
    search_ops: int
    search_cpu_s: float
    pool_size: int
    used_inverse: bool = False
    used_macro: bool = False


# =============================================================================
# 1. Autonomous Algebraic Identity & Exact-Inverse Discoverer
# =============================================================================

def discover_algebraic_laws(dom: DomainSpec, max_probes: int = 8) -> AlgebraicKnowledge:
    t0 = time.process_time()
    ops_count = 0
    probes = dom.probe_inputs[:max_probes]
    if "x" in dom.terminals:
        base_vals = [env["x"] for env in probes]
    else:
        non_const = [t for t in dom.terminals if t not in dom.constant_terminals]
        base_vals = [env[non_const[0]] for env in probes]

    n_p = len(base_vals)
    base_tuple = tuple(base_vals)

    unary_vecs: dict[str, tuple[Any, ...]] = {}
    vec_to_op: dict[tuple[Any, ...], str] = {base_tuple: "ID"}
    for uname, ufn in dom.unary_ops.items():
        vec = tuple(ufn(v) for v in base_vals)
        ops_count += n_p
        unary_vecs[uname] = vec
        if vec not in vec_to_op:
            vec_to_op[vec] = uname

    pruned: set[tuple[str, str]] = set()
    inverses: dict[str, str] = {}
    prov: list[dict[str, Any]] = []

    for fname, fvec in unary_vecs.items():
        for gname, gfn in dom.unary_ops.items():
            gf_vec = tuple(gfn(v) for v in fvec)
            ops_count += n_p
            if gf_vec == base_tuple:
                pruned.add((gname, fname))
                fg_vec = tuple(dom.unary_ops[fname](v) for v in unary_vecs[gname])
                ops_count += n_p
                if fg_vec == base_tuple:
                    inverses[fname] = gname
                    prov.append({"kind": "exact_inverse", "outer": gname, "inner": fname})
                else:
                    prov.append({"kind": "left_inverse", "outer": gname, "inner": fname})
            elif gf_vec == fvec:
                pruned.add((gname, fname))
                prov.append({"kind": "left_absorb_or_idemp", "outer": gname, "inner": fname})
            elif gf_vec == unary_vecs[gname]:
                pruned.add((gname, fname))
                prov.append({"kind": "right_absorb", "outer": gname, "inner": fname})
            elif gf_vec in vec_to_op:
                pruned.add((gname, fname))
                prov.append({"kind": "fusion", "outer": gname, "inner": fname, "to": vec_to_op[gf_vec]})
            elif len(set(gf_vec)) == 1:
                pruned.add((gname, fname))
                prov.append({"kind": "collapse_const", "outer": gname, "inner": fname})

    comm: set[str] = set()
    idemp_bin: set[str] = set()
    annih_bin: set[str] = set()

    sample_vecs: list[tuple[Any, ...]] = [base_tuple]
    if "x" not in dom.terminals:
        for t in dom.terminals:
            if t not in dom.constant_terminals:
                v = tuple(env[t] for env in probes)
                if v not in sample_vecs:
                    sample_vecs.append(v)
    for _, uvec in list(unary_vecs.items())[:3]:
        if uvec not in sample_vecs:
            sample_vecs.append(uvec)

    for bname, bfn in dom.binary_ops.items():
        is_idemp = True
        is_const_self = True
        for sv in sample_vecs:
            res = tuple(bfn(a, a) for a in sv)
            ops_count += n_p
            if res != sv:
                is_idemp = False
            if len(set(res)) != 1:
                is_const_self = False
        if is_idemp:
            idemp_bin.add(bname)
            prov.append({"kind": "binary_idempotent", "op": bname})
        elif is_const_self:
            annih_bin.add(bname)
            prov.append({"kind": "binary_self_annihilate", "op": bname})

        is_comm = True
        checked = 0
        for i in range(len(sample_vecs)):
            for j in range(i + 1, len(sample_vecs)):
                v1, v2 = sample_vecs[i], sample_vecs[j]
                r12 = tuple(bfn(a, b) for a, b in zip(v1, v2))
                r21 = tuple(bfn(b, a) for a, b in zip(v1, v2))
                ops_count += 2 * n_p
                checked += 1
                if r12 != r21:
                    is_comm = False
                    break
            if not is_comm:
                break
        if is_comm and checked > 0:
            comm.add(bname)
            prov.append({"kind": "binary_commutative", "op": bname})

    return AlgebraicKnowledge(
        pruned_unary_pairs=pruned,
        commutative_ops=comm,
        idempotent_binary_ops=idemp_bin,
        annihilating_binary_ops=annih_bin,
        exact_inverses=inverses,
        provenance=prov,
        discovery_ops=ops_count,
        discovery_cpu_s=time.process_time() - t0,
    )


def hand_algebraic_knowledge(dom: DomainSpec) -> AlgebraicKnowledge:
    return AlgebraicKnowledge(
        pruned_unary_pairs=set(dom.hand_unary_rewrites.keys()),
        commutative_ops=set(dom.hand_commutative_ops),
        idempotent_binary_ops=set(dom.hand_idempotent_binary_ops),
        annihilating_binary_ops=set(),
        exact_inverses=dict(dom.hand_inverses),
        provenance=[{"kind": "human_baseline"}],
    )


def random_algebraic_knowledge(dom: DomainSpec, like: AlgebraicKnowledge, seed: int) -> AlgebraicKnowledge:
    rng = random.Random(seed)
    uops = sorted(dom.unary_ops.keys())
    all_pairs = [(a, b) for a in uops for b in uops]
    rng.shuffle(all_pairs)
    n_p = min(len(like.pruned_unary_pairs), len(all_pairs) // 3)
    return AlgebraicKnowledge(
        pruned_unary_pairs=set(all_pairs[:n_p]),
        provenance=[{"kind": "random_placebo", "n_pruned": n_p}],
    )


# =============================================================================
# 2. Domain-Agnostic 8-Feature Candidate Scorer & Meta-Evaluator Evolution (G4)
# =============================================================================

FEATURE_NAMES = (
    "neg_size",
    "neg_depth",
    "neg_branches",
    "neg_const_ratio",
    "op_diversity",
    "input_sensitivity",
    "probe_consensus",
    "uses_macro",
)


def extract_candidate_features(
    dom: DomainSpec,
    candidates: list[Any],
    macro_defs: dict[str, Any],
    max_probes: int = 8,
) -> tuple[list[list[float]], int]:
    """Purely domain-agnostic structural + UNSUPERVISED probe features. Zero hidden labels."""
    probes = dom.probe_inputs[:max_probes]
    n_c = len(candidates)
    ops_used = 0
    probe_vecs: list[tuple[Any, ...]] = []
    expanded_asts: list[Any] = []
    for c in candidates:
        exp = expand_macros(c, macro_defs) if macro_defs else c
        expanded_asts.append(exp)
        vec, o = dom.eval_batch(exp, probes, None)
        ops_used += o
        probe_vecs.append(vec)

    feats: list[list[float]] = []
    const_set = set(dom.constant_terminals)
    for i, (orig, exp, pvec) in enumerate(zip(candidates, expanded_asts, probe_vecs)):
        sz = float(ast_size(exp))
        dp = float(ast_depth(exp))
        br = float(ast_branch_count(exp))
        terms = ast_terminals(exp)
        n_const = sum(1 for t in terms if t in const_set)
        const_ratio = n_const / max(1, len(terms))
        ops_list = ast_ops(exp)
        op_div = (len(set(ops_list)) / len(ops_list)) if ops_list else 1.0
        uniq_outs = len(set(pvec))
        denom = max(2, min(len(probes), 6))
        input_sens = min(1.0, (uniq_outs - 1) / max(1, denom - 1)) if uniq_outs > 1 else 0.0
        if n_c > 1:
            agree = 0.0
            for j in range(n_c):
                if i == j:
                    continue
                same = sum(1 for a, b in zip(pvec, probe_vecs[j]) if a == b)
                agree += same / len(probes)
            consensus = agree / (n_c - 1)
        else:
            consensus = 0.5
        uses_mac = 1.0 if any(op.startswith("m_") or op.startswith("r2_") for op in ast_ops(orig)) else 0.0
        feats.append([
            -sz / 10.0,
            -dp / 5.0,
            -br,
            -const_ratio,
            op_div,
            input_sens,
            consensus,
            uses_mac,
        ])
    return feats, ops_used


def score_and_select_candidate(
    dom: DomainSpec,
    candidates: list[Any],
    evaluator: MetaEvaluator,
    macro_defs: dict[str, Any],
) -> tuple[Any, int]:
    if len(candidates) == 1 or evaluator.mode == "first_fit":
        return candidates[0], 0
    if evaluator.mode == "hand_mdl":
        best = min(
            candidates,
            key=lambda c: (
                ast_branch_count(expand_macros(c, macro_defs) if macro_defs else c),
                ast_size(expand_macros(c, macro_defs) if macro_defs else c),
                ast_depth(expand_macros(c, macro_defs) if macro_defs else c),
                ast_to_str(c),
            ),
        )
        return best, 0
    feats, f_ops = extract_candidate_features(dom, candidates, macro_defs)
    w = evaluator.weights
    best_idx = max(range(len(feats)), key=lambda i: sum(wi * fi for wi, fi in zip(w, feats[i])))
    return candidates[best_idx], f_ops


# =============================================================================
# 3. Cost-Ordered Unified Synthesizer (with Adaptive Suspicion-Triggered Pooling)
# =============================================================================

def _synthesize_core(
    dom: DomainSpec,
    task: Task,
    op_budget: int,
    alg: AlgebraicKnowledge | None = None,
    lib: MacroLibrary | None = None,
    pool_limit: int = 1,
    adaptive_pool: bool = True,
    use_oe: bool = True,
    use_inverses: bool = True,
    max_cost: int = 5,
    cpu_cap_s: float | None = None,
) -> tuple[list[Any], int, float, bool]:
    t0 = time.process_time()
    train_envs = [env for env, _ in task.train]
    train_ys = tuple(y for _, y in task.train)
    n_train = len(train_envs)
    low_cardinality_outputs = len(set(train_ys)) <= 2

    pruned_pairs = alg.pruned_unary_pairs if alg else set()
    comm_ops = alg.commutative_ops if alg else set()
    idemp_bin = alg.idempotent_binary_ops if alg else set()
    annih_bin = alg.annihilating_binary_ops if alg else set()
    inverses = alg.exact_inverses if (alg and use_inverses) else {}

    u_macros = lib.unary_macros if lib else {}
    b_macros = lib.binary_macros if lib else {}
    macro_defs = lib.all_defs() if lib else {}

    if lib and lib.unary_order:
        u_names = [u for u in lib.unary_order if u in dom.unary_ops] + [u for u in dom.unary_ops if u not in lib.unary_order]
    else:
        u_names = list(dom.unary_ops.keys())
    u_ops_items = [(u, dom.unary_ops[u]) for u in u_names]

    # Precompute zero-overhead 2nd-order transition table: prev_op -> [(uname, ufn), ...]
    u_trans_items: dict[str, list[tuple[str, Any]]] = {}
    if lib and lib.unary_transitions:
        for prev_op, next_list in lib.unary_transitions.items():
            ordered = [u for u in next_list if u in dom.unary_ops] + [u for u in u_names if u not in next_list]
            u_trans_items[prev_op] = [(u, dom.unary_ops[u]) for u in ordered]

    if lib and lib.binary_order:
        b_names = [b for b in lib.binary_order if b in dom.binary_ops] + [b for b in dom.binary_ops if b not in lib.binary_order]
    else:
        b_names = list(dom.binary_ops.keys())
    b_ops_items = [(b, dom.binary_ops[b]) for b in b_names]

    u_macro_fns = [(m, tmpl, max(1, len(ast_ops(tmpl)))) for m, tmpl in u_macros.items()]
    b_macro_fns = [(m, tmpl, max(1, len(ast_ops(tmpl)))) for m, tmpl in b_macros.items()]

    ops = 0
    pool_extra_ops = max(450, int(op_budget * 0.30)) if pool_limit > 1 else 0
    first_hit_ops: int | None = None

    inv_targets: dict[tuple[Any, ...], str] = {}
    if inverses:
        for fwd_op, inv_op in inverses.items():
            try:
                inv_vec = tuple(dom.unary_ops[inv_op](y) for y in train_ys)
                ops += n_train
                chk = tuple(dom.unary_ops[fwd_op](v) for v in inv_vec)
                ops += n_train
                if chk == train_ys and inv_vec != train_ys:
                    inv_targets[inv_vec] = fwd_op
            except Exception:
                continue

    consistent_pool: list[Any] = []
    consistent_strs: set[str] = set()
    used_inverse_hit = False

    def register_hit(ast_node: Any, via_inv: bool = False) -> bool:
        nonlocal used_inverse_hit, first_hit_ops
        s = ast_to_str(ast_node)
        if s not in consistent_strs:
            consistent_strs.add(s)
            consistent_pool.append(ast_node)
            if via_inv:
                used_inverse_hit = True
            if first_hit_ops is None:
                first_hit_ops = ops
        if pool_limit <= 1:
            return True
        if adaptive_pool and len(consistent_pool) == 1:
            exp = expand_macros(ast_node, macro_defs) if macro_defs else ast_node
            # Domain-agnostic suspicion trigger:
            # Stop immediately if the first hit is already simple, branch-free, AND outputs have high cardinality!
            is_suspicious = (
                ast_branch_count(exp) > 0
                or low_cardinality_outputs
                or ast_size(exp) >= 5
            )
            if not is_suspicious:
                return True
        return len(consistent_pool) >= pool_limit

    def budget_exceeded() -> bool:
        if ops >= op_budget:
            return True
        if adaptive_pool and consistent_pool and first_hit_ops is not None:
            if (ops - first_hit_ops) >= pool_extra_ops:
                return True
        if cpu_cap_s is not None and (time.process_time() - t0) >= cpu_cap_s:
            return True
        return False

    pred_splits = []
    for pname, pfn in dom.predicates.items():
        t_idx = tuple(i for i, e in enumerate(train_envs) if pfn(e))
        f_idx = tuple(i for i, e in enumerate(train_envs) if not pfn(e))
        ops += n_train
        if t_idx and f_idx:
            pred_splits.append((pname, t_idx, f_idx, tuple(train_ys[i] for i in t_idx), tuple(train_ys[i] for i in f_idx)))
    pt_hits: dict[str, list[Any]] = {p[0]: [] for p in pred_splits}
    pf_hits: dict[str, list[Any]] = {p[0]: [] for p in pred_splits}

    seen_vecs: set[tuple[Any, ...]] = set()
    levels: list[list[tuple[Any, tuple[Any, ...], str | None]]] = []

    def record_expr(ast_node: Any, vec: tuple[Any, ...], top_op: str | None, lvl_list: list) -> bool:
        if vec == train_ys:
            # V14 fix: never OE-collapse distinct target-consistent programs.
            # Diverse target pool is required for meta-evaluator selection.
            if register_hit(ast_node, via_inv=False):
                return True
            # Still record as intermediate only if OE allows (keeps graph searchable)
            # but do NOT block other target hits via seen_vecs.
            if not use_oe:
                lvl_list.append((ast_node, vec, top_op))
            elif vec not in seen_vecs:
                # keep representative for inverse/split composition, but mark seen
                seen_vecs.add(vec)
                lvl_list.append((ast_node, vec, top_op))
            return False
        if inv_targets and vec in inv_targets:
            fwd_op = inv_targets[vec]
            if not (top_op is not None and (fwd_op, top_op) in pruned_pairs):
                if register_hit((fwd_op, ast_node), via_inv=True):
                    return True
        if pred_splits:
            for pname, t_idx, f_idx, t_ys, f_ys in pred_splits:
                if len(pt_hits[pname]) < 3 and tuple(vec[i] for i in t_idx) == t_ys:
                    pt_hits[pname].append(ast_node)
                    for f_ast in pf_hits[pname]:
                        if register_hit(("if", pname, ast_node, f_ast), via_inv=False):
                            return True
                if len(pf_hits[pname]) < 3 and tuple(vec[i] for i in f_idx) == f_ys:
                    pf_hits[pname].append(ast_node)
                    for t_ast in pt_hits[pname]:
                        if register_hit(("if", pname, t_ast, ast_node), via_inv=False):
                            return True
        if use_oe:
            if vec not in seen_vecs:
                seen_vecs.add(vec)
                lvl_list.append((ast_node, vec, top_op))
        else:
            lvl_list.append((ast_node, vec, top_op))
        return False

    lvl0: list[tuple[Any, tuple[Any, ...], str | None]] = []
    done = False
    for term in dom.terminals:
        vec = tuple(env[term] for env in train_envs)
        if record_expr(term, vec, None, lvl0):
            done = True
            break
    levels.append(lvl0)

    multi_term = len(dom.terminals) > 1

    for cost in range(1, max_cost + 1):
        if done or budget_exceeded():
            break
        cur_lvl: list[tuple[Any, tuple[Any, ...], str | None]] = []
        prev_lvl = levels[cost - 1]

        if u_macro_fns and not done:
            for mname, mtmpl, m_cost in u_macro_fns:
                if done or budget_exceeded():
                    break
                for ast_a, vec_a, _ in prev_lvl:
                    if budget_exceeded():
                        break
                    vec_new = tuple(dom.eval_ast(mtmpl, {"$0": v})[0] for v in vec_a)
                    ops += n_train * m_cost
                    if record_expr((mname, ast_a), vec_new, mname, cur_lvl):
                        done = True
                        break

        if not done:
            for ast_a, vec_a, top_a in prev_lvl:
                if done or budget_exceeded():
                    break
                iter_u = u_trans_items.get(top_a, u_ops_items) if top_a is not None else u_ops_items
                for uname, ufn in iter_u:
                    if top_a is not None and (uname, top_a) in pruned_pairs:
                        continue
                    if budget_exceeded():
                        break
                    vec_new = tuple(ufn(v) for v in vec_a)
                    ops += n_train
                    if record_expr((uname, ast_a), vec_new, uname, cur_lvl):
                        done = True
                        break

        if (b_macro_fns or b_ops_items) and not done and not budget_exceeded():
            pair_sum = cost - 1
            if pair_sum >= (0 if multi_term else 1):
                if b_macro_fns:
                    for mname, mtmpl, m_cost in b_macro_fns:
                        if done or budget_exceeded():
                            break
                        for c1 in range(0, pair_sum + 1):
                            c2 = pair_sum - c1
                            if c1 >= len(levels) or c2 >= len(levels):
                                continue
                            la = levels[c1][:28]
                            lb = levels[c2][:28]
                            for ast_a, vec_a, _ in la:
                                if done or budget_exceeded():
                                    break
                                for ast_b, vec_b, _ in lb:
                                    if budget_exceeded():
                                        break
                                    vec_new = tuple(dom.eval_ast(mtmpl, {"$0": va, "$1": vb})[0] for va, vb in zip(vec_a, vec_b))
                                    ops += n_train * m_cost
                                    if record_expr((mname, ast_a, ast_b), vec_new, mname, cur_lvl):
                                        done = True
                                        break

                if b_ops_items and not done:
                    for bname, bfn in b_ops_items:
                        if done or budget_exceeded():
                            break
                        is_comm = bname in comm_ops
                        skip_self = (bname in idemp_bin) or (bname in annih_bin)
                        for c1 in range(0, pair_sum + 1):
                            c2 = pair_sum - c1
                            if c1 >= len(levels) or c2 >= len(levels):
                                continue
                            if is_comm and c1 > c2:
                                continue
                            la = levels[c1][:36]
                            lb = levels[c2][:36]
                            for i, (ast_a, vec_a, _) in enumerate(la):
                                if done or budget_exceeded():
                                    break
                                j_start = i if (is_comm and c1 == c2) else 0
                                for j in range(j_start, len(lb)):
                                    if skip_self and c1 == c2 and i == j:
                                        continue
                                    if budget_exceeded():
                                        break
                                    ast_b, vec_b, _ = lb[j]
                                    vec_new = tuple(bfn(va, vb) for va, vb in zip(vec_a, vec_b))
                                    ops += n_train
                                    if record_expr((bname, ast_a, ast_b), vec_new, bname, cur_lvl):
                                        done = True
                                        break

        if len(cur_lvl) > 140:
            cur_lvl = cur_lvl[:140]
        levels.append(cur_lvl)

    return consistent_pool, ops, (time.process_time() - t0), used_inverse_hit


def synthesize_task(
    dom: DomainSpec,
    task: Task,
    op_budget: int,
    alg: AlgebraicKnowledge | None = None,
    lib: MacroLibrary | None = None,
    evaluator: MetaEvaluator | None = None,
    use_oe: bool = True,
    use_inverses: bool = True,
    max_cost: int = 5,
    cpu_cap_s: float | None = None,
) -> TaskResult:
    ev = evaluator if evaluator else MetaEvaluator(mode="first_fit", pool_limit=1)
    macro_defs = lib.all_defs() if lib else {}
    t0 = time.process_time()

    pool, ops, _, used_inv = _synthesize_core(
        dom, task, op_budget=op_budget, alg=alg, lib=lib,
        pool_limit=ev.pool_limit, adaptive_pool=ev.adaptive_pool,
        use_oe=use_oe, use_inverses=use_inverses,
        max_cost=max_cost, cpu_cap_s=cpu_cap_s,
    )

    chosen_ast: Any = None
    if pool:
        chosen_ast, eval_ops = score_and_select_candidate(dom, pool, ev, macro_defs)
        ops += eval_ops

    search_cpu_s = time.process_time() - t0

    if chosen_ast is None:
        return TaskResult(
            task_id=task.task_id, family=task.family, source=task.source,
            program_str=None, expanded_ast_str=None,
            train_ok=False, hidden_ok=False, status=0,
            search_ops=ops, search_cpu_s=search_cpu_s, pool_size=0,
        )

    expanded = expand_macros(chosen_ast, macro_defs) if macro_defs else chosen_ast
    t_envs = [e for e, _ in task.train]
    t_ys = tuple(y for _, y in task.train)
    t_pred, _ = dom.eval_batch(expanded, t_envs, None)
    train_ok = (t_pred == t_ys)

    h_envs = [e for e, _ in task.hidden]
    h_ys = tuple(y for _, y in task.hidden)
    h_pred, _ = dom.eval_batch(expanded, h_envs, None)
    hidden_ok = (h_pred == h_ys)
    status = 1 if (train_ok and hidden_ok) else -1
    used_mac = any(op.startswith("m_") or op.startswith("r2_") or op.startswith("hand_") for op in ast_ops(chosen_ast))

    return TaskResult(
        task_id=task.task_id, family=task.family, source=task.source,
        program_str=ast_to_str(chosen_ast), expanded_ast_str=ast_to_str(expanded),
        train_ok=train_ok, hidden_ok=hidden_ok, status=status,
        search_ops=ops, search_cpu_s=search_cpu_s, pool_size=len(pool),
        used_inverse=used_inv, used_macro=used_mac,
    )


# =============================================================================
# 4. Macro Abstraction & Discovery Machinery (G2 Flat vs G3/G5 Improved)
# =============================================================================

def parse_ast_str(s: str) -> Any:
    toks = s.replace("(", " ( ").replace(")", " ) ").split()
    pos = 0

    def parse_one() -> Any:
        nonlocal pos
        tok = toks[pos]
        pos += 1
        if tok == "(":
            lst = []
            while toks[pos] != ")":
                lst.append(parse_one())
            pos += 1
            return tuple(lst)
        return tok

    return parse_one()


def _extract_unary_chains(node: Any) -> list[Any]:
    out: list[Any] = []
    if isinstance(node, str):
        return out
    if node[0] == "if":
        return _extract_unary_chains(node[2]) + _extract_unary_chains(node[3])
    if len(node) == 2 and isinstance(node[1], tuple) and len(node[1]) == 2 and node[1][0] != "if":
        out.append((node[0], (node[1][0], "$0")))
    for c in node[1:]:
        out.extend(_extract_unary_chains(c))
    return out


def _extract_anti_unified_templates(node: Any) -> tuple[list[Any], list[Any]]:
    u_tmpls: list[Any] = []
    b_tmpls: list[Any] = []
    if isinstance(node, str):
        return u_tmpls, b_tmpls
    if node[0] == "if":
        u1, b1 = _extract_anti_unified_templates(node[2])
        u2, b2 = _extract_anti_unified_templates(node[3])
        return u1 + u2, b1 + b2

    if len(node) == 2:
        ch = node[1]
        if isinstance(ch, tuple) and ch[0] != "if":
            if len(ch) == 2:
                u_tmpls.append((node[0], (ch[0], "$0")))
                if isinstance(ch[1], tuple) and len(ch[1]) == 2 and ch[1][0] != "if":
                    u_tmpls.append((node[0], (ch[0], (ch[1][0], "$0"))))
            elif len(ch) == 3:
                b_tmpls.append((node[0], (ch[0], "$0", "$1")))
    elif len(node) == 3:
        c1, c2 = node[1], node[2]
        if isinstance(c2, tuple) and len(c2) == 2 and c2[0] != "if" and c2[1] == c1:
            u_tmpls.append((node[0], "$0", (c2[0], "$0")))
        if isinstance(c1, tuple) and len(c1) == 2 and c1[0] != "if" and c1[1] == c2:
            u_tmpls.append((node[0], (c1[0], "$0"), "$0"))
        if isinstance(c2, tuple) and len(c2) == 2 and c2[0] != "if":
            b_tmpls.append((node[0], "$0", (c2[0], "$1")))
        if isinstance(c1, tuple) and len(c1) == 2 and c1[0] != "if":
            b_tmpls.append((node[0], (c1[0], "$0"), "$1"))
        if (
            isinstance(c1, tuple) and len(c1) == 2 and c1[0] != "if"
            and isinstance(c2, tuple) and len(c2) == 2 and c2[0] != "if"
            and c1[1] == c2[1]
        ):
            u_tmpls.append((node[0], (c1[0], "$0"), (c2[0], "$0")))

    for c in node[1:]:
        uc, bc = _extract_anti_unified_templates(c)
        u_tmpls.extend(uc)
        b_tmpls.extend(bc)
    return u_tmpls, b_tmpls


def mine_flat_library(
    dom: DomainSpec,
    learn_tasks: list[Task],
    op_budget: int,
    alg: AlgebraicKnowledge,
    max_k: int = 8,
) -> MacroLibrary:
    """G2_FLAT_LIB: Naive frequency-only subterm library (no Pareto gate, no learned op order)."""
    t0 = time.process_time()
    disc_ops = 0
    counts: collections.Counter[Any] = collections.Counter()
    mine_b = max(600, int(op_budget * 0.45))
    for task in learn_tasks:
        res = synthesize_task(dom, task, op_budget=mine_b, alg=alg, lib=None, use_oe=True, use_inverses=False)
        disc_ops += res.search_ops
        if res.expanded_ast_str:
            ast = parse_ast_str(res.expanded_ast_str)
            for tmpl in set(_extract_unary_chains(ast)):
                counts[tmpl] += 1

    u_macros: dict[str, Any] = {}
    prov: list[dict[str, Any]] = []
    for idx, (tmpl, cnt) in enumerate(counts.most_common(max_k)):
        if cnt < 2:
            continue
        name = f"m_flat_{idx}"
        u_macros[name] = tmpl
        prov.append({"name": name, "template": ast_to_str(tmpl), "count": cnt, "gate": "frequency_only"})

    return MacroLibrary(
        unary_macros=u_macros,
        binary_macros={},
        provenance=prov,
        discovery_ops=disc_ops,
        discovery_cpu_s=time.process_time() - t0,
    )


def mine_improved_library(
    dom: DomainSpec,
    learn_tasks: list[Task],
    op_budget: int,
    alg: AlgebraicKnowledge,
    evaluator: MetaEvaluator | None = None,
    base_lib: MacroLibrary | None = None,
    prev_results: list[TaskResult] | None = None,
    prefix: str = "m_au",
    max_unary: int = 3,
    max_binary: int = 2,
    use_inverses: bool = True,
) -> tuple[MacroLibrary, list[TaskResult]]:
    """G3 (Round-1) & G5 (Incremental Round-2) Self-Improved Discoverer.
    - Round-1 (`prev_results is None`): solves all `learn_tasks` at lean budget (0.45x).
    - Round-2 (`prev_results is not None`): incrementally re-solves ONLY unsolved or
      branch-flagged tasks at deeper reach (0.75x) using Round-1 macros + G4 Meta-Evaluator,
      avoiding redundant re-solving while unlocking deeper programs for Round-2 abstraction!
    """
    t0 = time.process_time()
    disc_ops = 0
    solved_results: list[TaskResult] = []
    u_counts: collections.Counter[Any] = collections.Counter()
    b_counts: collections.Counter[Any] = collections.Counter()
    op_freq: collections.Counter[str] = collections.Counter()
    bigram_freq: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)

    def _collect_bigrams(node: Any, w: int) -> None:
        if isinstance(node, str):
            return
        if node[0] == "if":
            _collect_bigrams(node[2], w)
            _collect_bigrams(node[3], w)
            return
        if len(node) == 2 and isinstance(node[1], tuple) and len(node[1]) == 2 and node[1][0] != "if":
            bigram_freq[node[1][0]][node[0]] += w
        for ch in node[1:]:
            _collect_bigrams(ch, w)

    if prev_results is None:
        mine_budget = max(700, int(op_budget * 0.45))
        for task in learn_tasks:
            res = synthesize_task(
                dom, task, op_budget=mine_budget, alg=alg, lib=base_lib,
                evaluator=evaluator, use_oe=True, use_inverses=use_inverses,
            )
            disc_ops += res.search_ops
            solved_results.append(res)
    else:
        # Incremental Round-2: keep clean solved Round-1 programs, re-solve ONLY unsolved or branch-flagged!
        r2_budget = max(900, int(op_budget * 0.75))
        for task, pr in zip(learn_tasks, prev_results):
            needs_r2 = (not pr.train_ok) or (pr.expanded_ast_str is not None and "(if " in pr.expanded_ast_str)
            if needs_r2:
                res = synthesize_task(
                    dom, task, op_budget=r2_budget, alg=alg, lib=base_lib,
                    evaluator=evaluator, use_oe=True, use_inverses=use_inverses,
                )
                disc_ops += res.search_ops
                solved_results.append(res if res.train_ok else pr)
            else:
                solved_results.append(pr)

    for res in solved_results:
        if res.expanded_ast_str:
            ast = parse_ast_str(res.expanded_ast_str)
            w = 1 if (evaluator and evaluator.mode == "evolved" and ast_branch_count(ast) >= 1) else 2
            for op in ast_ops(ast):
                op_freq[op] += w
            _collect_bigrams(ast, w)
            ut, bt = _extract_anti_unified_templates(ast)
            for t in set(ut):
                if base_lib and t in base_lib.unary_macros.values():
                    continue
                if len(t) == 2 and isinstance(t[1], tuple) and len(t[1]) == 2 and (t[0], t[1][0]) in alg.pruned_unary_pairs:
                    continue
                u_counts[t] += w
            for t in set(bt):
                if base_lib and t in base_lib.binary_macros.values():
                    continue
                b_counts[t] += w

    u_order = sorted(dom.unary_ops.keys(), key=lambda o: (-op_freq[o], o))
    b_order = sorted(dom.binary_ops.keys(), key=lambda o: (-op_freq[o], o))

    # G5 (Round-2) proposes regularized 2nd-order Markov transitions ONLY for high-support bigrams (>= 3)
    cand_trans: dict[str, list[str]] | None = None
    if prev_results is not None and bigram_freq:
        tmp_trans: dict[str, list[str]] = {}
        for prev_op, cnts in bigram_freq.items():
            strong = {o: c for o, c in cnts.items() if c >= 3}
            if strong:
                tmp_trans[prev_op] = sorted(
                    dom.unary_ops.keys(),
                    key=lambda o: (-strong.get(o, 0), -op_freq[o], o),
                )
        if tmp_trans:
            cand_trans = tmp_trans

    u_cands = sorted(
        [(t, c, c * max(1, ast_size(t) - 2)) for t, c in u_counts.items() if c >= 3],
        key=lambda x: (-x[2], -x[1], ast_to_str(x[0])),
    )[:3]
    b_cands = sorted(
        [(t, c, c * max(1, ast_size(t) - 2)) for t, c in b_counts.items() if c >= 3],
        key=lambda x: (-x[2], -x[1], ast_to_str(x[0])),
    )[:2]

    cur_u = dict(base_lib.unary_macros) if base_lib else {}
    cur_b = dict(base_lib.binary_macros) if base_lib else {}
    cur_trans = dict(base_lib.unary_transitions) if (base_lib and base_lib.unary_transitions) else None
    prov = list(base_lib.provenance) if base_lib else []

    hard_first = sorted(zip(learn_tasks, solved_results), key=lambda p: (1 if p[1].train_ok else 0, -p[1].search_ops))
    gate_tasks = [t for t, _ in hard_first[:4]]
    gate_budget = max(500, int(op_budget * 0.4))

    def eval_gate(u_d: dict[str, Any], b_d: dict[str, Any], tr: dict[str, list[str]] | None) -> tuple[int, int, float]:
        nonlocal disc_ops
        tmp = MacroLibrary(unary_macros=u_d, binary_macros=b_d, unary_order=u_order, binary_order=b_order, unary_transitions=tr)
        hits = 0
        tot_o = 0
        tot_c = 0.0
        for gt in gate_tasks:
            r = synthesize_task(dom, gt, op_budget=gate_budget, alg=alg, lib=tmp, use_oe=True, use_inverses=use_inverses)
            disc_ops += r.search_ops
            tot_o += r.search_ops
            tot_c += r.search_cpu_s
            if r.train_ok:
                hits += 1
        return hits, tot_o, tot_c

    if u_cands or b_cands or cand_trans:
        base_h, base_o, base_c = eval_gate(cur_u, cur_b, cur_trans)
    else:
        base_h, base_o, base_c = 0, 1, 1.0

    # Fail-closed Pareto gate for 2nd-order Markov transition grammar
    if cand_trans:
        h, o, c_s = eval_gate(cur_u, cur_b, cand_trans)
        admit_tr = (h > base_h and c_s <= base_c * 1.15) or (h >= base_h and o <= base_o * 0.94 and c_s <= base_c * 1.05)
        prov.append({
            "name": f"{prefix}_markov_trans",
            "kind": "transition_grammar",
            "n_keys": len(cand_trans),
            "gate_hits_delta": h - base_h,
            "gate_ops_ratio": round(o / max(1, base_o), 4),
            "admitted": admit_tr,
        })
        if admit_tr:
            cur_trans = cand_trans
            base_h, base_o, base_c = h, o, c_s

    added_u = 0
    for idx, (tmpl, cnt, comp) in enumerate(u_cands):
        if added_u >= max_unary:
            break
        name = f"{prefix}_u{idx}"
        trial_u = dict(cur_u)
        trial_u[name] = tmpl
        h, o, c_s = eval_gate(trial_u, cur_b, cur_trans)
        admit = (
            (h > base_h and c_s <= base_c * 1.15)
            or (h >= base_h and o <= base_o * 0.94 and c_s <= base_c * 1.05)
        )
        prov.append({
            "name": name, "kind": "unary", "template": ast_to_str(tmpl),
            "weighted_count": cnt, "compression": comp,
            "gate_hits_delta": h - base_h,
            "gate_ops_ratio": round(o / max(1, base_o), 4),
            "admitted": admit,
        })
        if admit:
            cur_u = trial_u
            base_h, base_o, base_c = h, o, c_s
            added_u += 1

    added_b = 0
    for idx, (tmpl, cnt, comp) in enumerate(b_cands):
        if added_b >= max_binary:
            break
        name = f"{prefix}_b{idx}"
        trial_b = dict(cur_b)
        trial_b[name] = tmpl
        h, o, c_s = eval_gate(cur_u, trial_b, cur_trans)
        admit = (
            (h > base_h and c_s <= base_c * 1.15)
            or (h >= base_h and o <= base_o * 0.94 and c_s <= base_c * 1.05)
        )
        prov.append({
            "name": name, "kind": "binary", "template": ast_to_str(tmpl),
            "weighted_count": cnt, "compression": comp,
            "gate_hits_delta": h - base_h,
            "gate_ops_ratio": round(o / max(1, base_o), 4),
            "admitted": admit,
        })
        if admit:
            cur_b = trial_b
            base_h, base_o, base_c = h, o, c_s
            added_b += 1

    lib = MacroLibrary(
        unary_macros=cur_u,
        binary_macros=cur_b,
        unary_order=u_order,
        binary_order=b_order,
        unary_transitions=cur_trans,
        provenance=prov,
        discovery_ops=disc_ops + (base_lib.discovery_ops if base_lib else 0),
        discovery_cpu_s=(time.process_time() - t0) + (base_lib.discovery_cpu_s if base_lib else 0.0),
    )
    return lib, solved_results


def hand_macro_library(dom: DomainSpec) -> MacroLibrary:
    u_m, b_m = {}, {}
    for k, tmpl in dom.hand_macros.items():
        if "$1" in ast_to_str(tmpl):
            b_m[k] = tmpl
        else:
            u_m[k] = tmpl
    return MacroLibrary(unary_macros=u_m, binary_macros=b_m, provenance=[{"kind": "human_baseline"}])


def random_macro_library(dom: DomainSpec, like: MacroLibrary, seed: int) -> MacroLibrary:
    rng = random.Random(seed + 777)
    uops = sorted(dom.unary_ops.keys())
    bops = sorted(dom.binary_ops.keys())
    u_m = {f"m_rand_u{i}": (rng.choice(uops), (rng.choice(uops), "$0")) for i in range(max(1, len(like.unary_macros)))} if len(uops) >= 2 else {}
    b_m = {f"m_rand_b{i}": (rng.choice(uops), (rng.choice(bops), "$0", "$1")) for i in range(len(like.binary_macros))} if (uops and bops) else {}
    u_ord = list(uops)
    rng.shuffle(u_ord)
    b_ord = list(bops)
    rng.shuffle(b_ord)
    return MacroLibrary(unary_macros=u_m, binary_macros=b_m, unary_order=u_ord, binary_order=b_ord, provenance=[{"kind": "random_placebo"}])


# =============================================================================
# 5. Autonomous Evolution of Evaluation Machinery (G4 Meta-Evaluator)
# =============================================================================

def evolve_meta_evaluator(
    dom: DomainSpec,
    learn_tasks: list[Task],
    op_budget: int,
    alg: AlgebraicKnowledge,
    lib: MacroLibrary,
    pool_limit: int = 8,
    seed: int = 0,
) -> MetaEvaluator:
    """Autonomously evolve the 8-feature domain-agnostic Meta-Evaluator strictly on `learn_tasks`.
    Uses compact 2-example sub-views strictly inside `learn_tasks` to expose real overfitting
    vs generalization contrasts at low discovery cost!
    """
    t0 = time.process_time()
    cal_ops = 0
    macro_defs = lib.all_defs()
    cal_budget = max(800, int(op_budget * 0.5))

    task_records: list[tuple[list[list[float]], list[bool]]] = []
    # V14: use multi-view leave-one-out on learn tasks (all small leave-outs), and
    # keep pools where any generalizing candidate exists; this avoids sparse/zero collapse.
    cal_tasks: list[Task] = []
    for t in learn_tasks:
        ntr = len(t.train)
        if ntr < 2:
            continue
        # leave-one-out views (cap to 3 for cost)
        for i in range(min(ntr, 3)):
            tr = [ex for j, ex in enumerate(t.train) if j != i]
            hd = [t.train[i]] + list(t.hidden)
            cal_tasks.append(Task(
                task_id=f"{t.task_id}_loo{i}",
                domain=t.domain, family=t.family, train=tr, hidden=hd,
                source="learn_internal_loo",
            ))

    for task in cal_tasks:
        cands, s_ops, _, _ = _synthesize_core(
            dom, task, op_budget=cal_budget, alg=alg, lib=lib,
            pool_limit=pool_limit, adaptive_pool=False, use_oe=True, use_inverses=True,
        )
        cal_ops += s_ops
        if len(cands) < 2:
            continue
        feats, f_ops = extract_candidate_features(dom, cands, macro_defs)
        cal_ops += f_ops
        val_envs = [e for e, _ in task.hidden]
        val_ys = tuple(y for _, y in task.hidden)
        ok_flags = []
        for c in cands:
            exp = expand_macros(c, macro_defs) if macro_defs else c
            pred, _ = dom.eval_batch(exp, val_envs, None)
            ok_flags.append(pred == val_ys)
        if any(ok_flags) and not all(ok_flags):
            task_records.append((feats, ok_flags))

    rng = random.Random(seed + 4242)

    def eval_weights(wv: list[float], recs: list[tuple[list[list[float]], list[bool]]]) -> float:
        if not recs:
            return 0.0
        hits = 0.0
        margin_sum = 0.0
        for feats, oks in recs:
            scores = [sum(wi * fi for wi, fi in zip(wv, fv)) for fv in feats]
            best_i = max(range(len(scores)), key=lambda i: scores[i])
            if oks[best_i]:
                hits += 1.0
            good_max = max(s for s, ok in zip(scores, oks) if ok)
            bad_max = max(s for s, ok in zip(scores, oks) if not ok)
            margin_sum += max(-1.0, min(1.0, good_max - bad_max))
        l2 = sum(x * x for x in wv)
        return (hits / len(recs)) + 0.20 * (margin_sum / len(recs)) - 0.015 * l2

    # Non-negative monotonic generalization signals (prevents sign-flip overfitting on small pools!)
    # Every feature is oriented so larger value = simpler / less branchy / higher probe consensus
    grid = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5]
    prior_w = [1.0, 0.5, 1.0, 0.5, 0.25, 0.5, 1.0, 0.25]
    best_w = list(prior_w)
    best_obj = eval_weights(best_w, task_records) if task_records else 0.0

    if len(task_records) >= 1:
        starts = [
            list(prior_w),
            [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.5, 0.0],
            [2.0, 1.0, 1.0, 0.5, 0.0, 0.0, 1.5, 0.0], # strong parsimony+consensus
        ]
        for _ in range(10):
            starts.append([rng.choice([0.0, 0.25, 0.5, 1.0, 1.5]) for _ in FEATURE_NAMES])

        for init_w in starts:
            cur_w = list(init_w)
            cur_obj = eval_weights(cur_w, task_records)
            for _ in range(3):
                improved = False
                for d in range(len(FEATURE_NAMES)):
                    orig = cur_w[d]
                    best_v = orig
                    for g in grid:
                        cur_w[d] = g
                        obj = eval_weights(cur_w, task_records)
                        if obj > cur_obj + 1e-9:
                            cur_obj = obj
                            best_v = g
                            improved = True
                    cur_w[d] = best_v
                if not improved:
                    break
            if cur_obj > best_obj + 1e-9:
                best_obj = cur_obj
                best_w = list(cur_w)

    ff_hits = sum(1 for _, oks in task_records if oks[0])
    ev_hits = sum(
        1 for feats, oks in task_records
        if oks[max(range(len(feats)), key=lambda i: sum(wi * fi for wi, fi in zip(best_w, feats[i])))]
    )

    return MetaEvaluator(
        mode="evolved",
        weights=best_w,
        pool_limit=pool_limit,
        adaptive_pool=True,
        calibration_ops=cal_ops,
        calibration_cpu_s=time.process_time() - t0,
        provenance={
            "feature_names": list(FEATURE_NAMES),
            "weights": dict(zip(FEATURE_NAMES, [round(x, 4) for x in best_w])),
            "informative_learn_pools": len(task_records),
            "internal_first_fit_hits": ff_hits,
            "internal_evolved_hits": ev_hits,
            "objective": round(best_obj, 4),
        },
    )


def random_meta_evaluator(seed: int, pool_limit: int = 8) -> MetaEvaluator:
    rng = random.Random(seed + 8888)
    w = [rng.uniform(-2.0, 2.0) for _ in FEATURE_NAMES]
    return MetaEvaluator(mode="random", weights=w, pool_limit=pool_limit, adaptive_pool=True, provenance={"kind": "random_placebo"})
