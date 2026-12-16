#!/usr/bin/env python3
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"


def load_jsonl(name):
    return [json.loads(line) for line in (RAW / name).open() if line.strip()]


def sign_test(differences):
    positives = sum(1 for value in differences if value > 1e-12)
    negatives = sum(1 for value in differences if value < -1e-12)
    n = positives + negatives
    if n == 0:
        return {"positives": positives, "negatives": negatives, "n": n, "p_two_sided": 1.0}
    k = min(positives, negatives)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"positives": positives, "negatives": negatives, "n": n, "p_two_sided": p}


def arm_stats(rows):
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    stats = {}
    for arm, subset in by_arm.items():
        by_seed = defaultdict(list)
        for row in subset:
            by_seed[row["seed"]].append(row)
        stats[arm] = {
            "n": len(subset),
            "seeds": len(by_seed),
            "solve_rate": sum(1 for row in subset if row["status"] == 1) / len(subset),
            "wrong_rate": sum(1 for row in subset if row["status"] == -1) / len(subset),
            "mean_pool": statistics.fmean(row["pool_size"] for row in subset),
            "unique_programs": len({row["program"] for row in subset if row["program"] is not None}),
            "ops": sum(row["ops"] for row in subset),
            "mean_ops_per_task": statistics.fmean(row["ops"] for row in subset),
            "cpu_s": sum(row["cpu_s"] for row in subset),
            "mean_search_depth": statistics.fmean(row.get("search_depth", 0) for row in subset),
            "cache_hits": sum(row.get("cache_hits", 0) for row in subset),
        }
    return stats


def seed_rates(rows, arm, key):
    by_seed = defaultdict(list)
    for row in rows:
        if row["arm"] == arm:
            by_seed[row["seed"]].append(row)
    return {
        seed: (sum(1 for row in subset if row["status"] == key) / len(subset) if subset else 0.0)
        for seed, subset in by_seed.items()
    }


def paired(rows, arm_a, arm_b, key):
    rates_a = seed_rates(rows, arm_a, key)
    rates_b = seed_rates(rows, arm_b, key)
    seeds = sorted(set(rates_a) & set(rates_b))
    differences = [rates_a[seed] - rates_b[seed] for seed in seeds]
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "metric": key,
        "mean_delta": statistics.fmean(differences) if differences else 0.0,
        "seeds": seeds,
        "per_seed": {str(seed): rates_a[seed] - rates_b[seed] for seed in seeds},
        "sign_test": sign_test(differences),
    }


def ops_ratio(rows, arm_a, arm_b):
    totals = defaultdict(int)
    for row in rows:
        totals[(row["seed"], row["arm"])] += row["ops"]
    seeds = sorted({seed for seed, _ in totals})
    ratios = [totals[(seed, arm_a)] / max(1, totals[(seed, arm_b)]) for seed in seeds]
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "mean_ratio": statistics.fmean(ratios),
        "ratios": {str(seed): ratio for seed, ratio in zip(seeds, ratios)},
    }


def main():
    rows = load_jsonl("rse3_rows.jsonl")
    summaries = load_jsonl("rse3_seed_summaries.jsonl")
    provenance = load_jsonl("rse3_provenance.jsonl")
    environment = json.loads((RAW / "rse3_environment.json").read_text())
    stats = arm_stats(rows)
    analysis = {
        "environment": environment,
        "counts": {
            "rows": len(rows),
            "summaries": len(summaries),
            "provenance": len(provenance),
        },
        "arms": stats,
        "hypotheses": {
            "H1_inverse_solve": paired(rows, "LC_G2_INVERSE", "LC_G0_BASE", 1),
            "H1_inverse_wrong": paired(rows, "LC_G2_INVERSE", "LC_G0_BASE", -1),
            "H2_cache_efficiency": ops_ratio(rows, "LC_G1_CACHE", "LC_G0_BASE"),
            "H2_cache_solve": paired(rows, "LC_G1_CACHE", "LC_G0_BASE", 1),
            "H3_logic_calibration": {
                "informative_pools": sum(item["logic_cal_informative"] for item in provenance),
                "multi_candidate_pools": sum(item["logic_cal_multi"] for item in provenance),
                "any_correct_pools": sum(item["logic_cal_any_correct"] for item in provenance),
                "records": sum(item["logic_cal_records"] for item in provenance),
                "mean_first_visible_accuracy": statistics.fmean(
                    item["logic_cv_first_accuracy"] for item in provenance
                ),
                "seeds_with_informative": sum(1 for item in provenance if item["logic_cal_informative"] > 0),
            },
            "H3_grid_calibration": {
                "informative_pools": sum(item["grid_cal_informative"] for item in provenance),
                "multi_candidate_pools": sum(item["grid_cal_multi"] for item in provenance),
                "any_correct_pools": sum(item["grid_cal_any_correct"] for item in provenance),
                "records": sum(item["grid_cal_records"] for item in provenance),
                "seeds_with_informative": sum(1 for item in provenance if item["grid_cal_informative"] > 0),
            },
            "H4_cv_meta_solve": paired(rows, "LC_G2_INVERSE_CVMETA", "LC_G2_INVERSE", 1),
            "H4_cv_meta_wrong": paired(rows, "LC_G2_INVERSE_CVMETA", "LC_G2_INVERSE", -1),
            "H4_random_control_solve": paired(rows, "LC_G2_INVERSE_RANDOM", "LC_G2_INVERSE_CVMETA", 1),
            "H5_grid_transfer_solve": paired(rows, "GD_G3_CVMETA", "GD_G0_FIRSTFIT", 1),
            "H5_grid_transfer_wrong": paired(rows, "GD_G3_CVMETA", "GD_G0_FIRSTFIT", -1),
            "H6_inheritance": {},
        },
    }
    h = analysis["hypotheses"]
    h1 = h["H1_inverse_solve"]
    h2 = h["H2_cache_efficiency"]
    h4 = h["H4_cv_meta_solve"]
    h4w = h["H4_cv_meta_wrong"]
    h5 = h["H5_grid_transfer_solve"]
    h5w = h["H5_grid_transfer_wrong"]
    criteria = {
        "H1": h1["mean_delta"] >= 0.10 and h1["sign_test"]["p_two_sided"] < 0.05 and h2["mean_ratio"] <= 1.00,
        "H2": h2["mean_ratio"] <= 0.90 and h["H2_cache_solve"]["mean_delta"] >= -0.02,
        "H3": h["H3_logic_calibration"]["seeds_with_informative"] >= 5
        and h["H3_logic_calibration"]["informative_pools"] >= 0.20 * h["H3_logic_calibration"]["multi_candidate_pools"],
        "H4": (h4["mean_delta"] >= 0.02 or h4w["mean_delta"] >= 0.03)
        and (h4["sign_test"]["p_two_sided"] < 0.05 or h4w["sign_test"]["p_two_sided"] < 0.05),
        "H5": h5["mean_delta"] >= -0.02
        and (h5["mean_delta"] > 0 or h5w["mean_delta"] > 0)
        and (h5["sign_test"]["p_two_sided"] < 0.05 or h5w["sign_test"]["p_two_sided"] < 0.05),
    }
    analysis["hypotheses"]["H6_inheritance"] = {
        "criteria": criteria,
        "promote": all(criteria[key] for key in ["H1", "H2", "H3", "H4", "H5"]),
        "verdict": "INHERIT" if all(criteria[key] for key in ["H1", "H2", "H3", "H4", "H5"]) else "NO_INHERITANCE",
    }
    (RAW / "rse3_analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True))
    print(json.dumps({
        "arms": {name: {"solve": round(value["solve_rate"], 4), "wrong": round(value["wrong_rate"], 4), "ops": value["ops"]} for name, value in stats.items()},
        "criteria": criteria,
        "verdict": analysis["hypotheses"]["H6_inheritance"]["verdict"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
