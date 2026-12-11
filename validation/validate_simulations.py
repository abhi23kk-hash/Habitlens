"""Run deterministic synthetic operating-characteristic checks for HabitLens.

These simulations are software validation only. They are not real-user,
clinical, or independent external validation.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine


def rate_summary(successes, trials):
    rate = successes / trials
    z = 1.96
    denominator = 1 + z**2 / trials
    center = (rate + z**2 / (2 * trials)) / denominator
    margin = (
        z
        * np.sqrt(rate * (1 - rate) / trials + z**2 / (4 * trials**2))
        / denominator
    )
    return {
        "successes": int(successes),
        "trials": int(trials),
        "rate": round(float(rate), 4),
        "wilson_95_interval": [
            round(float(max(0.0, center - margin)), 4),
            round(float(min(1.0, center + margin)), 4),
        ],
    }


def ar1_series(rng, length, coefficient):
    values = np.empty(length, dtype=float)
    values[0] = rng.normal()
    innovations = rng.normal(size=length - 1)
    for index in range(1, length):
        values[index] = coefficient * values[index - 1] + innovations[index - 1]
    return values


def simulate_personal_series(rng, length, mood_effects, anxiety_effects=None):
    factors = {
        factor: ar1_series(rng, length, 0.35)
        for factor in engine.FK
    }
    mood_effects = np.asarray(mood_effects, dtype=float)
    anxiety_effects = (
        np.asarray(anxiety_effects, dtype=float)
        if anxiety_effects is not None
        else mood_effects * 0.5
    )
    mood = np.zeros(length, dtype=float)
    anxiety = np.zeros(length, dtype=float)
    for index in range(1, length):
        previous_factors = np.array(
            [factors[factor][index - 1] for factor in engine.FK]
        )
        mood[index] = (
            0.25 * mood[index - 1]
            + float(previous_factors @ mood_effects)
            + rng.normal()
        )
        anxiety[index] = (
            0.2 * anxiety[index - 1]
            + float(previous_factors @ anxiety_effects)
            + rng.normal()
        )
    return pd.DataFrame({**factors, "mood": mood, "anx": anxiety})


def permutation_operating_characteristics(rng, trials, reshuffles):
    results = {}
    scenarios = (
        ("iid_null", 42, 0.0, False, 0.0),
        ("serial_null", 42, 0.0, True, 0.0),
        ("carryover_only_0_6_42_days", 42, 0.0, False, 0.6),
        ("iid_effect_0_6_42_days", 42, 0.6, False, 0.0),
        ("iid_effect_0_6_56_days", 56, 0.6, False, 0.0),
        ("iid_effect_0_6_70_days", 70, 0.6, False, 0.0),
    )
    days_by_scenario = {}
    for name, days, effect, serial, carryover in scenarios:
        significant = 0
        for trial in range(trials):
            trial_seed = int(rng.integers(0, 2**31 - 1))
            trial_rng = np.random.default_rng(trial_seed)
            labels = np.asarray(
                engine.experiment_schedule(days, trial_seed + 1),
                dtype=int,
            )
            noise = (
                ar1_series(trial_rng, days, 0.6)
                if serial
                else trial_rng.normal(size=days)
            )
            previous_assignment = np.r_[0, labels[:-1]]
            outcome = noise + effect * labels + carryover * previous_assignment
            test = engine.permutation_test(
                labels,
                outcome,
                B=reshuffles,
                seed=trial_seed + 2,
            )
            if test["status"] != "ok":
                raise RuntimeError(f"Permutation simulation failed: {test}")
            significant += test["p_value"] < 0.05
        results[name] = rate_summary(significant, trials)
        days_by_scenario[name] = days
    results["alpha"] = 0.05
    results["reshuffles_per_trial"] = reshuffles
    results["effect_scenario"] = (
        "0.6 outcome units (0.6 residual standard deviations), "
        "independent Gaussian noise, no missingness or carryover"
    )
    results["carryover_sensitivity_scenario"] = (
        "No same-day effect; the outcome receives a 0.6-unit effect from the "
        "previous day's ON assignment; this is a stress test of the unadjusted "
        "same-day permutation comparison, not a valid carryover estimator."
    )
    results["days_by_scenario"] = days_by_scenario
    return results


def benjamini_hochberg_null_rate(rng, trials, hypotheses=20, q=0.10):
    rejections = 0
    for _ in range(trials):
        result = engine.benjamini_hochberg(
            rng.uniform(size=hypotheses).tolist(),
            q=q,
        )
        rejections += any(result["flags"])
    return {
        "target_q": q,
        "hypotheses_per_trial": hypotheses,
        **rate_summary(rejections, trials),
    }


def posterior_interval_coverage(rng, trials, days):
    coefficients = np.array([0.24, -0.18, 0.15, -0.12, 0.10, -0.08])
    prior = (
        np.zeros(len(engine.FK) + 1),
        np.full(len(engine.FK) + 1, 1_000_000.0),
    )
    covered = {factor: 0 for factor in engine.FK}
    for _ in range(trials):
        frame = simulate_personal_series(rng, days, coefficients)
        estimates = engine.effects(frame, "mood", prior)
        for index, factor in enumerate(engine.FK):
            truth = 2 * coefficients[index] * engine.UNIT[factor]
            covered[factor] += (
                estimates[factor]["lo"] <= truth <= estimates[factor]["hi"]
            )
    return {
        "nominal_interval_level": 0.95,
        "days_per_series": days,
        "series": trials,
        "effect_scale": "HabitLens displayed outcome scale and factor units",
        "coverage_by_factor": {
            factor: rate_summary(covered[factor], trials)
            for factor in engine.FK
        },
        "interpretation": (
            "Coverage is conditional on this correctly specified Gaussian "
            "simulation and weak prior; it is not real-user calibration."
        ),
    }


def pcmci_recovery(rng, trials, days):
    detected = 0
    false_edges = 0
    selected_edges = 0
    total_null_edges = 0
    for _ in range(trials):
        frame = simulate_personal_series(
            rng,
            days,
            np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0]),
            np.zeros(len(engine.FK)),
        )
        edges = engine.pcmci_edges(frame, tau_max=2)
        target_edges = [
            edge
            for edge in edges
            if (
                edge["source"] == "sleep"
                and edge["target"] == "mood"
                and edge["lag"] == 1
            )
        ]
        detected += bool(target_edges)
        selected_edges += len(edges)
        false_edges += len(edges) - len(target_edges)
        total_null_edges += 2 * len(engine.COLS) * (len(engine.COLS) - 1) - 1
    return {
        "known_edges": ["sleep -> mood at lag 1"],
        "multiple_testing": {
            "method": "Benjamini-Yekutieli",
            "q": engine.PCMCI_FDR_Q,
        },
        "series": trials,
        "days_per_series": days,
        "target_edge_detection": rate_summary(detected, trials),
        "selected_false_edges": int(false_edges),
        "selected_edges": int(selected_edges),
        "false_discovery_fraction": round(
            false_edges / selected_edges,
            4,
        )
        if selected_edges
        else None,
        "tested_null_edges": int(total_null_edges),
        "null_edge_selection_rate": round(
            false_edges / total_null_edges,
            4,
        ),
        "interpretation": (
            "A small controlled graph-recovery check, not a general PCMCI "
            "false-discovery guarantee."
        ),
    }


def block_bootstrap_coverage(rng, trials, days, refits):
    coefficient = 0.24
    coefficients = np.array([coefficient, -0.18, 0.15, -0.12, 0.10, -0.08])
    prior = (
        np.zeros(len(engine.FK) + 1),
        np.full(len(engine.FK) + 1, 1_000_000.0),
    )
    covered = {block: 0 for block in (3, 5, 7)}
    valid = {block: 0 for block in (3, 5, 7)}
    truth = 2 * coefficient * engine.UNIT["sleep"]
    for trial in range(trials):
        frame = simulate_personal_series(rng, days, coefficients)
        for block in covered:
            result = engine.block_bootstrap_effect(
                frame,
                "mood",
                "sleep",
                prior,
                block=block,
                B=refits,
                seed=trial + 1,
            )
            if result["status"] != "ok":
                continue
            valid[block] += 1
            covered[block] += result["lo"] <= truth <= result["hi"]
    return {
        "nominal_interval_level": 0.95,
        "series": trials,
        "days_per_series": days,
        "refits_per_interval": refits,
        "known_sleep_effect": truth,
        "coverage_by_block_length": {
            str(block): rate_summary(covered[block], valid[block])
            if valid[block]
            else {"successes": 0, "trials": 0, "rate": None}
            for block in covered
        },
        "interpretation": (
            "Synthetic interval coverage is a diagnostic only; empirical "
            "coverage on real longitudinal data remains unvalidated."
        ),
    }


def run_validation(seed, trials, days, reshuffles, pcmci_trials, bootstrap_refits):
    rng = np.random.default_rng(seed)
    return {
        "label": "SYNTHETIC SIMULATION ONLY - NOT REAL-USER OR CLINICAL VALIDATION",
        "seed": seed,
        "software_validation": True,
        "real_user_data_used": False,
        "permutation_test": permutation_operating_characteristics(
            rng,
            trials,
            reshuffles,
        ),
        "benjamini_hochberg_global_null": benjamini_hochberg_null_rate(
            rng,
            trials * 10,
        ),
        "analytical_interval_coverage": posterior_interval_coverage(
            rng,
            trials,
            days,
        ),
        "pcmci_controlled_graph": pcmci_recovery(
            rng,
            pcmci_trials,
            max(days, 120),
        ),
        "block_bootstrap_interval_coverage": block_bootstrap_coverage(
            rng,
            max(20, trials // 4),
            max(days, 90),
            bootstrap_refits,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--reshuffles", type=int, default=400)
    parser.add_argument("--pcmci-trials", type=int, default=30)
    parser.add_argument("--bootstrap-refits", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trials < 20 or args.days < engine.MIN_DAYS:
        parser.error("--trials must be >= 20 and --days must be >= 21")
    if args.reshuffles < 1 or args.pcmci_trials < 1 or args.bootstrap_refits < 10:
        parser.error("reshuffles/PCMCI trials must be >= 1 and bootstrap refits >= 10")

    results = run_validation(
        args.seed,
        args.trials,
        args.days,
        args.reshuffles,
        args.pcmci_trials,
        args.bootstrap_refits,
    )
    rendered = json.dumps(results, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote synthetic validation results to {args.output}")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
