"""BETTER HEALTH engine: hierarchical Bayesian lagged model (mood or anxiety) + PCMCI + lag correlations."""
import numpy as np, pandas as pd
from scipy.stats import t as student_t
from numpy.random import default_rng
from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr
from better_health_model import make_user, POP_TRUE, ols
FK = ["sleep", "stress", "act", "screen", "soc", "caf"]
COLS = ["stress", "sleep", "act", "soc", "screen", "caf", "mood", "anx"]
UNIT = {"sleep": 1, "stress": 1, "act": 30, "screen": 1, "soc": 1, "caf": 1}   # display unit sizes
NAME = {"sleep": "sleep", "stress": "stress", "act": "physical activity", "screen": "screen time", "soc": "social contact", "caf": "caffeine"}
PER = {"sleep": "+1 hr", "stress": "+1 level", "act": "+30 min", "screen": "+1 hr", "soc": "+1", "caf": "+1 cup"}
Z95 = 1.96; MIN_DAYS = 21; PCMCI_FDR_Q = 0.10

def zs(df): return (df - df.mean()) / df.std().replace(0, 1)

def synth_user(rng, T):
    eff = {k: POP_TRUE[k] + .15 * rng.normal() for k in POP_TRUE}
    df = make_user(rng, T, eff).rename(columns={"activity": "act", "social": "soc", "caffeine": "caf"})
    df["anx"] = -.5 * df["mood"] + .35 * df["stress"] + .5 * rng.normal(size=len(df))
    return df

def design(z, out):
    X = pd.concat([z[FK].shift(1), z[out].shift(1).rename("y_lag")], axis=1)
    d = pd.concat([X, z[out]], axis=1).dropna()
    return d.iloc[:, :-1], d[out]

def fit_prior(out, n=40, T=90, seed=1):
    rng = default_rng(seed); B, SE = [], []
    for _ in range(n):
        X, y = design(zs(synth_user(rng, T)[COLS]), out); b, se, _ = ols(X, y); B.append(b[1:]); SE.append(se[1:])
    B, SE = np.array(B), np.array(SE)
    return B.mean(0), np.maximum(B.var(0) - (SE ** 2).mean(0), 1e-3)

def effects(df, out, prior):
    """df: raw units, daily index, columns COLS. Returns per-factor effects on the 10-point scale (1-5 scores x2)."""
    z = zs(df[COLS]); X, y = design(z, out)
    A = np.column_stack([np.ones(len(X)), X.values]); _, _, s2 = ols(X, y)
    P0 = np.diag(np.r_[1e-6, 1 / prior[1]]); cov = np.linalg.inv(A.T @ A / s2 + P0)
    m = (cov @ (A.T @ y.values / s2 + P0 @ np.r_[0, prior[0]]))[1:]; sd = np.sqrt(np.diag(cov))[1:]
    out_d = {}
    for j, k in enumerate(FK):
        factor_sd = df[k].std()
        sc = df[out].std() / factor_sd * 2 if factor_sd and np.isfinite(factor_sd) else 0
        raw, se, u = m[j] * sc, sd[j] * sc, UNIT[k]
        out_d[k] = dict(raw=float(raw), se=float(se), b=float(raw * u), lo=float((raw - Z95 * se) * u), hi=float((raw + Z95 * se) * u))
    return out_d

def lag_corr(df, out, k, L):
    a, b = df[k].iloc[:len(df) - L].values, df[out].iloc[L:].values
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() <= 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return None
    return float(np.corrcoef(a[ok], b[ok])[0, 1])

def pcmci_edges(df, tau_max=2):
    """Return lagged edges passing dependence-robust FDR correction."""
    complete = df[COLS].dropna()
    if len(complete) < MIN_DAYS:
        return []
    for column in complete.columns:
        if complete[column].std() == 0 or not np.isfinite(complete[column].std()):
            return []
    z = zs(df[COLS]).fillna(999)
    d = pp.DataFrame(z.values, var_names=COLS, missing_flag=999)
    r = PCMCI(dataframe=d, cond_ind_test=ParCorr(), verbosity=0).run_pcmci(tau_min=1, tau_max=tau_max, pc_alpha=.2, alpha_level=.05)
    p, v = r["p_matrix"], r["val_matrix"]
    hypotheses = [
        (i, j, t, float(p[i, j, t]))
        for j in range(len(COLS))
        for i in range(len(COLS))
        for t in range(1, tau_max + 1)
        if i != j
    ]
    selected = benjamini_yekutieli(
        [hypothesis[3] for hypothesis in hypotheses],
        q=PCMCI_FDR_Q,
    )
    return [
        dict(
            source=COLS[i],
            target=COLS[j],
            lag=t,
            strength=round(float(v[i, j, t]), 2),
        )
        for index, (i, j, t, _) in enumerate(hypotheses)
        if selected["flags"][index]
    ]

def pcmci_diagnostics(df, tau_max=2):
    """Return data-suitability diagnostics before interpreting PCMCI edges."""
    if not isinstance(df, pd.DataFrame) or not set(COLS).issubset(df.columns):
        return {
            "status": "insufficient_data",
            "complete_rows": 0,
            "minimum_complete_rows": MIN_DAYS,
            "missing_fraction": None,
            "constant_columns": list(COLS),
            "tau_max": int(tau_max),
            "edge_count": 0,
            "multiple_testing": {
                "method": "Benjamini-Yekutieli",
                "q": PCMCI_FDR_Q,
                "family": "all directed non-self edges across tested lags",
            },
        }

    complete = df[COLS].dropna()
    missing_fraction = float(df[COLS].isna().mean().mean())
    constant_columns = [
        column
        for column in COLS
        if not np.isfinite(df[column].std()) or df[column].std() == 0
    ]
    eligible = len(complete) >= MIN_DAYS and not constant_columns
    edges = pcmci_edges(df, tau_max=tau_max) if eligible else []
    return {
        "status": "eligible" if eligible else "insufficient_data",
        "complete_rows": int(len(complete)),
        "minimum_complete_rows": MIN_DAYS,
        "missing_fraction": round(missing_fraction, 4),
        "constant_columns": constant_columns,
        "tau_max": int(tau_max),
        "edge_count": int(len(edges)),
        "multiple_testing": {
            "method": "Benjamini-Yekutieli",
            "q": PCMCI_FDR_Q,
            "family": "all directed non-self edges across tested lags",
        },
        "interpretation": (
            "Exploratory conditional lagged associations only; no causal conclusion."
        ),
    }

def block_bootstrap_effect(df, out, factor, prior, block=5, B=500, seed=42):
    if not isinstance(df, pd.DataFrame) or not set(COLS).issubset(df.columns):
        return {
            "status": "insufficient_data",
            "factor": factor,
            "days": 0,
            "block": block,
            "refits": B,
        }
    n = int(df.dropna(subset=COLS).shape[0])
    if n < MIN_DAYS or n < block:
        return {
            "status": "insufficient_data",
            "factor": factor,
            "days": n,
            "block": block,
            "refits": B,
        }

    complete = df[COLS].dropna().reset_index(drop=True)
    n = len(complete)
    rng = default_rng(seed)
    estimates = []
    for _ in range(B):
        indices = []
        while len(indices) < n:
            start = int(rng.integers(0, max(n - block + 1, 1)))
            for offset in range(block):
                if len(indices) >= n:
                    break
                indices.append(start + offset)
        sample = complete.iloc[indices].reset_index(drop=True)
        refit = effects(sample, out, prior)
        estimate = refit.get(factor)
        if estimate is not None and np.isfinite(estimate["raw"]):
            estimates.append(float(estimate["b"]))

    if len(estimates) < 10:
        return {
            "status": "insufficient_resamples",
            "factor": factor,
            "days": n,
            "block": block,
            "refits": B,
            "valid_refits": len(estimates),
        }

    estimates = np.asarray(estimates)
    lo, hi = np.percentile(estimates, [2.5, 97.5])
    se = float(np.std(estimates, ddof=1))
    model_columns = len(FK) + 2
    df_value = int(np.floor(n / block)) - model_columns
    original = effects(complete, out, prior)[factor]["b"]
    p_value = None
    t_statistic = None
    if se > 0 and df_value > 0 and np.isfinite(original):
        t_statistic = float(original / se)
        p_value = float(2 * student_t.sf(abs(t_statistic), df=df_value))

    return {
        "status": "ok",
        "factor": factor,
        "estimate_raw": float(original),
        "estimate_scaled": float(original),
        "lo": float(lo),
        "hi": float(hi),
        "bootstrap_se": float(se),
        "t_statistic": t_statistic,
        "df": df_value,
        "p_value": p_value,
        "block": block,
        "refits": B,
        "valid_refits": len(estimates),
        "seed": seed,
        "inference_limit": (
            "Descriptive block-bootstrap sensitivity estimate for the existing "
            "covariance-approximation model; not a validated posterior interval."
        ),
    }

def block_bootstrap_sensitivity(df, out, factor, prior, blocks=(3, 5, 7), B=100, seed=42):
    """Compare block-bootstrap intervals across plausible block lengths."""
    results = []
    for block in blocks:
        results.append(
            block_bootstrap_effect(
                df,
                out,
                factor,
                prior,
                block=int(block),
                B=int(B),
                seed=int(seed),
            )
        )
    successful = [result for result in results if result.get("status") == "ok"]
    interval_midpoints = [
        (float(result["lo"]) + float(result["hi"])) / 2.0
        for result in successful
    ]
    midpoint_range = (
        round(float(max(interval_midpoints) - min(interval_midpoints)), 6)
        if len(interval_midpoints) >= 2
        else None
    )
    return {
        "status": "ok" if successful else "insufficient_data",
        "factor": factor,
        "blocks": list(blocks),
        "refits_per_block": int(B),
        "seed": int(seed),
        "results": results,
        "midpoint_range": midpoint_range,
    }

def benjamini_hochberg(p_values, q=0.10):
    m = len(p_values)
    if m == 0:
        return {
            "q": q,
            "hypotheses": 0,
            "flags": [],
            "adjusted_p_values": [],
            "largest_qualifying_rank": None,
        }
    if not 0 < q < 1:
        raise ValueError("q must be between 0 and 1")

    valid = [
        (index, float(value))
        for index, value in enumerate(p_values)
        if value is not None and np.isfinite(value) and 0 <= float(value) <= 1
    ]
    if not valid:
        return {
            "q": q,
            "hypotheses": m,
            "flags": [False] * m,
            "adjusted_p_values": [None] * m,
            "largest_qualifying_rank": None,
            "invalid_p_value_count": m,
        }

    ordered = sorted(valid, key=lambda item: item[1])
    largest = None
    adjusted = [None] * m
    for rank, (original_index, p_value) in enumerate(ordered, start=1):
        if p_value <= q * rank / m:
            largest = rank

    raw_adjusted = [0.0] * len(valid)
    running = 1.0
    for position in range(len(ordered) - 1, -1, -1):
        original_index, p_value = ordered[position]
        rank = position + 1
        running = min(running, p_value * m / rank)
        raw_adjusted[position] = running
        adjusted[original_index] = float(running)

    flags = [False] * m
    if largest is not None:
        qualifying = {ordered[position][0] for position in range(largest)}
        for original_index in qualifying:
            flags[original_index] = True

    invalid_count = m - len(valid)
    return {
        "q": q,
        "hypotheses": m,
        "flags": flags,
        "adjusted_p_values": adjusted,
        "largest_qualifying_rank": largest,
        "invalid_p_value_count": invalid_count,
    }


def benjamini_yekutieli(p_values, q=0.10):
    """Apply FDR control that remains valid under arbitrary test dependence."""
    if not 0 < q < 1:
        raise ValueError("q must be between 0 and 1")
    hypotheses = len(p_values)
    correction_factor = sum(
        1 / rank for rank in range(1, hypotheses + 1)
    ) or 1.0
    result = benjamini_hochberg(
        p_values,
        q=q / correction_factor,
    )
    result["q"] = q
    result["dependence_correction"] = float(correction_factor)
    return result


def label(e, k, out, edges, experiment_ok=False):
    excl = e["lo"] > 0 or e["hi"] < 0
    fwd = any(x["source"] == k and x["target"] == out for x in edges)
    rev = any(x["source"] == out and x["target"] == k for x in edges)
    lab = "Uncertain" if not excl else ("Temporal association" if fwd else "Associated")
    if experiment_ok and lab != "Uncertain": lab = "Experiment-supported"
    return lab, rev

def sentence(k, out, e):
    w = "mood" if out == "mood" else "anxiety"
    if e["lo"] > 0 or e["hi"] < 0:
        return f"{PER[k]} {NAME[k]} is linked with {e['b']:+.2f} next-day {w} (95% range {e['lo']:+.2f} to {e['hi']:+.2f}, out of 10)."
    return f"No clear link between {NAME[k]} and next-day {w} yet (95% range {e['lo']:+.2f} to {e['hi']:+.2f})."

def personal_diagnostics(df, out):
    complete = df[COLS].dropna()
    missing_fraction = float(df[COLS].isna().mean().mean())
    outcome_sd = float(df[out].std()) if len(df) else 0.0
    factor_variation = {
        k: bool(np.isfinite(df[k].std()) and df[k].std() > 0)
        for k in FK
    }
    return {
        "method": "analytical_normal_empirical_bayes_posterior",
        "days_requested": int(len(df)),
        "complete_rows": int(len(complete)),
        "minimum_complete_rows": MIN_DAYS,
        "sufficient_data": int(len(complete)) >= MIN_DAYS,
        "missing_fraction": round(missing_fraction, 4),
        "outcome_variation": bool(np.isfinite(outcome_sd) and outcome_sd > 0),
        "factor_variation": factor_variation,
        "posterior_diagnostics": (
            "Analytical Normal posterior diagnostics are available for interval width "
            "and prior sensitivity; Markov-chain convergence diagnostics are not applicable."
        ),
        "pcmci_status": (
            "eligible" if int(len(complete)) >= MIN_DAYS else "insufficient_data"
        ),
        "causal_claim": "Observational associations only; no causal conclusion.",
    }

def prior_sensitivity(df, out, prior):
    """Compare an empirical-Bayes posterior under tighter and wider population priors."""
    if not isinstance(df, pd.DataFrame) or len(df.dropna(subset=COLS)) < MIN_DAYS:
        return {
            "status": "insufficient_data",
            "multipliers": [],
            "maximum_interval_shift": None,
        }

    mu, tau2 = prior
    tau2 = np.asarray(tau2, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if len(mu) < len(FK) or len(tau2) < len(FK):
        raise ValueError("Prior must include at least the six personal factors")

    multipliers = [0.25, 1.0, 4.0]
    estimates = {}
    for multiplier in multipliers:
        varied_tau2 = tau2.copy()
        varied_tau2[:len(FK)] = np.maximum(
            varied_tau2[:len(FK)] * multiplier,
            1e-6,
        )
        varied = (mu, varied_tau2)
        fitted = effects(df, out, varied)
        estimates[str(multiplier)] = {
            factor: {
                "b": round(float(fitted[factor]["b"]), 6),
                "lo": round(float(fitted[factor]["lo"]), 6),
                "hi": round(float(fitted[factor]["hi"]), 6),
            }
            for factor in FK
        }

    maximum_shift = 0.0
    baseline = estimates["1.0"]
    for multiplier in ("0.25", "4.0"):
        for factor in FK:
            baseline_mid = (baseline[factor]["lo"] + baseline[factor]["hi"]) / 2.0
            varied_mid = (
                estimates[multiplier][factor]["lo"]
                + estimates[multiplier][factor]["hi"]
            ) / 2.0
            maximum_shift = max(maximum_shift, abs(varied_mid - baseline_mid))

    return {
        "status": "ok",
        "multipliers": multipliers,
        "baseline_multiplier": 1.0,
        "estimates": estimates,
        "maximum_interval_midpoint_shift": round(float(maximum_shift), 6),
    }

def longitudinal_posterior_diagnostics(df, out, prior):
    """Report sufficient-data and interval diagnostics for repeated personal observations."""
    complete = (
        df.dropna(subset=COLS).reset_index(drop=True)
        if isinstance(df, pd.DataFrame)
        else pd.DataFrame()
    )
    if len(complete) < MIN_DAYS:
        return {
            "status": "insufficient_data",
            "complete_rows": int(len(complete)),
            "minimum_complete_rows": MIN_DAYS,
            "credible_interval_widths": {},
            "prior_sensitivity": prior_sensitivity(complete, out, prior),
        }

    fitted = effects(complete, out, prior)
    widths = {
        factor: round(float(values["hi"] - values["lo"]), 6)
        for factor, values in fitted.items()
    }
    return {
        "status": "ok",
        "complete_rows": int(len(complete)),
        "minimum_complete_rows": MIN_DAYS,
        "credible_interval_widths": widths,
        "mean_credible_interval_width": round(
            float(np.mean(list(widths.values()))) if widths else 0.0,
            6,
        ),
        "prior_sensitivity": prior_sensitivity(complete, out, prior),
        "convergence": "not_applicable_analytical_normal_posterior",
    }

def experiment_schedule(days, seed):
    if not isinstance(days, int) or days < 1:
        raise ValueError("days must be a positive integer")
    rng = default_rng(seed)
    on_count = days // 2
    schedule = [1] * on_count + [0] * (days - on_count)
    for i in range(days - 1, 0, -1):
        j = int(rng.integers(0, i + 1))
        schedule[i], schedule[j] = schedule[j], schedule[i]
    return schedule

def detectable_effect(outcome, days):
    values = np.asarray(outcome, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2 or days < 1:
        return None
    sd = float(np.std(values, ddof=1))
    if not np.isfinite(sd):
        return None
    return float(2.8 * sd * np.sqrt(4 / days))

def permutation_test(on_off, outcome, B=400, seed=1):
    labels = np.asarray(on_off)
    values = np.asarray(outcome, dtype=float)
    if labels.ndim != 1 or values.ndim != 1 or len(labels) != len(values) or len(labels) < 2:
        return {"status": "insufficient_data", "p_value": None, "estimated_difference": None}
    if not np.isin(labels, (0, 1)).all():
        return {"status": "invalid_assignment", "p_value": None, "estimated_difference": None}
    if not isinstance(B, int) or B < 1:
        raise ValueError("B must be a positive integer")

    labels = labels.astype(int)
    valid = np.isfinite(values)
    observed_labels = labels[valid]
    observed_values = values[valid]
    on_values = observed_values[observed_labels == 1]
    off_values = observed_values[observed_labels == 0]
    if len(on_values) < 2 or len(off_values) < 2:
        return {"status": "insufficient_data", "p_value": None, "estimated_difference": None}

    observed = float(on_values.mean() - off_values.mean())
    rng = default_rng(seed)
    extreme = 0
    for _ in range(B):
        permuted_labels = rng.permutation(labels)[valid]
        permuted_diff = float(
            observed_values[permuted_labels == 1].mean()
            - observed_values[permuted_labels == 0].mean()
        )
        if abs(permuted_diff) >= abs(observed) - 1e-12:
            extreme += 1
    return {
        "status": "ok",
        "estimated_difference": observed,
        "p_value": float((extreme + 1) / (B + 1)),
        "reshuffles": B,
        "seed": seed,
        "permutation_scheme": "fixed_count_full_schedule",
        "schedule_length": int(len(labels)),
        "schedule_on_count": int(labels.sum()),
        "valid_observations": int(len(observed_values)),
        "on_observations": int(len(on_values)),
        "off_observations": int(len(off_values)),
    }

def experiment_diagnostics(labels, outcomes, adherence=None, start_day=None):
    """Describe balance and interpretation risks for a personal ON/OFF experiment."""
    labels = np.asarray(labels)
    outcomes = np.asarray(outcomes, dtype=float)
    if labels.ndim != 1 or outcomes.ndim != 1 or len(labels) != len(outcomes):
        return {
            "status": "invalid",
            "allocation_balance": None,
            "missing_fraction": None,
            "carryover_risk": "unknown",
        }

    valid = np.isfinite(outcomes)
    on_count = int(np.sum(labels == 1))
    off_count = int(np.sum(labels == 0))
    missing_fraction = float(1.0 - valid.mean()) if len(valid) else 1.0
    longest_run = 0
    current_run = 0
    previous = None
    alternations = 0
    for label in labels:
        if previous is None or label != previous:
            alternations += 1
            current_run = 1
        else:
            current_run += 1
        longest_run = max(longest_run, current_run)
        previous = label

    adherence_values = []
    if isinstance(adherence, dict):
        adherence_values = [bool(value) for value in adherence.values()]
    adherence_percent = (
        round(100 * sum(adherence_values) / len(adherence_values), 1)
        if adherence_values
        else None
    )
    carryover_risk = (
        "high" if longest_run >= max(3, len(labels) // 4)
        else "low"
    )
    return {
        "status": "ok",
        "allocation_balance": {
            "on": on_count,
            "off": off_count,
            "difference": abs(on_count - off_count),
        },
        "valid_observations": int(valid.sum()),
        "missing_observations": int(len(labels) - valid.sum()),
        "missing_fraction": round(missing_fraction, 4),
        "adherence_percent": adherence_percent,
        "longest_condition_run": int(longest_run),
        "alternations": int(alternations),
        "carryover_risk": carryover_risk,
        "interpretation_limit": (
            "Carryover, concurrent changes, expectancy effects and missing outcomes "
            "may limit a personal experiment interpretation."
        ),
    }

def metric_grade(missing_fraction, source="subjective"):
    if missing_fraction > 0.30:
        return "C"
    if source == "objective":
        return "A"
    return "B"

def evidence_verdict(
    valid_days,
    interval_lo=None,
    interval_hi=None,
    bh_flag=False,
    experiment=None,
    metric_grade="B",
):
    if valid_days < MIN_DAYS:
        return "Too early to tell — keep logging."
    if (
        experiment
        and experiment.get("status") in ("ok", "completed")
        and experiment.get("p_value") is not None
        and experiment["p_value"] < 0.05
        and experiment.get("adherence_known", False)
        and experiment.get("adherence_percent", 0) >= 50
    ):
        return "Your experiment showed a possible difference — results remain uncertain."
    if metric_grade == "C":
        return "Possible pattern — try a clearer measure."
    if bh_flag:
        return "Likely linked — worth a 6-week test."
    if (
        interval_lo is not None
        and interval_hi is not None
        and interval_lo <= 0 <= interval_hi
    ):
        return "No clear link yet — could be chance."
    return "Possible pattern — not strong enough to call."
