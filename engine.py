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
Z95 = 1.96; MIN_DAYS = 21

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
    return [dict(source=COLS[i], target=COLS[j], lag=t, strength=round(float(v[i, j, t]), 2))
            for j in range(len(COLS)) for i in range(len(COLS)) for t in range(1, tau_max + 1) if p[i, j, t] < .05 and i != j]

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
        "method": "empirical_bayes_covariance_approximation",
        "days_requested": int(len(df)),
        "complete_rows": int(len(complete)),
        "minimum_complete_rows": MIN_DAYS,
        "sufficient_data": int(len(complete)) >= MIN_DAYS,
        "missing_fraction": round(missing_fraction, 4),
        "outcome_variation": bool(np.isfinite(outcome_sd) and outcome_sd > 0),
        "factor_variation": factor_variation,
        "posterior_diagnostics": "NOT AVAILABLE: implementation is covariance approximation, not sampled posterior",
        "pcmci_status": (
            "eligible" if int(len(complete)) >= MIN_DAYS else "insufficient_data"
        ),
        "causal_claim": "Observational associations only; no causal conclusion.",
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
    labels = np.asarray(on_off, dtype=int)
    values = np.asarray(outcome, dtype=float)
    if len(labels) != len(values) or len(labels) < 2:
        return {"status": "insufficient_data", "p_value": None, "estimated_difference": None}

    valid = np.isfinite(values)
    labels = labels[valid]
    values = values[valid]
    on_values = values[labels == 1]
    off_values = values[labels == 0]
    if len(on_values) < 2 or len(off_values) < 2:
        return {"status": "insufficient_data", "p_value": None, "estimated_difference": None}

    observed = float(on_values.mean() - off_values.mean())
    rng = default_rng(seed)
    extreme = 0
    permuted_labels = labels.copy()
    for _ in range(B):
        rng.shuffle(permuted_labels)
        permuted_diff = float(
            values[permuted_labels == 1].mean()
            - values[permuted_labels == 0].mean()
        )
        if abs(permuted_diff) >= abs(observed) - 1e-12:
            extreme += 1
    return {
        "status": "ok",
        "estimated_difference": observed,
        "p_value": float((extreme + 1) / (B + 1)),
        "reshuffles": B,
        "seed": seed,
        "valid_observations": int(len(values)),
        "on_observations": int(len(on_values)),
        "off_observations": int(len(off_values)),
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
        and experiment.get("status") == "ok"
        and experiment.get("p_value") is not None
        and experiment["p_value"] < 0.05
        and experiment.get("adherence_known", False)
        and experiment.get("adherence_percent", 0) >= 50
    ):
        return "Tested in your own experiment — this habit made a difference for you."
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
