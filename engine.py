"""BETTER HEALTH engine: hierarchical Bayesian lagged model (mood or anxiety) + PCMCI + lag correlations."""
import numpy as np, pandas as pd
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
    z = zs(df[COLS]).fillna(999)
    d = pp.DataFrame(z.values, var_names=COLS, missing_flag=999)
    r = PCMCI(dataframe=d, cond_ind_test=ParCorr(), verbosity=0).run_pcmci(tau_min=1, tau_max=tau_max, pc_alpha=.2, alpha_level=.05)
    p, v = r["p_matrix"], r["val_matrix"]
    return [dict(source=COLS[i], target=COLS[j], lag=t, strength=round(float(v[i, j, t]), 2))
            for j in range(len(COLS)) for i in range(len(COLS)) for t in range(1, tau_max + 1) if p[i, j, t] < .05 and i != j]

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
