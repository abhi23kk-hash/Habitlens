"""BETTER HEALTH - basic model: synthetic DAG data + hierarchical Bayesian lagged regression.
Run: python better_health_model.py   (needs numpy, pandas)"""
import json, numpy as np, pandas as pd
from numpy.random import default_rng

EXP = ["sleep", "activity", "social", "screen", "caffeine"]
POP_TRUE = {"sleep": .45, "activity": .25, "social": .30, "screen": -.20, "caffeine": -.05}
Z90 = 1.645

# ---------- 1. Synthetic generator (known causal graph) ----------
def make_user(rng, T, eff, burn=30):
    n = T + burn
    z = lambda: np.zeros(n)
    w, st, sl, ac, so, sc, ca, mood = (z() for _ in range(8))
    for t in range(1, n):
        w[t]  = .8*w[t-1] + .6*rng.normal()                 # workload -> stress
        st[t] = .7*w[t] + .5*rng.normal()
        sl[t] = -.4*st[t] + .2*mood[t-1] + .7*rng.normal()  # stress->sleep, mood->sleep (reverse)
        ac[t] = -.2*st[t] + .15*mood[t-1] + .9*rng.normal()
        so[t] = -.1*st[t] + .10*mood[t-1] + .9*rng.normal()
        sc[t] = .3*st[t] + .9*rng.normal()
        ca[t] = .3*st[t] + .9*rng.normal()
        prev = dict(sleep=sl[t-1], activity=ac[t-1], social=so[t-1], screen=sc[t-1], caffeine=ca[t-1])
        mood[t] = .3*mood[t-1] + sum(eff[k]*prev[k] for k in EXP) - .5*st[t] + .7*rng.normal()
    df = pd.DataFrame(dict(workload=w, stress=st, sleep=sl, activity=ac, social=so,
                           screen=sc, caffeine=ca, mood=mood))
    return df.iloc[burn:].reset_index(drop=True)

def make_population(rng, n_users, T):
    users = []
    for _ in range(n_users):
        eff = {k: POP_TRUE[k] + .15*rng.normal() for k in EXP}   # individual differences
        users.append((make_user(rng, T, eff), eff))
    return users

# ---------- 2. Design matrix (lagged, DAG-adjusted) ----------
def design(df, out="mood", adjust=True):
    X = df[EXP].shift(1).copy()                 # temporal order: yesterday -> today
    if adjust:
        X["stress"] = df["stress"]              # confounder (backdoor)
        X["mood_lag"] = df["mood"].shift(1)     # prior-day outcome
    d = pd.concat([X, df[out]], axis=1).dropna()
    return d.drop(columns=out), d[out]

def ols(X, y):
    A = np.column_stack([np.ones(len(X)), X.values])
    b, *_ = np.linalg.lstsq(A, y.values, rcond=None)
    r = y.values - A @ b
    s2 = r @ r / max(len(y) - A.shape[1], 1)
    cov = s2 * np.linalg.pinv(A.T @ A)
    return b, np.sqrt(np.maximum(np.diag(cov), 0)), s2

# ---------- 3. Population prior (empirical Bayes) ----------
def fit_prior(train, adjust=True):
    B, SE = [], []
    for df, _ in train:
        X, y = design(df, adjust=adjust); b, se, _ = ols(X, y); B.append(b[1:]); SE.append(se[1:])
    B, SE = np.array(B), np.array(SE)
    mu0 = B.mean(0)
    tau2 = np.maximum(B.var(0) - (SE**2).mean(0), 1e-3)
    return mu0, tau2

# ---------- 4. Personal Bayesian posterior (partial pooling) ----------
def personal(df, mu0, tau2, adjust=True):
    X, y = design(df, adjust=adjust)
    A = np.column_stack([np.ones(len(X)), X.values])
    _, _, s2 = ols(X, y)
    prior_prec = np.diag(np.r_[1e-6, 1/tau2])
    prior_mu = np.r_[0, mu0]
    P = A.T @ A / s2 + prior_prec
    cov = np.linalg.inv(P)
    m = cov @ (A.T @ y.values / s2 + prior_prec @ prior_mu)
    sd = np.sqrt(np.diag(cov))
    return list(X.columns), m[1:], sd[1:], len(y)

def label(n, lo, hi, rev=False):
    if n < 21: return "Not enough data"
    if lo > 0 or hi < 0: return "Likely influence (bidirectional)" if rev else "Likely influence"
    return "Uncertain"

# ---------- 5. Reverse-direction check: mood(t-1) -> exposure(t) ----------
def reverse_flags(df):
    flags = {}
    for k in ["sleep", "activity", "social"]:
        d = pd.DataFrame(dict(m=df["mood"].shift(1), own=df[k].shift(1), y=df[k])).dropna()
        b, se, _ = ols(d[["m", "own"]], d["y"])
        flags[k] = bool(abs(b[1]) > 1.96*se[1])
    return flags

def report(df, mu0, tau2):
    names, m, sd, n = personal(df, mu0, tau2)
    rev = reverse_flags(df); out = {}
    for k, mi, si in zip(names, m, sd):
        if k in EXP:
            lo, hi = mi - Z90*si, mi + Z90*si
            out[k] = dict(effect=round(mi, 3), lo=round(lo, 3), hi=round(hi, 3),
                          label=label(n, lo, hi, rev.get(k, False)))
    return out, n

# ---------- 6. Validation ----------
if __name__ == "__main__":
    rng = default_rng(7)
    train = make_population(rng, 40, 90)
    mu0, tau2 = fit_prior(train)
    print("Population prior (sleep,activity,social,screen,caffeine):", np.round(mu0[:5], 2))

    test = make_population(rng, 60, 90)
    print("\n== A) Confounding: pooled bias, unadjusted vs DAG-adjusted (OLS, T=90) ==")
    for adj in (False, True):
        est = np.mean([ols(*design(df, adjust=adj))[0][1:6] for df, _ in test], axis=0)
        print(("adjusted  " if adj else "unadjusted"), dict(zip(EXP, np.round(est, 2))))
    print("true      ", {k: round(v, 2) for k, v in POP_TRUE.items()})

    print("\n== B) Partial pooling: RMSE of effect estimates vs truth (lower=better) ==")
    for T in (21, 30, 60):
        e_ols, e_bay, cover, width = [], [], [], []
        for df, eff in test:
            d = df.iloc[:T]; tr = np.array([eff[k] for k in EXP])
            b = ols(*design(d))[0][1:6]
            names, m, sd, _ = personal(d, mu0, tau2)
            e_ols.append((b - tr)**2); e_bay.append((m[:5] - tr)**2)
            cover.append(np.abs(m[:5] - tr) < Z90*sd[:5]); width.append(2*Z90*sd[:5])
        print(f"T={T:2d}  OLS {np.sqrt(np.mean(e_ols)):.3f}  Bayes {np.sqrt(np.mean(e_bay)):.3f}  "
              f"90% CI coverage {np.mean(cover):.0%}  mean width {np.mean(width):.2f}")

    print("\n== C) Demo user: 14 / 30 / 60 days ==")
    df_u, eff_u = test[0]
    print("true:", {k: round(v, 2) for k, v in eff_u.items()})
    demo = {}
    for T in (14, 30, 60):
        rep, n = report(df_u.iloc[:T], mu0, tau2); demo[f"{T}d"] = rep
        print(f"-- {T} days (n={n})")
        for k, v in rep.items(): print(f"   {k:9s} {v['effect']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]  {v['label']}")
    json.dump(dict(prior_mean=dict(zip(EXP, map(float, mu0[:5]))), true=eff_u, demo=demo),
              open("results.json", "w", encoding="utf-8"), indent=2)
    df_u.to_csv("demo_user.csv", index=False)
