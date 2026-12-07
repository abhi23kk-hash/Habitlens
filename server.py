"""BETTER HEALTH API + static PWA.  Run from backend/:  uvicorn server:app --port 8000"""
import os, math, sqlite3, datetime as dt, secrets, hashlib
from contextlib import asynccontextmanager
from typing import Literal
import numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
import engine as E
import explain_model

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.environ.get("BH_DB", os.path.join(HERE, "better_health.db"))
CH = ["mood", "anx", "sleep", "sq", "stress", "act", "screen", "soc", "caf"]
PRIORS, EDGES = {}, {}

def db():
    c = sqlite3.connect(DB, timeout=10)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.execute("PRAGMA busy_timeout = 10000")
    return c

MIGRATIONS = [
    ("001_initial_schema", """
        CREATE TABLE IF NOT EXISTS checkins(user_id TEXT, day TEXT, mood REAL, anx REAL, sleep REAL, sq INTEGER, stress REAL, act REAL, screen REAL, soc REAL, caf REAL, PRIMARY KEY(user_id,day));
        CREATE TABLE IF NOT EXISTS experiments(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, factor TEXT, direction INTEGER, start_day TEXT, end_day TEXT);
        CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires_at TEXT NOT NULL);
    """),
    ("002_indexes_and_cleanup", """
        CREATE INDEX IF NOT EXISTS idx_checkins_user_day ON checkins(user_id, day);
        CREATE INDEX IF NOT EXISTS idx_experiments_user ON experiments(user_id);
        CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
        CREATE INDEX IF NOT EXISTS idx_sessions_expiry ON sessions(expires_at);
        DELETE FROM sessions WHERE expires_at <= datetime('now');
    """),
]

def init_db():
    with db() as c:
        c.execute("CREATE TABLE IF NOT EXISTS schema_migrations(version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)")
        applied = {r["version"] for r in c.execute("SELECT version FROM schema_migrations")}
        for version, sql in MIGRATIONS:
            if version in applied:
                continue
            c.executescript(sql)
            c.execute(
                "INSERT INTO schema_migrations(version, applied_at) VALUES (?,?)",
                (version, dt.datetime.utcnow().isoformat()),
            )

@asynccontextmanager
async def lifespan(app):
    init_db()
    for o in ("mood", "anx"): PRIORS[o] = E.fit_prior(o)
    yield

app = FastAPI(title="BETTER HEALTH", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

class AuthRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)

class LoginRequest(BaseModel):
    email: str
    password: str

def password_hash(password: str, salt: str | None = None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120000).hex()
    return f"{salt}${digest}"

def verify_password(password: str, stored: str):
    try:
        salt, expected = stored.split("$", 1)
        actual = password_hash(password, salt).split("$", 1)[1]
        return secrets.compare_digest(actual, expected)
    except (ValueError, AttributeError):
        return False

def session_user(request: Request):
    token = request.cookies.get("bh_session")
    if not token:
        raise HTTPException(401, "Authentication required")
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with db() as c:
        session = c.execute("SELECT s.user_id,u.name,u.email FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>?", (token_hash, dt.datetime.utcnow().isoformat())).fetchone()
    if not session:
        raise HTTPException(401, "Authentication required")
    return dict(session)

def create_session(response: Response, user_id: str):
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    expires = dt.datetime.utcnow() + dt.timedelta(days=14)
    with db() as c:
        c.execute("INSERT INTO sessions(token_hash,user_id,expires_at) VALUES (?,?,?)", (token_hash, user_id, expires.isoformat()))
    response.set_cookie("bh_session", token, httponly=True, samesite="lax", max_age=14 * 24 * 60 * 60)
    return response

class CheckIn(BaseModel):
    d: dt.date | None = None
    mood: float = Field(ge=1, le=5); anx: float = Field(ge=1, le=5); sleep: float = Field(ge=0, le=14); sq: int = Field(ge=0, le=3, default=2)
    stress: float = Field(ge=1, le=5); act: float = Field(ge=0, le=300); screen: float = Field(ge=0, le=18); soc: float = Field(ge=0, le=3); caf: float = Field(ge=0, le=15)

class NewExp(BaseModel):
    factor: str; direction: int; start_day: dt.date; days: int = Field(ge=5, le=28, default=14)

class StressPrediction(BaseModel):
    gender: str
    age: int = Field(ge=1, le=120)
    occupation: str
    sleep_duration: float = Field(ge=0, le=24)
    sleep_quality: int = Field(ge=1, le=10)
    physical_activity: int = Field(ge=0, le=1000)
    bmi_category: str
    heart_rate: int = Field(ge=20, le=250)
    daily_steps: int = Field(ge=0, le=100000)
    sleep_disorder: str = "No Disorder"
    systolic_bp: int = Field(ge=40, le=300)
    diastolic_bp: int = Field(ge=20, le=200)

class WhatIf(BaseModel):
    outcome: str = "mood"; factor: str; change: float = Field(allow_inf_nan=False); window: int = 30

def rows(uid):
    with db() as c: r = [dict(x) for x in c.execute("SELECT * FROM checkins WHERE user_id=? ORDER BY day", (uid,))]
    return r

def frame(uid):
    data = rows(uid)
    if not data:
        return pd.DataFrame(columns=CH, index=pd.DatetimeIndex([], name="day"))
    df = pd.DataFrame(data); df["day"] = pd.to_datetime(df["day"]); return df.set_index("day").drop(columns="user_id").asfreq("D")

def demo_records():
    rng = np.random.default_rng(81427)
    today = dt.date.today()
    result, previous_stress, previous_sleep, previous_activity = [], 3.0, 7.2, 35.0
    for offset in range(41, -1, -1):
        day_index = 41 - offset
        weekly = math.sin(2 * math.pi * day_index / 7)
        stress_latent = .68 * (previous_stress - 3) + .32 * weekly + rng.normal(0, .65)
        stress = float(np.clip(3 + stress_latent, 1, 5))
        sleep = float(np.clip(7.35 - .42 * (stress - 3) + .75 * math.sin(2 * math.pi * (day_index + 2) / 7) + rng.normal(0, .55), 4, 10))
        activity = float(np.clip(38 - 7 * (stress - 3) + 8 * weekly + rng.normal(0, 9), 0, 150))
        screen = float(np.clip(5 + .8 * (stress - 3) - .5 * weekly + rng.normal(0, 1.1), 0, 14))
        social = int(np.clip(round(1.7 + .35 * weekly - .2 * (stress - 3) + rng.normal(0, .55)), 0, 3))
        caffeine = float(np.clip(round(2.1 + .35 * (stress - 3) + rng.normal(0, .8)), 0, 6))
        mood = float(np.clip(3.2 - .33 * (previous_stress - 3) + .18 * (previous_sleep - 7) + .10 * (previous_activity - 35) / 10 + .18 * weekly + rng.normal(0, .48), 1, 5))
        anxiety = float(np.clip(3.0 + .34 * (stress - 3) - .16 * (mood - 3) + rng.normal(0, .48), 1, 5))
        result.append({
            "d": (today - dt.timedelta(days=offset)).isoformat(),
            "mood": round(mood, 2), "anx": round(anxiety, 2), "sleep": round(sleep, 2),
            "sq": int(np.clip(round((sleep - 4) / 1.8), 0, 3)), "stress": round(stress, 2),
            "act": round(activity, 1), "screen": round(screen, 1), "soc": social, "caf": caffeine,
        })
        previous_stress, previous_sleep, previous_activity = stress, sleep, activity
    return result

def demo_frame():
    data = pd.DataFrame(demo_records()).rename(columns={"d": "day"})
    data["day"] = pd.to_datetime(data["day"])
    return data.set_index("day")[CH]

def compute_insights(df, outcome, window, cache_key=None, experiments=(), mode="personal"):
    n = int(df[E.COLS].dropna().shape[0])
    meta = {"mode": mode, "data_label": "SYNTHETIC DEMO DATA" if mode == "demo" else "PERSONAL DATA"}
    if n < E.MIN_DAYS:
        return {
            **meta, "status": "not_enough_data", "days": n, "needed": E.MIN_DAYS,
            "days_remaining": E.MIN_DAYS - n,
            "message": f"Personal insights require {E.MIN_DAYS} complete daily check-ins; {n} collected, {E.MIN_DAYS - n} more needed."
            if mode == "personal" else f"Demo analysis requires {E.MIN_DAYS} days; {n} available.",
        }
    if not np.isfinite(df[outcome].std()) or df[outcome].std() == 0:
        return {
            **meta, "status": "insufficient_variation", "days": n, "needed": E.MIN_DAYS,
            "message": f"{outcome.capitalize()} has not varied enough in this period to estimate relationships.",
        }
    all_effects = E.effects(df, outcome, PRIORS[outcome])
    unavailable = [k for k in E.FK if not np.isfinite(df[k].std()) or df[k].std() == 0]
    eff = {k: value for k, value in all_effects.items() if k not in unavailable}
    if not eff:
        return {
            **meta, "status": "insufficient_variation", "days": n, "needed": E.MIN_DAYS,
            "message": "No behavioral factors varied enough in this period to estimate relationships.",
        }
    if cache_key is not None and cache_key in EDGES:
        edges = EDGES[cache_key]
    else:
        edges = E.pcmci_edges(df)
        if cache_key is not None:
            EDGES[cache_key] = edges
    done = {
        x["factor"]: exp_result(x, df, eff[x["factor"]]["raw"])
        for x in experiments if x["factor"] in eff
    }
    res = {}
    for k, e in eff.items():
        lab, rev = E.label(e, k, outcome, edges, outcome == "mood" and done.get(k, {}).get("supported", False))
        res[k] = {**e, "label": lab, "bidirectional": rev, "text": E.sentence(k, outcome, e)}
    return {
        **meta, "status": "ok", "days": n, "outcome": outcome, "effects": res,
        "lag": {k: [E.lag_corr(df, outcome, k, L) for L in range(4)] for k in ("sleep", "stress", "act")},
        "edges": edges, "experiments": done, "unavailable_factors": unavailable,
        "disclaimer": (
            "Synthetic observational patterns are for demonstrating the interface only. They are not personal data, scientific findings, or medical advice."
            if mode == "demo" else
            "Bayesian estimates and temporal relationships are observational associations, not proof of causation or medical advice."
        ),
    }

def calculate_whatif(df, outcome, factor, change):
    target_sd, factor_sd = df[outcome].std(), df[factor].std()
    if not np.isfinite(target_sd) or target_sd == 0:
        raise HTTPException(400, f"{outcome.capitalize()} has not varied enough to estimate a What-If result")
    if not np.isfinite(factor_sd) or factor_sd == 0:
        raise HTTPException(400, f"{factor.capitalize()} has not varied enough to estimate a What-If result")
    estimate = E.effects(df, outcome, PRIORS[outcome])[factor]
    bounds = np.array([estimate["raw"] - 1.96 * estimate["se"], estimate["raw"], estimate["raw"] + 1.96 * estimate["se"]]) * change
    return {
        "change": round(float(bounds[1]), 2), "lo": round(float(bounds.min()), 2),
        "hi": round(float(bounds.max()), 2),
    }

def phi(x): return .5 * (1 + math.erf(x / math.sqrt(2)))

def exp_result(x, df, raw=None):
    s, e = pd.Timestamp(x["start_day"]), pd.Timestamp(x["end_day"]); n = (e - s).days + 1; f = x["factor"]
    fx, fb = df[f][s:e].dropna(), df[f][s - pd.Timedelta(days=n):s - pd.Timedelta(days=1)].dropna()
    mx, mb = df["mood"][s + pd.Timedelta(days=1):e + pd.Timedelta(days=1)].dropna(), df["mood"][s - pd.Timedelta(days=n - 1):s].dropna()
    if min(len(fx), len(fb), len(mx), len(mb)) < 5: return dict(status="not_enough_data")
    adh = (fx.mean() - fb.mean()) * x["direction"]; ok = bool(adh > .3 * df[f].std())
    d = mx.mean() - mb.mean(); se = math.sqrt(mx.var() / len(mx) + mb.var() / len(mb)); lo, hi = d - 1.96 * se, d + 1.96 * se
    agree = None if raw is None else bool(np.sign(d) == np.sign(raw * x["direction"]))
    sup = bool(ok and (lo > 0 or hi < 0) and agree is not False)
    return dict(status="done", adherent=ok, mood_change=round(float(d), 2), lo=round(float(lo), 2), hi=round(float(hi), 2), p_improved=round(phi(d / se), 2), supported=sup,
                message="Matched the model's direction (experiment-supported)." if sup else "Factor not changed enough to test it." if not ok else "Inconclusive; one experiment cannot prove cause.")

@app.get("/api/health")
def health(): return {"ok": True}

@app.get("/api/model/metrics")
def model_metrics():
    try:
        return explain_model.load_metrics()
    except FileNotFoundError as error:
        raise HTTPException(404, str(error))

@app.get("/api/model/shap/global")
def model_shap_global(limit: int = 20):
    if limit < 1 or limit > 100:
        raise HTTPException(400, "limit must be between 1 and 100")
    try:
        return explain_model.global_importance(limit)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error))

@app.get("/api/demo/state")
def demo_state():
    return {
        "mode": "demo", "label": "SYNTHETIC DEMO DATA",
        "disclaimer": "Generated examples only; not stored or associated with an account.",
        "records": demo_records(),
    }

@app.get("/api/demo/insights")
def demo_insights(outcome: str = "mood", window: int = 30):
    if outcome not in ("mood", "anx"):
        raise HTTPException(400, "outcome must be mood or anx")
    if window < E.MIN_DAYS or window > 90:
        raise HTTPException(400, f"window must be between {E.MIN_DAYS} and 90")
    return compute_insights(demo_frame().tail(window), outcome, window, mode="demo")

@app.post("/api/demo/whatif")
def demo_whatif(w: WhatIf):
    if w.factor not in E.FK:
        raise HTTPException(400, f"factor must be one of {E.FK}")
    if w.outcome not in ("mood", "anx"):
        raise HTTPException(400, "outcome must be mood or anx")
    if w.window < E.MIN_DAYS or w.window > 90:
        raise HTTPException(400, f"window must be between {E.MIN_DAYS} and 90")
    result = calculate_whatif(demo_frame().tail(w.window), w.outcome, w.factor, w.change)
    return {
        **result, "mode": "demo", "data_label": "SYNTHETIC DEMO DATA",
        "factor": w.factor, "outcome": w.outcome, "window": w.window,
        "note": "Illustrative association from synthetic data only; not a personal prediction or causal estimate.",
    }

@app.post("/api/demo/model/predict")
def demo_model_predict():
    latest = demo_records()[-1]
    profile = {
        "gender": "Female", "age": 31, "occupation": "Software Engineer",
        "sleep_duration": latest["sleep"], "sleep_quality": [2, 5, 8, 10][latest["sq"]],
        "physical_activity": int(latest["act"]), "bmi_category": "Normal Weight",
        "heart_rate": 72 + round(latest["stress"]),
        "daily_steps": 6000 + round(latest["act"] * 45),
        "sleep_disorder": "No Disorder", "systolic_bp": 118, "diastolic_bp": 78,
    }
    try:
        result = explain_model.predict_with_explanation(profile)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error))
    return {**result, "mode": "demo", "data_label": "SYNTHETIC DEMO DATA"}

@app.post("/api/model/predict")
def model_predict(data: StressPrediction):
    values = data.model_dump()
    try:
        return explain_model.predict_with_explanation(values)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error))

@app.post("/api/auth/register")
def register(data: AuthRequest, response: Response):
    email = data.email.strip().lower()
    user_id = secrets.token_hex(16)
    with db() as c:
        if c.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
            raise HTTPException(409, "An account with this email already exists")
        c.execute("INSERT INTO users(id,name,email,password_hash) VALUES (?,?,?,?)", (user_id, data.name.strip(), email, password_hash(data.password)))
    create_session(response, user_id)
    return {"id": user_id, "name": data.name.strip(), "email": email}

@app.post("/api/auth/login")
def login(data: LoginRequest, response: Response):
    email = data.email.strip().lower()
    with db() as c:
        user = c.execute("SELECT id,name,email,password_hash FROM users WHERE email=?", (email,)).fetchone()
    if not user or not verify_password(data.password, user["password_hash"]):
        raise HTTPException(401, "Invalid email or password")
    create_session(response, user["id"])
    return {"id": user["id"], "name": user["name"], "email": user["email"]}

@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    token = request.cookies.get("bh_session")
    if token:
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        with db() as c:
            c.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))
    response.delete_cookie("bh_session")
    return {"ok": True}

@app.get("/api/auth/me")
def auth_me(request: Request):
    try:
        return {"authenticated": True, **session_user(request)}
    except HTTPException as error:
        if error.status_code != 401:
            raise
        return {"authenticated": False}

@app.get("/api/state")
def state(request: Request):
    uid = session_user(request)["user_id"]
    return [{**{k: r[k] for k in CH}, "d": r["day"]} for r in rows(uid)]

@app.post("/api/checkin")
def checkin(c: CheckIn, request: Request):
    uid = session_user(request)["user_id"]
    day = (c.d or dt.date.today()).isoformat()
    with db() as con:
        con.execute("INSERT OR REPLACE INTO checkins VALUES (?,?,?,?,?,?,?,?,?,?,?)", (uid, day, *[getattr(c, k) for k in CH]))
        n = con.execute("SELECT COUNT(*) FROM checkins WHERE user_id=?", (uid,)).fetchone()[0]
    EDGES.clear(); return {"saved": day, "days_logged": n, "days_until_insights": max(E.MIN_DAYS - n, 0)}

@app.get("/api/insights")
def insights(request: Request, outcome: str = "mood", window: int = 30):
    uid = session_user(request)["user_id"]
    if outcome not in ("mood", "anx"): raise HTTPException(400, "outcome must be mood or anx")
    if window < E.MIN_DAYS or window > 90: raise HTTPException(400, f"window must be between {E.MIN_DAYS} and 90")
    df = frame(uid).tail(window)
    n = int(df[E.COLS].dropna().shape[0])
    key = (uid, window, n)
    with db() as c:
        fin = [dict(r) for r in c.execute("SELECT * FROM experiments WHERE user_id=? AND end_day<?", (uid, dt.date.today().isoformat()))]
    return compute_insights(df, outcome, window, key, fin)

@app.post("/api/whatif")
def whatif(w: WhatIf, request: Request):
    uid = session_user(request)["user_id"]
    if w.factor not in E.FK: raise HTTPException(400, f"factor must be one of {E.FK}")
    if w.outcome not in ("mood", "anx"): raise HTTPException(400, "outcome must be mood or anx")
    if w.window < E.MIN_DAYS or w.window > 90: raise HTTPException(400, f"window must be between {E.MIN_DAYS} and 90")
    df = frame(uid).tail(w.window)
    if df[E.COLS].dropna().shape[0] < E.MIN_DAYS: raise HTTPException(400, "Need 21 complete personal check-ins before running What-If analysis")
    result = calculate_whatif(df, w.outcome, w.factor, w.change)
    return {
        **result, "mode": "personal", "data_label": "PERSONAL DATA",
        "factor": w.factor, "outcome": w.outcome, "window": w.window,
        "note": "Illustrative observational association; it is not a causal or medical prediction.",
    }

@app.post("/api/experiments")
def new_exp(e: NewExp, request: Request):
    uid = session_user(request)["user_id"]
    if e.factor not in E.FK: raise HTTPException(400, "bad factor")
    end = e.start_day + dt.timedelta(days=e.days - 1)
    with db() as c: cur = c.execute("INSERT INTO experiments(user_id,factor,direction,start_day,end_day) VALUES (?,?,?,?,?)", (uid, e.factor, e.direction, e.start_day.isoformat(), end.isoformat()))
    return dict(id=cur.lastrowid, end_day=end.isoformat())

@app.get("/api/experiments")
def exps(request: Request):
    uid = session_user(request)["user_id"]
    df = frame(uid)
    with db() as c: r = [dict(x) for x in c.execute("SELECT * FROM experiments WHERE user_id=?", (uid,))]
    for x in r: x["result"] = exp_result(x, df) if x["end_day"] < dt.date.today().isoformat() else dict(status="running")
    return r

@app.get("/api/population")
def population():
    try:
        return explain_model.load_metrics()
    except FileNotFoundError as error:
        raise HTTPException(404, str(error))

@app.get("/api/export")
def export(request: Request):
    uid = session_user(request)["user_id"]
    return [{**{k: r[k] for k in CH}, "d": r["day"]} for r in rows(uid)]

@app.delete("/api/user")
def delete_user(request: Request):
    uid = session_user(request)["user_id"]
    with db() as c:
        c.execute("DELETE FROM checkins WHERE user_id=?", (uid,))
        c.execute("DELETE FROM experiments WHERE user_id=?", (uid,))
        c.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
        c.execute("DELETE FROM users WHERE id=?", (uid,))
    EDGES.clear()
    return {"deleted": True}

@app.get("/api/safety")
def safety(): return dict(disclaimer="BETTER HEALTH does not diagnose or treat mental health conditions.", india=dict(name="Tele-MANAS", phone="14416"), emergency="If you are in immediate danger, contact local emergency services.")

@app.get("/")
def frontend():
    return FileResponse(os.path.join(HERE, "BETTER HEALTH.html"), media_type="text/html")
