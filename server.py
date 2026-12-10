"""BETTER HEALTH API + static PWA.  Run from backend/:  uvicorn server:app --port 8000"""
import os, math, sqlite3, datetime as dt, secrets, hashlib, json, time
from contextlib import asynccontextmanager
from typing import Literal
import numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, JSONResponse
import engine as E
import explain_model

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.environ.get("BH_DB", os.path.join(HERE, "better_health.db"))
CH = ["mood", "anx", "sleep", "sq", "stress", "act", "screen", "soc", "caf"]
PRIORS, EDGES, BOOTSTRAPS = {}, {}, {}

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
    ("003_checkin_history", """
        CREATE TABLE IF NOT EXISTS checkin_history(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            day TEXT NOT NULL,
            mood REAL, anx REAL, sleep REAL, sq INTEGER, stress REAL,
            act REAL, screen REAL, soc REAL, caf REAL,
            recorded_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_checkin_history_user_day ON checkin_history(user_id, day);
    """),
    ("004_experiment_tracking", """
        ALTER TABLE experiments ADD COLUMN outcome TEXT;
        ALTER TABLE experiments ADD COLUMN random_seed INTEGER;
        ALTER TABLE experiments ADD COLUMN schedule_json TEXT;
        ALTER TABLE experiments ADD COLUMN adherence_json TEXT;
        ALTER TABLE experiments ADD COLUMN missing_observations INTEGER;
        ALTER TABLE experiments ADD COLUMN valid_observations INTEGER;
        ALTER TABLE experiments ADD COLUMN completion_status TEXT;
        ALTER TABLE experiments ADD COLUMN mde REAL;
    """),
    ("005_pilot_framework", """
        CREATE TABLE IF NOT EXISTS pilot_consent(
            user_id TEXT PRIMARY KEY,
            consented INTEGER NOT NULL,
            consented_at TEXT NOT NULL,
            consent_version TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pilot_events(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            occurred_at TEXT NOT NULL,
            metadata_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_pilot_events_user ON pilot_events(user_id);
        CREATE INDEX IF NOT EXISTS idx_pilot_events_type ON pilot_events(event_type);
    """),
    ("006_experiment_plan", """
        ALTER TABLE experiments ADD COLUMN plan TEXT NOT NULL DEFAULT '';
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
                (version, dt.datetime.now(dt.timezone.utc).isoformat()),
            )

@asynccontextmanager
async def lifespan(app):
    init_db()
    for o in ("mood", "anx"): PRIORS[o] = E.fit_prior(o)
    yield

app = FastAPI(title="BETTER HEALTH", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.environ.get(
        "BH_CORS_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000",
    ).split(",") if origin.strip()],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

RATE_LIMITS = {
    "/api/auth/register": (10, 60),
    "/api/auth/login": (10, 60),
    "/api/checkin": (60, 60),
}
RATE_STATE = {}
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}

def apply_security_headers(response):
    for name, value in SECURITY_HEADERS.items():
        response.headers[name] = value
    return response

@app.middleware("http")
async def security_middleware(request: Request, call_next):
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("origin")
        if origin:
            allowed_origins = {
                "http://127.0.0.1:8000",
                "http://localhost:8000",
                str(request.base_url).rstrip("/"),
            }
            configured = os.environ.get("BH_CORS_ORIGINS")
            if configured:
                allowed_origins.update(
                    value.strip() for value in configured.split(",") if value.strip()
                )
            if origin not in allowed_origins:
                return apply_security_headers(
                    JSONResponse(
                        status_code=403,
                        content={"detail": "Cross-origin request rejected"},
                    )
                )

    limit = None
    window = 60
    for path, value in RATE_LIMITS.items():
        if request.url.path == path:
            limit, window = value
            break
    if limit is not None:
        forwarded = request.headers.get("x-forwarded-for")
        client = forwarded.split(",")[0].strip() if forwarded else (
            request.client.host if request.client else "unknown"
        )
        key = (client, request.url.path)
        now = time.monotonic()
        timestamps = [
            timestamp for timestamp in RATE_STATE.get(key, [])
            if now - timestamp < window
        ]
        if len(timestamps) >= limit:
            return apply_security_headers(
                JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests; retry later"},
                )
            )
        timestamps.append(now)
        RATE_STATE[key] = timestamps

    response = await call_next(request)
    return apply_security_headers(response)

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
        session = c.execute("SELECT s.user_id,u.name,u.email FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>?", (token_hash, dt.datetime.now(dt.timezone.utc).isoformat())).fetchone()
    if not session:
        raise HTTPException(401, "Authentication required")
    return dict(session)

def create_session(response: Response, user_id: str):
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    expires = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=14)
    with db() as c:
        c.execute("INSERT INTO sessions(token_hash,user_id,expires_at) VALUES (?,?,?)", (token_hash, user_id, expires.isoformat()))
    response.set_cookie(
        "bh_session",
        token,
        httponly=True,
        secure=os.environ.get("BH_COOKIE_SECURE", "false").lower() == "true",
        samesite="lax",
        max_age=14 * 24 * 60 * 60,
    )
    return response

class CheckIn(BaseModel):
    d: dt.date | None = None
    mood: float = Field(ge=1, le=5); anx: float = Field(ge=1, le=5); sleep: float = Field(ge=0, le=14); sq: int = Field(ge=0, le=3, default=2)
    stress: float = Field(ge=1, le=5); act: float = Field(ge=0, le=300); screen: float = Field(ge=0, le=18); soc: float = Field(ge=0, le=3); caf: float = Field(ge=0, le=15)

class NewExp(BaseModel):
    factor: str
    outcome: Literal["mood", "anx"] = "mood"
    direction: int = Field(ge=-1, le=1)
    plan: str = Field(min_length=8, max_length=280)
    start_day: dt.date
    days: int = Field(ge=5, le=70, default=14)
    seed: int = Field(ge=0, le=2147483647, default=42)

class AdherenceRecord(BaseModel):
    day: dt.date
    followed: bool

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

class PilotConsent(BaseModel):
    consented: bool
    consent_version: str = Field(min_length=1, max_length=40)

class PilotEvent(BaseModel):
    event_type: Literal[
        "onboarding",
        "checkin_completed",
        "checkin_missing",
        "experiment_started",
        "experiment_completed",
        "experiment_adherence",
        "export_completed",
        "delete_completed",
        "safety_contact",
        "pwa_installed",
        "offline_sync_completed",
    ]
    metadata: dict = Field(default_factory=dict)

def pilot_consent_configuration():
    consent_text = os.environ.get("BH_PILOT_CONSENT_TEXT", "").strip()
    consent_version = os.environ.get("BH_PILOT_CONSENT_VERSION", "").strip()
    enabled = bool(consent_text and consent_version)
    return {
        "enabled": enabled,
        "consent_text": consent_text if enabled else "",
        "consent_version": consent_version if enabled else None,
    }

def record_pilot_event(connection, user_id, event_type, metadata):
    connection.execute(
        "INSERT INTO pilot_events(user_id,event_type,occurred_at,metadata_json) "
        "VALUES (?,?,?,?)",
        (
            user_id,
            event_type,
            dt.datetime.now(dt.timezone.utc).isoformat(),
            json.dumps(metadata, sort_keys=True),
        ),
    )

def rows(uid):
    with db() as c: r = [dict(x) for x in c.execute("SELECT * FROM checkins WHERE user_id=? ORDER BY day", (uid,))]
    return r

def frame(uid):
    data = rows(uid)
    if not data:
        return pd.DataFrame(columns=CH, index=pd.DatetimeIndex([], name="day"))
    df = pd.DataFrame(data); df["day"] = pd.to_datetime(df["day"]); return df.set_index("day").drop(columns="user_id").asfreq("D")

def data_quality(uid, window=90):
    with db() as con:
        records = [dict(r) for r in con.execute(
            "SELECT * FROM checkins WHERE user_id=? ORDER BY day",
            (uid,),
        )]
    if not records:
        return {
            "status": "no_data",
            "days_logged": 0,
            "missing_days": None,
            "missing_fraction": None,
            "duplicate_dates": 0,
            "future_dates": 0,
            "message": "No check-ins have been recorded.",
        }

    dates = [pd.Timestamp(r["day"]) for r in records]
    today = pd.Timestamp(dt.date.today())
    start = today - pd.Timedelta(days=max(window - 1, 0))
    observed = set(dates)
    expected = pd.date_range(start=start, end=today, freq="D")
    missing = [day.date().isoformat() for day in expected if day not in observed]
    future_dates = sum(day > today for day in dates)
    duplicate_dates = len(records) - len(set(records_day := [r["day"] for r in records]))
    return {
        "status": "ok",
        "days_logged": len(set(records_day)),
        "missing_days": missing,
        "missing_count": len(missing),
        "missing_fraction": round(len(missing) / max(len(expected), 1), 4),
        "duplicate_dates": duplicate_dates,
        "future_dates": future_dates,
        "window_days": len(expected),
        "message": f"{len(missing)} of {len(expected)} days in the selected window are missing.",
    }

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
    bootstrap_key = (cache_key, outcome) if cache_key is not None else (mode, outcome, n)
    if bootstrap_key in BOOTSTRAPS:
        bootstrap = BOOTSTRAPS[bootstrap_key]
    else:
        bootstrap = {
            k: E.block_bootstrap_effect(df, outcome, k, PRIORS[outcome])
            for k in eff
        }
        BOOTSTRAPS[bootstrap_key] = bootstrap
    p_values = [
        bootstrap[k].get("p_value")
        if bootstrap[k].get("status") == "ok"
        else None
        for k in eff
    ]
    bh = E.benjamini_hochberg(p_values, q=0.10)
    bh["family"] = {
        "scope": "one user, one outcome, one analysis window",
        "outcome": outcome,
        "window_days": int(window),
        "factors": list(eff),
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
    for index, (k, e) in enumerate(eff.items()):
        lab, rev = E.label(e, k, outcome, edges, outcome == "mood" and done.get(k, {}).get("supported", False))
        res[k] = {
            **e,
            "label": lab,
            "bidirectional": rev,
            "text": E.sentence(k, outcome, e),
            "bootstrap": bootstrap[k],
            "bh_flag": bool(bh["flags"][index]),
            "bh_adjusted_p": bh["adjusted_p_values"][index],
            "verdict": E.evidence_verdict(
                n,
                interval_lo=e["lo"],
                interval_hi=e["hi"],
                bh_flag=bool(bh["flags"][index]),
                experiment=done.get(k),
                metric_grade=E.metric_grade(
                    E.personal_diagnostics(df, outcome)["missing_fraction"]
                ),
            ),
        }
    return {
        **meta, "status": "ok", "days": n, "outcome": outcome, "effects": res,
        "lag": {k: [E.lag_corr(df, outcome, k, L) for L in range(4)] for k in ("sleep", "stress", "act")},
        "edges": edges, "experiments": done, "unavailable_factors": unavailable,
        "pcmci_diagnostics": E.pcmci_diagnostics(df),
        "personal_diagnostics": E.personal_diagnostics(df, outcome),
        "longitudinal_posterior_diagnostics": E.longitudinal_posterior_diagnostics(
            df,
            outcome,
            PRIORS[outcome],
        ),
        "evidence_safeguards": {
            "block_bootstrap": {"block": 5, "refits": 500, "seed": 42},
            "block_bootstrap_sensitivity": {
                k: E.block_bootstrap_sensitivity(
                    df,
                    outcome,
                    k,
                    PRIORS[outcome],
                    B=100,
                )
                for k in eff
            },
            "benjamini_hochberg": bh,
        },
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

def exp_result(x, df, raw=None):
    s = pd.Timestamp(x["start_day"])
    e = pd.Timestamp(x["end_day"])
    n = (e - s).days + 1
    outcome = x.get("outcome") or "mood"
    try:
        schedule = json.loads(x["schedule_json"]) if x.get("schedule_json") else []
    except (json.JSONDecodeError, TypeError) as error:
        raise HTTPException(500, "Stored experiment schedule is invalid") from error
    if (
        not isinstance(schedule, list)
        or len(schedule) != n
        or any(type(value) is not int or value not in (0, 1) for value in schedule)
    ):
        return {
            "status": "invalid_schedule",
            "estimated_difference": None,
            "p_value": None,
            "supported": False,
            "message": "The stored experiment schedule is invalid.",
        }
    try:
        adherence = json.loads(x["adherence_json"]) if x.get("adherence_json") else {}
    except (json.JSONDecodeError, TypeError) as error:
        raise HTTPException(500, "Stored experiment adherence data is invalid") from error
    if not isinstance(adherence, dict):
        raise HTTPException(500, "Stored experiment adherence data is invalid")

    period = pd.date_range(s, e, freq="D")
    labels = np.asarray(schedule[:n], dtype=int)
    outcome_values = np.full(n, np.nan, dtype=float)
    for day_index, day in enumerate(period):
        if day in df.index and np.isfinite(df.loc[day, outcome]):
            outcome_values[day_index] = float(df.loc[day, outcome])
    valid_count = int(np.isfinite(outcome_values).sum())
    missing_count = n - valid_count

    adherence_values = list(adherence.values()) if isinstance(adherence, dict) else []
    adherence_known = bool(adherence_values)
    adherence_percent = (
        round(100 * sum(bool(value) for value in adherence_values) / len(adherence_values), 1)
        if adherence_known
        else None
    )
    today = pd.Timestamp(dt.date.today())
    completed = today > e
    if not completed:
        status = "running"
    elif valid_count < 4:
        status = "insufficient_data"
    elif adherence_known and adherence_percent < 50:
        status = "poor_adherence"
    else:
        status = "completed"

    if status != "completed":
        result = {
            "status": status,
            "estimated_difference": None,
            "p_value": None,
            "valid_observations": valid_count,
            "missing_observations": missing_count,
            "adherence_percent": adherence_percent,
        }
    else:
        permutation = E.permutation_test(
            labels,
            outcome_values,
            B=400,
            seed=int(x.get("random_seed") or 1),
        )
        result = {
            **permutation,
            "valid_observations": valid_count,
            "missing_observations": missing_count,
            "adherence_percent": adherence_percent,
            "adherence_known": adherence_known,
        }
        if result["status"] == "ok":
            result["status"] = "completed"

        if not result["adherence_known"]:
            result["status"] = "adherence_not_recorded"
        elif result["status"] != "completed":
            result["status"] = "insufficient_data"
            result["p_value"] = None
        elif (
            int(np.sum(np.isfinite(outcome_values) & (labels == 1))) < 2
            or int(np.sum(np.isfinite(outcome_values) & (labels == 0))) < 2
        ):
            result["status"] = "insufficient_data"
            result["p_value"] = None

    if result["status"] == "completed":
        result["supported"] = bool(
            result.get("p_value") is not None
            and result["p_value"] < 0.05
            and (adherence_percent is None or adherence_percent >= 50)
        )
    else:
        result["supported"] = False
    result["message"] = {
        "running": "Experiment is still in progress.",
        "insufficient_data": "Not enough valid observations to test the experiment.",
        "poor_adherence": "Adherence was too low for a valid experimental interpretation.",
        "completed": "Permutation result available; interpret it with adherence and missingness.",
        "adherence_not_recorded": "No adherence records were captured.",
    }.get(result["status"], "Experiment status unavailable.")
    result["diagnostics"] = E.experiment_diagnostics(
        labels,
        outcome_values,
        adherence,
        start_day=s,
    )
    return result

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
    day_value = c.d or dt.date.today()
    today = dt.date.today()
    if day_value > today:
        raise HTTPException(400, "Future-dated check-ins are not allowed")
    day = day_value.isoformat()
    with db() as con:
        con.execute("BEGIN IMMEDIATE")
        existing = con.execute(
            "SELECT 1 FROM checkins WHERE user_id=? AND day=?",
            (uid, day),
        ).fetchone()
        con.execute("INSERT OR REPLACE INTO checkins VALUES (?,?,?,?,?,?,?,?,?,?,?)", (uid, day, *[getattr(c, k) for k in CH]))
        con.execute(
            "INSERT INTO checkin_history(user_id,day,mood,anx,sleep,sq,stress,act,screen,soc,caf,recorded_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (uid, day, *[getattr(c, k) for k in CH], dt.datetime.now(dt.timezone.utc).isoformat()),
        )
        consent = con.execute(
            "SELECT consented FROM pilot_consent WHERE user_id=?",
            (uid,),
        ).fetchone()
        if consent and consent["consented"]:
            record_pilot_event(con, uid, "checkin_completed", {"day": day})
        n = con.execute("SELECT COUNT(*) FROM checkins WHERE user_id=?", (uid,)).fetchone()[0]
    EDGES.clear()
    BOOTSTRAPS.clear()
    return {
        "saved": day,
        "operation": "updated" if existing else "created",
        "days_logged": n,
        "days_until_insights": max(E.MIN_DAYS - n, 0),
    }

@app.get("/api/data-quality")
def data_quality_report(request: Request, window: int = 90):
    uid = session_user(request)["user_id"]
    if window < 21 or window > 365:
        raise HTTPException(400, "window must be between 21 and 365")
    return data_quality(uid, window)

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
    if e.factor not in E.FK:
        raise HTTPException(400, "bad factor")
    if len(e.plan.strip()) < 8:
        raise HTTPException(400, "Experiment plan must be at least 8 non-whitespace characters")
    if e.direction not in (-1, 1):
        raise HTTPException(400, "direction must be -1 or 1")
    if e.start_day < dt.date.today():
        raise HTTPException(400, "Experiment start date cannot be in the past")
    end = e.start_day + dt.timedelta(days=e.days - 1)
    schedule = E.experiment_schedule(e.days, e.seed)
    df = frame(uid)
    outcome_values = df[e.outcome].dropna().tolist() if not df.empty else []
    mde = E.detectable_effect(outcome_values, e.days)
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        overlapping = c.execute(
            "SELECT id FROM experiments WHERE user_id=? AND start_day<=? AND end_day>=?",
            (uid, end.isoformat(), e.start_day.isoformat()),
        ).fetchone()
        if overlapping:
            raise HTTPException(409, "Experiment dates overlap an existing experiment")
        cur = c.execute(
            "INSERT INTO experiments("
            "user_id,factor,direction,plan,start_day,end_day,outcome,random_seed,"
            "schedule_json,adherence_json,missing_observations,valid_observations,"
            "completion_status,mde"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                uid, e.factor, e.direction, e.plan.strip(), e.start_day.isoformat(), end.isoformat(),
                e.outcome, e.seed, json.dumps(schedule), "{}",
                0, 0, "running", mde,
            ),
        )
        consent = c.execute(
            "SELECT consented FROM pilot_consent WHERE user_id=?",
            (uid,),
        ).fetchone()
        if consent and consent["consented"]:
            record_pilot_event(c, uid, "experiment_started", {"experiment_id": cur.lastrowid})
    return {
        "id": cur.lastrowid,
        "factor": e.factor,
        "direction": e.direction,
        "plan": e.plan.strip(),
        "outcome": e.outcome,
        "start_day": e.start_day.isoformat(),
        "end_day": end.isoformat(),
        "schedule": schedule,
        "seed": e.seed,
        "mde": mde,
        "message": (
            "This plan estimates the smallest effect detectable under the dossier assumptions."
            if mde is not None
            else "Not enough outcome observations to estimate a detectable effect."
        ),
    }

@app.get("/api/experiments")
def exps(request: Request):
    uid = session_user(request)["user_id"]
    df = frame(uid)
    with db() as c: r = [dict(x) for x in c.execute("SELECT * FROM experiments WHERE user_id=?", (uid,))]
    for x in r:
        try:
            schedule = json.loads(x["schedule_json"] or "[]")
            adherence = json.loads(x["adherence_json"] or "{}")
        except (json.JSONDecodeError, TypeError) as error:
            raise HTTPException(500, "Stored experiment data is invalid") from error
        if not isinstance(schedule, list) or not isinstance(adherence, dict):
            raise HTTPException(500, "Stored experiment data is invalid")
        x["schedule"] = schedule
        x["adherence"] = adherence
        x["result"] = (
            exp_result(x, df)
            if x["end_day"] < dt.date.today().isoformat()
            else dict(status="running")
        )
    return r

@app.post("/api/experiments/{experiment_id}/adherence")
def record_adherence(experiment_id: int, record: AdherenceRecord, request: Request):
    uid = session_user(request)["user_id"]
    with db() as c:
        experiment = c.execute(
            "SELECT * FROM experiments WHERE id=? AND user_id=?",
            (experiment_id, uid),
        ).fetchone()
        if not experiment:
            raise HTTPException(404, "Experiment not found")
        try:
            adherence = json.loads(experiment["adherence_json"] or "{}")
        except json.JSONDecodeError as error:
            raise HTTPException(500, "Stored experiment adherence data is invalid") from error
        if not isinstance(adherence, dict):
            raise HTTPException(500, "Stored experiment adherence data is invalid")
        if record.day.isoformat() in adherence:
            raise HTTPException(409, "Adherence for this date has already been recorded")
        start = pd.Timestamp(experiment["start_day"]).date()
        end = pd.Timestamp(experiment["end_day"]).date()
        if record.day < start or record.day > end:
            raise HTTPException(400, "Adherence date is outside the experiment period")
        if record.day > dt.date.today():
            raise HTTPException(400, "Future adherence cannot be recorded")
        adherence[record.day.isoformat()] = record.followed
        c.execute(
            "UPDATE experiments SET adherence_json=? WHERE id=? AND user_id=?",
            (json.dumps(adherence), experiment_id, uid),
        )
        consent = c.execute(
            "SELECT consented FROM pilot_consent WHERE user_id=?",
            (uid,),
        ).fetchone()
        if consent and consent["consented"]:
            record_pilot_event(
                c,
                uid,
                "experiment_adherence",
                {"experiment_id": experiment_id, "day": record.day.isoformat(), "followed": record.followed},
            )
    return {"experiment_id": experiment_id, "recorded": record.day.isoformat(), "followed": record.followed}

@app.get("/api/population")
def population():
    try:
        return explain_model.load_metrics()
    except FileNotFoundError as error:
        raise HTTPException(404, str(error))

@app.get("/api/export")
def export(request: Request):
    uid = session_user(request)["user_id"]
    with db() as c:
        checkins = [
            {**{k: r[k] for k in CH}, "d": r["day"]}
            for r in c.execute(
                "SELECT * FROM checkins WHERE user_id=? ORDER BY day",
                (uid,),
            )
        ]
        history = [
            dict(r)
            for r in c.execute(
                "SELECT day,mood,anx,sleep,sq,stress,act,screen,soc,caf,recorded_at "
                "FROM checkin_history WHERE user_id=? ORDER BY day,recorded_at",
                (uid,),
            )
        ]
        experiments = [
            dict(r)
            for r in c.execute(
                "SELECT id,factor,direction,plan,start_day,end_day,outcome,random_seed,"
                "schedule_json,adherence_json,missing_observations,valid_observations,"
                "completion_status,mde "
                "FROM experiments WHERE user_id=? ORDER BY start_day,id",
                (uid,),
            )
        ]
    return {
        "export_version": 1,
        "exported_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "checkins": checkins,
        "checkin_history": history,
        "experiments": experiments,
    }

@app.post("/api/pilot/consent")
def pilot_consent(data: PilotConsent, request: Request):
    uid = session_user(request)["user_id"]
    if not data.consented:
        raise HTTPException(400, "Pilot consent must be affirmative")
    configuration = pilot_consent_configuration()
    if not configuration["enabled"]:
        raise HTTPException(503, "Pilot enrollment is disabled until consent information is configured")
    if data.consent_version != configuration["consent_version"]:
        raise HTTPException(409, "Consent version does not match the configured notice")
    with db() as c:
        c.execute(
            "INSERT OR REPLACE INTO pilot_consent"
            "(user_id,consented,consented_at,consent_version) VALUES (?,?,?,?)",
            (
                uid,
                1,
                dt.datetime.now(dt.timezone.utc).isoformat(),
                data.consent_version,
            ),
        )
    return {
        "consented": True,
        "consent_version": data.consent_version,
        "status": "pilot_consent_recorded",
    }

@app.get("/api/pilot/status")
def pilot_status(request: Request):
    uid = session_user(request)["user_id"]
    quality = data_quality(uid, 21)
    with db() as c:
        consent = c.execute(
            "SELECT consented,consented_at,consent_version "
            "FROM pilot_consent WHERE user_id=?",
            (uid,),
        ).fetchone()
        event_count = c.execute(
            "SELECT COUNT(*) FROM pilot_events WHERE user_id=?",
            (uid,),
        ).fetchone()[0]
        event_types = [
            dict(r) for r in c.execute(
                "SELECT event_type, COUNT(*) AS count "
                "FROM pilot_events WHERE user_id=? GROUP BY event_type",
                (uid,),
            )
        ]
    return {
        "consent": dict(consent) if consent else None,
        "checkin_quality": quality,
        "pilot_event_count": event_count,
        "pilot_event_types": event_types,
        "real_user_results": False,
        "pilot_status": "framework_ready_not_recruiting",
        "disclaimer": "No real-user pilot results or participant counts are claimed.",
    }

@app.get("/api/pilot/config")
def pilot_configuration():
    return pilot_consent_configuration()

@app.post("/api/pilot/events")
def pilot_event(data: PilotEvent, request: Request):
    uid = session_user(request)["user_id"]
    if len(json.dumps(data.metadata)) > 4096:
        raise HTTPException(400, "Pilot event metadata is too large")
    configuration = pilot_consent_configuration()
    if not configuration["enabled"]:
        raise HTTPException(403, "Pilot event recording is not configured")
    with db() as c:
        consent = c.execute(
            "SELECT consented,consent_version FROM pilot_consent WHERE user_id=?",
            (uid,),
        ).fetchone()
        if (
            not consent
            or not consent["consented"]
            or consent["consent_version"] != configuration["consent_version"]
        ):
            raise HTTPException(403, "Record pilot consent before submitting pilot events")
        record_pilot_event(c, uid, data.event_type, data.metadata)
    return {"recorded": True, "event_type": data.event_type}

@app.delete("/api/user")
def delete_user(request: Request):
    uid = session_user(request)["user_id"]
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        c.execute("DELETE FROM checkins WHERE user_id=?", (uid,))
        c.execute("DELETE FROM checkin_history WHERE user_id=?", (uid,))
        c.execute("DELETE FROM experiments WHERE user_id=?", (uid,))
        c.execute("DELETE FROM pilot_events WHERE user_id=?", (uid,))
        c.execute("DELETE FROM pilot_consent WHERE user_id=?", (uid,))
        c.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
        c.execute("DELETE FROM users WHERE id=?", (uid,))
    EDGES.clear()
    BOOTSTRAPS.clear()
    return {"deleted": True}

@app.get("/api/safety")
def safety(): return dict(disclaimer="BETTER HEALTH does not diagnose or treat mental health conditions.", india=dict(name="Tele-MANAS", phone="14416"), emergency="If you are in immediate danger, contact local emergency services.")

@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse(os.path.join(HERE, "manifest.webmanifest"), media_type="application/manifest+json")

@app.get("/sw.js")
def service_worker():
    return FileResponse(os.path.join(HERE, "sw.js"), media_type="application/javascript")

@app.get("/pwa-icon.svg")
def pwa_icon():
    return FileResponse(os.path.join(HERE, "pwa-icon.svg"), media_type="image/svg+xml")

@app.get("/")
def frontend():
    return FileResponse(os.path.join(HERE, "BETTER HEALTH.html"), media_type="text/html")
