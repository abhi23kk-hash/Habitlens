"""BETTER HEALTH API + static PWA.  Run from backend/:  uvicorn server:app --port 8000"""
import os, math, sqlite3, datetime as dt, secrets, hashlib, json, time
from contextlib import asynccontextmanager
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request as URLRequest, urlopen
import numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import engine as E
import explain_model
import feature_engineering

HERE = os.path.dirname(os.path.abspath(__file__))

def load_local_ai_configuration():
    env_path = os.path.join(HERE, ".env")
    try:
        with open(env_path, encoding="utf-8") as env_file:
            lines = env_file.read().splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if key not in ("GEMINI_API_KEY", "GEMINI_MODEL") or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ[key] = value

load_local_ai_configuration()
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
    ("007_habit_workflow", """
        CREATE TABLE IF NOT EXISTS confirmed_habits(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            habit_key TEXT NOT NULL,
            label TEXT NOT NULL,
            confirmed_at TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            UNIQUE(user_id, habit_key)
        );
        CREATE TABLE IF NOT EXISTS habit_goals(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            habit_key TEXT NOT NULL,
            title TEXT NOT NULL,
            target_text TEXT NOT NULL,
            target_value REAL,
            unit TEXT,
            start_day TEXT NOT NULL,
            end_day TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            baseline_value REAL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS habit_completions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            goal_id INTEGER NOT NULL,
            day TEXT NOT NULL,
            status TEXT NOT NULL,
            reason TEXT,
            recorded_at TEXT NOT NULL,
            UNIQUE(user_id, goal_id, day),
            FOREIGN KEY(goal_id) REFERENCES habit_goals(id)
        );
        CREATE TABLE IF NOT EXISTS personalized_recommendations(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            habit_key TEXT NOT NULL,
            pattern TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            action TEXT NOT NULL,
            target_text TEXT NOT NULL,
            measurement TEXT NOT NULL,
            confidence TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS recommendation_history(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            recommendation_id INTEGER NOT NULL,
            action TEXT NOT NULL,
            occurred_at TEXT NOT NULL,
            notes TEXT,
            FOREIGN KEY(recommendation_id) REFERENCES personalized_recommendations(id)
        );
        CREATE TABLE IF NOT EXISTS habit_evaluations(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            goal_id INTEGER NOT NULL,
            recommendation_id INTEGER,
            baseline_value REAL,
            latest_value REAL,
            adherence_percent REAL,
            valid_observations INTEGER NOT NULL,
            missing_observations INTEGER NOT NULL,
            outcome TEXT NOT NULL,
            explanation TEXT NOT NULL,
            evaluated_at TEXT NOT NULL,
            FOREIGN KEY(goal_id) REFERENCES habit_goals(id)
        );
        CREATE INDEX IF NOT EXISTS idx_confirmed_habits_user ON confirmed_habits(user_id);
        CREATE INDEX IF NOT EXISTS idx_habit_goals_user_status ON habit_goals(user_id,status);
        CREATE INDEX IF NOT EXISTS idx_habit_completions_goal_day ON habit_completions(goal_id,day);
        CREATE INDEX IF NOT EXISTS idx_recommendations_user ON personalized_recommendations(user_id);
        CREATE INDEX IF NOT EXISTS idx_evaluations_goal ON habit_evaluations(goal_id);
    """),
    ("008_chat_workflow", """
        CREATE TABLE IF NOT EXISTS chat_conversations(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_messages(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            user_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(conversation_id) REFERENCES chat_conversations(id)
        );
        CREATE INDEX IF NOT EXISTS idx_chat_conversations_user ON chat_conversations(user_id,updated_at);
        CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation ON chat_messages(conversation_id,id);
    """),
    ("009_local_analysis_fields", """
        ALTER TABLE checkins ADD COLUMN energy REAL;
        ALTER TABLE checkins ADD COLUMN context_json TEXT;
        ALTER TABLE checkin_history ADD COLUMN energy REAL;
        ALTER TABLE checkin_history ADD COLUMN context_json TEXT;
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
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)

RATE_LIMITS = {
    "/api/auth/register": (10, 60),
    "/api/auth/login": (10, 60),
    "/api/checkin": (60, 60),
    "/api/chat": (20, 60),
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
    mood: float | None = Field(default=None, ge=1, le=5)
    anx: float | None = Field(default=None, ge=1, le=5)
    sleep: float | None = Field(default=None, ge=0, le=14)
    sq: int | None = Field(default=None, ge=0, le=3)
    stress: float | None = Field(default=None, ge=1, le=5)
    act: float | None = Field(default=None, ge=0, le=1440)
    screen: float | None = Field(default=None, ge=0, le=24)
    soc: float | None = Field(default=None, ge=0, le=5)
    caf: float | None = Field(default=None, ge=0, le=15)
    energy: float | None = Field(default=None, ge=1, le=5)
    context_tags: list[Literal["illness", "unusual_stress", "travel", "alcohol", "late_work", "other"]] | None = None

    @model_validator(mode="after")
    def require_an_observation(self):
        if not any(getattr(self, key) is not None for key in (*CH, "energy")):
            raise ValueError("At least one check-in value is required")
        return self

class NewExp(BaseModel):
    factor: str
    outcome: Literal["mood", "anx"] = "mood"
    direction: int = Field(ge=-1, le=1)
    plan: str = Field(min_length=8, max_length=280)
    start_day: dt.date
    days: int = Field(ge=5, le=70, default=42)
    seed: int = Field(ge=0, le=2147483647, default=42)

class AdherenceRecord(BaseModel):
    day: dt.date
    followed: bool

class ConfirmHabit(BaseModel):
    habit_key: Literal["sleep_schedule", "physical_activity", "screen_time", "social_interaction", "stress_management", "caffeine"]
    label: str = Field(min_length=2, max_length=80)

class HabitGoal(BaseModel):
    habit_key: str = Field(min_length=2, max_length=60)
    title: str = Field(min_length=3, max_length=120)
    target_text: str = Field(min_length=3, max_length=240)
    target_value: float | None = Field(default=None, ge=-1000, le=1000)
    unit: str | None = Field(default=None, max_length=40)
    start_day: dt.date
    end_day: dt.date
    baseline_value: float | None = Field(default=None, ge=-1000, le=1000)

class HabitGoalUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=3, max_length=120)
    target_text: str | None = Field(default=None, min_length=3, max_length=240)
    target_value: float | None = Field(default=None, ge=-1000, le=1000)
    end_day: dt.date | None = None
    status: Literal["active", "paused", "stopped"] | None = None

class HabitCompletion(BaseModel):
    day: dt.date
    status: Literal["completed", "partial", "missed"]
    reason: str | None = Field(default=None, max_length=240)

class RecommendationHistory(BaseModel):
    action: Literal["continue", "modify", "stop"]
    notes: str | None = Field(default=None, max_length=500)

class ChatMessage(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: int | None = Field(default=None, ge=1)
    external_processing_consent: bool = False

class ExternalChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    context: dict = Field(default_factory=dict)
    external_processing_consent: bool = False

class ChatConfirmAction(BaseModel):
    conversation_id: int = Field(ge=1)
    habit_key: Literal["sleep_schedule", "physical_activity", "screen_time", "social_interaction", "stress_management", "caffeine"]
    title: str = Field(min_length=3, max_length=120)
    target_text: str = Field(min_length=3, max_length=240)
    target_value: float | None = Field(default=None, ge=-1000, le=1000)
    unit: str | None = Field(default=None, max_length=40)
    start_day: dt.date
    end_day: dt.date
    baseline_value: float | None = Field(default=None, ge=-1000, le=1000)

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

def pilot_consent_active(user_id):
    with db() as connection:
        consent = connection.execute(
            "SELECT consented FROM pilot_consent WHERE user_id=?",
            (user_id,),
        ).fetchone()
    return bool(consent and consent["consented"])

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
    result = []
    for record in rows(uid):
        try:
            context_tags = json.loads(record["context_json"]) if record.get("context_json") is not None else None
        except (json.JSONDecodeError, TypeError) as error:
            raise HTTPException(500, "Stored check-in context is invalid") from error
        result.append({
            **{key: record[key] for key in CH},
            "energy": record["energy"],
            "context_tags": context_tags,
            "context_recorded": context_tags is not None,
            "d": record["day"],
        })
    return result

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
            "SELECT * FROM checkins WHERE user_id=? AND day=?",
            (uid, day),
        ).fetchone()
        provided_fields = c.model_fields_set
        values = [
            getattr(c, key) if key in provided_fields else existing[key] if existing else None
            for key in CH
        ]
        energy = c.energy if "energy" in provided_fields else existing["energy"] if existing else None
        if "context_tags" in provided_fields:
            context_json = json.dumps(c.context_tags) if c.context_tags is not None else None
        else:
            context_json = existing["context_json"] if existing else None
        con.execute(
            "INSERT OR REPLACE INTO checkins("
            "user_id,day,mood,anx,sleep,sq,stress,act,screen,soc,caf,energy,context_json"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (uid, day, *values, energy, context_json),
        )
        con.execute(
            "INSERT INTO checkin_history("
            "user_id,day,mood,anx,sleep,sq,stress,act,screen,soc,caf,energy,context_json,recorded_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (uid, day, *values, energy, context_json, dt.datetime.now(dt.timezone.utc).isoformat()),
        )
        consent = con.execute(
            "SELECT consented FROM pilot_consent WHERE user_id=?",
            (uid,),
        ).fetchone()
        if consent and consent["consented"]:
            record_pilot_event(con, uid, "checkin_completed", {"day": day})
        n = con.execute("SELECT COUNT(*) FROM checkins WHERE user_id=?", (uid,)).fetchone()[0]
        complete = con.execute(
            "SELECT COUNT(*) FROM checkins WHERE user_id=? "
            "AND mood IS NOT NULL AND sleep IS NOT NULL AND stress IS NOT NULL "
            "AND act IS NOT NULL AND screen IS NOT NULL AND soc IS NOT NULL AND caf IS NOT NULL",
            (uid,),
        ).fetchone()[0]
    EDGES.clear()
    BOOTSTRAPS.clear()
    return {
        "saved": day,
        "operation": "updated" if existing else "created",
        "days_logged": n,
        "complete_days": complete,
        "days_until_insights": max(E.MIN_DAYS - complete, 0),
        "context_recorded": context_json is not None,
    }

@app.get("/api/data-quality")
def data_quality_report(request: Request, window: int = 90):
    uid = session_user(request)["user_id"]
    if window < 21 or window > 365:
        raise HTTPException(400, "window must be between 21 and 365")
    return data_quality(uid, window)

def habit_summary_for_user(uid, window=30):
    records = rows(uid)[-window:]
    return feature_engineering.behavioural_summary(records, window)

def generate_gemini_reply(message, summary, goals, history, provided_context=None):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            503,
            "Gemini is not configured. Add GEMINI_API_KEY to the project-root .env file and restart HabitLens.",
        )

    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not model or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in model):
        raise HTTPException(500, "GEMINI_MODEL contains unsupported characters")

    if provided_context is None:
        habit_context = {
            "window_days": summary.get("window_days"),
            "valid_observations": summary.get("valid_observations"),
            "baselines": summary.get("baselines", {}),
            "patterns": summary.get("patterns", []),
            "associations": summary.get("correlations", {}),
            "data_limitations": summary.get("data_limitations"),
            "active_goals": [
                {
                    "title": goal["title"],
                    "habit_key": goal["habit_key"],
                    "target": goal["target_text"],
                    "adherence_percent": goal["adherence_percent"],
                    "current_streak": goal["current_streak"],
                    "best_streak": goal["best_streak"],
                }
                for goal in goals
                if goal["status"] == "active"
            ],
        }
    else:
        habit_context = {
            "user_provided_local_summary": provided_context,
            "data_limitations": "Only the supplied derived summary is available; raw check-in records and chat history are not included.",
        }
    system_text = (
        "You are HabitLens, a friendly habit coach. Answer the user's question using only the "
        "provided data summary and goal context. Never invent observations "
        "or medical information. If evidence is insufficient, say so plainly. Treat correlations "
        "as associations, never causes. Do not diagnose or provide treatment advice. Offer one "
        "small, practical next step when appropriate. Keep replies concise and understandable. "
        "If the user asks to create or change a goal, explain a suggested action but do not claim "
        "it is saved; HabitLens will ask for explicit confirmation."
        "\n\nUser habit context (derived from their own check-ins):\n"
        + json.dumps(habit_context, ensure_ascii=True, separators=(",", ":"))
    )
    contents = [
        {
            "role": "model" if item["role"] == "assistant" else "user",
            "parts": [{"text": item["content"]}],
        }
        for item in history
        if item["role"] in ("user", "assistant")
    ]
    if not contents or contents[-1]["role"] != "user":
        contents.append({"role": "user", "parts": [{"text": message}]})

    payload = json.dumps({
        "system_instruction": {"parts": [{"text": system_text}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 500},
    }).encode("utf-8")
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + quote(model, safe="._-")
        + ":generateContent"
    )
    req = URLRequest(
        endpoint,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        response_body = error.read()
        try:
            provider_error = json.loads(response_body.decode("utf-8"))
            provider_message = provider_error.get("error", {}).get("message", "")
        except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
            provider_message = ""
        if not isinstance(provider_message, str):
            provider_message = ""
        provider_message = provider_message.replace(api_key, "[redacted]")[:500]
        detail = (
            f"Gemini rejected model '{model}' (HTTP {error.code}): {provider_message}. "
            "Set GEMINI_MODEL to a model available to your API key and supporting generateContent."
            if provider_message
            else f"Gemini request failed (HTTP {error.code}); check the configured model and API access."
        )
        raise HTTPException(502, detail) from error
    except (URLError, TimeoutError) as error:
        raise HTTPException(502, "Could not reach Gemini; check your connection and try again.") from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise HTTPException(502, "Gemini returned an invalid response.") from error

    try:
        parts = result["candidates"][0]["content"]["parts"]
        answer = "\n".join(part["text"] for part in parts if isinstance(part.get("text"), str)).strip()
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        raise HTTPException(502, "Gemini did not return a usable reply.") from error
    if not answer:
        raise HTTPException(502, "Gemini returned an empty reply.")
    return answer

@app.get("/api/habits/analyze")
def analyze_habits(request: Request, window: int = 30):
    uid = session_user(request)["user_id"]
    if window < 7 or window > 365:
        raise HTTPException(400, "window must be between 7 and 365")
    summary = habit_summary_for_user(uid, window)
    detected = list(summary.get("patterns", []))
    labels = {
        "sleep_schedule": "Sleep schedule",
        "physical_activity": "Physical activity",
        "screen_time": "Screen-time reduction",
        "social_interaction": "Social interaction",
        "stress_management": "Stress routine",
        "caffeine": "Caffeine timing",
    }
    habit_keys = {item["habit"] for item in detected}
    with db() as con:
        confirmed = {
            r["habit_key"]: dict(r)
            for r in con.execute(
                "SELECT * FROM confirmed_habits WHERE user_id=? AND active=1",
                (uid,),
            )
        }
    return {
        "detected_habits": [
            {
                "habit_key": key,
                "label": labels[key],
                "detected": True,
                "confirmed": key in confirmed,
                "patterns": [item for item in detected if item["habit"] == key],
            }
            for key in sorted(habit_keys)
        ],
        "confirmed_habits": list(confirmed.values()),
        "summary": summary,
        "data_label": "PERSONAL DATA",
        "disclaimer": "Automatically detected patterns are suggestions, not diagnoses or proof that a habit causes a mood or anxiety change.",
    }

@app.post("/api/habits/confirm")
def confirm_habit(data: ConfirmHabit, request: Request):
    uid = session_user(request)["user_id"]
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with db() as con:
        con.execute(
            "INSERT INTO confirmed_habits(user_id,habit_key,label,confirmed_at,active) "
            "VALUES (?,?,?,?,1) "
            "ON CONFLICT(user_id,habit_key) DO UPDATE SET "
            "label=excluded.label, confirmed_at=excluded.confirmed_at, active=1",
            (uid, data.habit_key, data.label.strip(), now),
        )
        row = con.execute(
            "SELECT * FROM confirmed_habits WHERE user_id=? AND habit_key=?",
            (uid, data.habit_key),
        ).fetchone()
    return dict(row)

@app.get("/api/habits/confirmed")
def get_confirmed_habits(request: Request):
    uid = session_user(request)["user_id"]
    with db() as con:
        rows_out = [dict(r) for r in con.execute(
            "SELECT * FROM confirmed_habits WHERE user_id=? AND active=1",
            (uid,),
        )]
    return rows_out

@app.get("/api/recommendations")
def recommendations(request: Request):
    uid = session_user(request)["user_id"]
    with db() as con:
        result = [dict(r) for r in con.execute(
            "SELECT * FROM personalized_recommendations WHERE user_id=? ORDER BY id DESC",
            (uid,),
        )]
    for item in result:
        item["evidence"] = json.loads(item["evidence_json"] or "{}")
    return result

@app.post("/api/recommendations/generate")
def generate_recommendations(request: Request, window: int = 30):
    uid = session_user(request)["user_id"]
    if window < 7 or window > 365:
        raise HTTPException(400, "window must be between 7 and 365")
    summary = habit_summary_for_user(uid, window)
    baselines = summary.get("baselines", {})
    generated = []
    now = dt.datetime.now(dt.timezone.utc).isoformat()

    for pattern in summary.get("patterns", []):
        habit_key = pattern["habit"]
        if habit_key == "sleep_schedule":
            current = baselines.get("sleep", {}).get("current")
            action = "Choose a consistent bedtime and wake time."
            target = "Aim for a 30-minute consistent bedtime window, 5 nights this week."
            measurement = "Compare 7-day sleep duration and bedtime variation."
        elif habit_key == "screen_time":
            current = baselines.get("screen", {}).get("current")
            action = "Set a 30-minute screen-free wind-down before bed."
            target = "Reduce recreational screen time by 30 minutes on 5 evenings."
            measurement = "Compare evening screen time and sleep duration across two weeks."
        elif habit_key == "physical_activity":
            current = baselines.get("act", {}).get("current")
            action = "Add one small walk to your day."
            target = "Aim for 10 extra minutes of activity on 3 days this week."
            measurement = "Compare weekly active minutes and completion days."
        else:
            continue
        evidence = {
            "pattern": pattern["observation"],
            "valid_observations": pattern["evidence_observations"],
            "baseline": current,
            "correlations": summary.get("correlations", {}),
            "missing_data_notice": summary.get("data_limitations"),
        }
        with db() as con:
            existing = con.execute(
                "SELECT id FROM personalized_recommendations "
                "WHERE user_id=? AND habit_key=? AND status='active'",
                (uid, habit_key),
            ).fetchone()
            if existing:
                con.execute(
                    "UPDATE personalized_recommendations SET pattern=?, evidence_json=?, "
                    "action=?, target_text=?, measurement=?, confidence=?, updated_at=? "
                    "WHERE id=? AND user_id=?",
                    (
                        pattern["observation"], json.dumps(evidence),
                        action, target, measurement, pattern["confidence"], now,
                        existing["id"], uid,
                    ),
                )
                recommendation_id = existing["id"]
            else:
                cur = con.execute(
                    "INSERT INTO personalized_recommendations("
                    "user_id,habit_key,pattern,evidence_json,action,target_text,"
                    "measurement,confidence,status,created_at,updated_at"
                    ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        uid, habit_key, pattern["observation"], json.dumps(evidence),
                        action, target, measurement, pattern["confidence"], "active", now, now,
                    ),
                )
                recommendation_id = cur.lastrowid
            generated.append(con.execute(
                "SELECT * FROM personalized_recommendations WHERE id=?",
                (recommendation_id,),
            ).fetchone())
    result = [dict(row) for row in generated]
    for item in result:
        item["evidence"] = json.loads(item["evidence_json"])
    return result

@app.post("/api/recommendations/{recommendation_id}/history")
def recommendation_history(recommendation_id: int, data: RecommendationHistory, request: Request):
    uid = session_user(request)["user_id"]
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with db() as con:
        rec = con.execute(
            "SELECT * FROM personalized_recommendations WHERE id=? AND user_id=?",
            (recommendation_id, uid),
        ).fetchone()
        if not rec:
            raise HTTPException(404, "Recommendation not found")
        con.execute(
            "INSERT INTO recommendation_history(user_id,recommendation_id,action,occurred_at,notes) "
            "VALUES (?,?,?,?,?)",
            (uid, recommendation_id, data.action, now, data.notes),
        )
        con.execute(
            "UPDATE personalized_recommendations SET status=?,updated_at=? WHERE id=? AND user_id=?",
            ("active" if data.action == "continue" else "modified" if data.action == "modify" else "stopped", now, recommendation_id, uid),
        )
    return {"recommendation_id": recommendation_id, "action": data.action}

@app.post("/api/goals")
def create_habit_goal(data: HabitGoal, request: Request):
    uid = session_user(request)["user_id"]
    if data.end_day < data.start_day:
        raise HTTPException(400, "Goal end date must not be before start date")
    if (data.end_day - data.start_day).days > 365:
        raise HTTPException(400, "Goal duration cannot exceed 365 days")
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with db() as con:
        active_count = con.execute(
            "SELECT COUNT(*) FROM habit_goals WHERE user_id=? AND status='active'",
            (uid,),
        ).fetchone()[0]
        if active_count >= 2:
            raise HTTPException(409, "Keep habit goals manageable: pause or stop an existing goal before adding a third")
        cur = con.execute(
            "INSERT INTO habit_goals("
            "user_id,habit_key,title,target_text,target_value,unit,start_day,end_day,"
            "status,baseline_value,created_at,updated_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                uid, data.habit_key, data.title.strip(), data.target_text.strip(),
                data.target_value, data.unit, data.start_day.isoformat(),
                data.end_day.isoformat(), "active", data.baseline_value, now, now,
            ),
        )
        row = con.execute("SELECT * FROM habit_goals WHERE id=?", (cur.lastrowid,)).fetchone()
    return dict(row)

@app.get("/api/goals")
def get_habit_goals(request: Request):
    uid = session_user(request)["user_id"]
    with db() as con:
        result = [dict(r) for r in con.execute(
            "SELECT * FROM habit_goals WHERE user_id=? ORDER BY start_day DESC,id DESC",
            (uid,),
        )]
        for goal in result:
            completions = [dict(r) for r in con.execute(
                "SELECT * FROM habit_completions WHERE user_id=? AND goal_id=? ORDER BY day",
                (uid, goal["id"]),
            )]
            goal["completions"] = completions
            known = [r for r in completions if r["status"] in ("completed", "partial", "missed")]
            goal["adherence_percent"] = (
                round(100 * sum(1 if r["status"] == "completed" else 0.5 if r["status"] == "partial" else 0 for r in known) / len(known), 1)
                if known else None
            )
            streak = 0
            best = 0
            for record in reversed(completions):
                if record["status"] in ("completed", "partial"):
                    streak += 1
                    best = max(best, streak)
                else:
                    streak = 0
            goal["current_streak"] = streak
            goal["best_streak"] = best
    return result

@app.patch("/api/goals/{goal_id}")
def update_habit_goal(goal_id: int, data: HabitGoalUpdate, request: Request):
    uid = session_user(request)["user_id"]
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with db() as con:
        goal = con.execute(
            "SELECT * FROM habit_goals WHERE id=? AND user_id=?",
            (goal_id, uid),
        ).fetchone()
        if not goal:
            raise HTTPException(404, "Habit goal not found")
        updates = {}
        if data.title is not None:
            updates["title"] = data.title.strip()
        if data.target_text is not None:
            updates["target_text"] = data.target_text.strip()
        if data.target_value is not None:
            updates["target_value"] = data.target_value
        if data.end_day is not None:
            if data.end_day < pd.Timestamp(goal["start_day"]).date():
                raise HTTPException(400, "Goal end date must not be before start date")
            updates["end_day"] = data.end_day.isoformat()
        if data.status is not None:
            updates["status"] = data.status
        updates["updated_at"] = now
        assignments = ",".join(f"{key}=?" for key in updates)
        con.execute(
            f"UPDATE habit_goals SET {assignments} WHERE id=? AND user_id=?",
            (*updates.values(), goal_id, uid),
        )
        row = con.execute("SELECT * FROM habit_goals WHERE id=? AND user_id=?", (goal_id, uid)).fetchone()
    return dict(row)

@app.post("/api/goals/{goal_id}/completion")
def record_habit_completion(goal_id: int, data: HabitCompletion, request: Request):
    uid = session_user(request)["user_id"]
    day = data.day.isoformat()
    if data.day > dt.date.today():
        raise HTTPException(400, "Future completion records are not allowed")
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with db() as con:
        goal = con.execute(
            "SELECT * FROM habit_goals WHERE id=? AND user_id=?",
            (goal_id, uid),
        ).fetchone()
        if not goal:
            raise HTTPException(404, "Habit goal not found")
        if day < goal["start_day"] or day > goal["end_day"]:
            raise HTTPException(400, "Completion date is outside the goal period")
        existing = con.execute(
            "SELECT id FROM habit_completions WHERE user_id=? AND goal_id=? AND day=?",
            (uid, goal_id, day),
        ).fetchone()
        if existing:
            con.execute(
                "UPDATE habit_completions SET status=?,reason=?,recorded_at=? "
                "WHERE id=? AND user_id=?",
                (data.status, data.reason, now, existing["id"], uid),
            )
        else:
            con.execute(
                "INSERT INTO habit_completions(user_id,goal_id,day,status,reason,recorded_at) "
                "VALUES (?,?,?,?,?,?)",
                (uid, goal_id, day, data.status, data.reason, now),
            )
    return {"goal_id": goal_id, "day": day, "status": data.status}

@app.get("/api/goals/{goal_id}/progress")
def habit_goal_progress(goal_id: int, request: Request):
    uid = session_user(request)["user_id"]
    with db() as con:
        goal = con.execute(
            "SELECT * FROM habit_goals WHERE id=? AND user_id=?",
            (goal_id, uid),
        ).fetchone()
        if not goal:
            raise HTTPException(404, "Habit goal not found")
        completions = [dict(r) for r in con.execute(
            "SELECT * FROM habit_completions WHERE user_id=? AND goal_id=? ORDER BY day",
            (uid, goal_id),
        )]
    expected = (pd.Timestamp(goal["end_day"]).date() - pd.Timestamp(goal["start_day"]).date()).days + 1
    known = len(completions)
    completed = sum(1 for r in completions if r["status"] == "completed")
    partial = sum(1 for r in completions if r["status"] == "partial")
    missed = sum(1 for r in completions if r["status"] == "missed")
    elapsed_days = max(0, (dt.date.today() - pd.Timestamp(goal["start_day"]).date()).days + 1)
    elapsed_days = min(elapsed_days, expected)
    missing = max(0, elapsed_days - known)
    adherence = round(100 * (completed + 0.5 * partial) / known, 1) if known else None
    return {
        "goal": dict(goal),
        "expected_period_days": expected,
        "elapsed_days": elapsed_days,
        "completed": completed,
        "partial": partial,
        "missed": missed,
        "missing_checkins_or_tracking": missing,
        "adherence_percent": adherence,
        "completions": completions,
        "disclaimer": "Missing tracking entries are not treated as missed habits.",
    }
@app.get("/api/habit/features")
def habit_features(request: Request, window: int = 30):
    uid = session_user(request)["user_id"]
    if window < 7 or window > 365:
        raise HTTPException(400, "window must be between 7 and 365")
    records = rows(uid)
    records = records[-window:]
    summary = feature_engineering.behavioural_summary(records, window)
    return {
        "mode": "personal",
        "data_label": "PERSONAL DATA",
        "daily": feature_engineering.daily_features(records),
        "summary": summary,
        "disclaimer": "Derived values come from recorded check-ins. Patterns are descriptive associations, not medical diagnoses or proof of causation.",
    }

@app.get("/api/habit/dashboard")
def habit_dashboard(request: Request):
    uid = session_user(request)["user_id"]
    summary = habit_summary_for_user(uid, 30)
    goals = get_habit_goals(request)
    with db() as con:
        recommendations_out = [dict(r) for r in con.execute(
            "SELECT * FROM personalized_recommendations WHERE user_id=? AND status='active'",
            (uid,),
        )]
        evaluations = [dict(r) for r in con.execute(
            "SELECT * FROM habit_evaluations WHERE user_id=? ORDER BY evaluated_at DESC",
            (uid,),
        )]
    active_goals = [goal for goal in goals if goal["status"] == "active"]
    return {
        "summary": summary,
        "active_goals": active_goals,
        "recommendations": recommendations_out,
        "evaluations": evaluations,
        "next_steps": (
            ["Choose one habit to improve and set a 1-2 week goal."]
            if not active_goals
            else ["Review today's completion.", "Keep missing check-ins separate from missed goals."]
        ),
        "disclaimer": "Progress comparisons are observational and do not prove that a recommendation caused a change.",
    }

@app.post("/api/goals/{goal_id}/evaluate")
def evaluate_habit_goal(goal_id: int, request: Request, recommendation_id: int | None = None):
    uid = session_user(request)["user_id"]
    with db() as con:
        goal = con.execute(
            "SELECT * FROM habit_goals WHERE id=? AND user_id=?",
            (goal_id, uid),
        ).fetchone()
        if not goal:
            raise HTTPException(404, "Habit goal not found")
        completions = [dict(r) for r in con.execute(
            "SELECT * FROM habit_completions WHERE user_id=? AND goal_id=?",
            (uid, goal_id),
        )]
        rec = None
        if recommendation_id is not None:
            rec = con.execute(
                "SELECT * FROM personalized_recommendations WHERE id=? AND user_id=?",
                (recommendation_id, uid),
            ).fetchone()
    elapsed = pd.Timestamp(dt.date.today()).normalize()
    start = pd.Timestamp(goal["start_day"])
    baseline_end = start
    records = rows(uid)
    frame = pd.DataFrame(records)
    if frame.empty:
        return {
            "status": "insufficient_data",
            "valid_observations": 0,
            "missing_observations": 0,
            "explanation": "No check-in observations are available for a baseline comparison.",
        }
    frame["day"] = pd.to_datetime(frame["day"])
    goal_key = goal["habit_key"]
    value_key = {
        "sleep_schedule": "sleep",
        "physical_activity": "act",
        "screen_time": "screen",
        "social_interaction": "soc",
        "stress_management": "stress",
        "caffeine": "caf",
    }.get(goal_key)
    if not value_key:
        baseline_value = goal["baseline_value"]
        latest_value = None
    else:
        before = frame[(frame["day"] < start) & (frame["day"] >= start - pd.Timedelta(days=7))]
        current = frame[(frame["day"] >= start) & (frame["day"] <= elapsed)]
        baseline_value = float(before[value_key].dropna().mean()) if before[value_key].dropna().size else (
            float(goal["baseline_value"]) if goal["baseline_value"] is not None else None
        )
        latest_value = float(current[value_key].dropna().mean()) if current[value_key].dropna().size else None
    valid = 0 if latest_value is None else int(frame[(frame["day"] >= start) & (frame["day"] <= elapsed)][value_key].dropna().shape[0]) if value_key else 0
    expected_elapsed = max(0, (elapsed.date() - start.date()).days + 1)
    if baseline_value is None or latest_value is None or valid < 7:
        outcome = "insufficient_data"
        explanation = "Keep tracking: at least 7 valid observations after the goal starts are needed for a reliable comparison."
    else:
        delta = latest_value - baseline_value
        desirable = delta > 0 if goal_key in ("physical_activity", "social_interaction") else delta < 0 if goal_key in ("screen_time", "stress_management", "caffeine") else abs(delta) <= 1
        outcome = "improved" if desirable else "similar" if abs(delta) < 0.25 else "declined"
        explanation = f"Baseline was {baseline_value:.2f}; latest observations are {latest_value:.2f}. This is a descriptive change, not proof of cause."
    known = len(completions)
    completed = sum(1 for r in completions if r["status"] == "completed")
    partial = sum(1 for r in completions if r["status"] == "partial")
    adherence = round(100 * (completed + 0.5 * partial) / known, 1) if known else None
    missing = max(0, expected_elapsed - known)
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with db() as con:
        cur = con.execute(
            "INSERT INTO habit_evaluations("
            "user_id,goal_id,recommendation_id,baseline_value,latest_value,"
            "adherence_percent,valid_observations,missing_observations,outcome,"
            "explanation,evaluated_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                uid, goal_id, recommendation_id, baseline_value, latest_value,
                adherence, valid, missing, outcome, explanation, now,
            ),
        )
    return {
        "id": cur.lastrowid,
        "goal_id": goal_id,
        "baseline_value": baseline_value,
        "latest_value": latest_value,
        "adherence_percent": adherence,
        "valid_observations": valid,
        "missing_observations": missing,
        "outcome": outcome,
        "explanation": explanation,
        "limitations": "Missing days and adherence gaps are excluded from the measurement comparison. The result is not causal.",
    }

@app.post("/api/chat")
def chat(data: ChatMessage, request: Request):
    uid = session_user(request)["user_id"]
    text = data.message.strip()
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with db() as con:
        if data.conversation_id:
            conversation = con.execute(
                "SELECT * FROM chat_conversations WHERE id=? AND user_id=?",
                (data.conversation_id, uid),
            ).fetchone()
            if not conversation:
                raise HTTPException(404, "Conversation not found")
            conversation_id = data.conversation_id
        else:
            cur = con.execute(
                "INSERT INTO chat_conversations(user_id,title,created_at,updated_at) "
                "VALUES (?,?,?,?)",
                (uid, text[:60], now, now),
            )
            conversation_id = cur.lastrowid
        con.execute(
            "INSERT INTO chat_messages(conversation_id,user_id,role,content,created_at) "
            "VALUES (?,?,?,?,?)",
            (conversation_id, uid, "user", text, now),
        )
        history = [
            dict(row)
            for row in con.execute(
                "SELECT role,content FROM chat_messages "
                "WHERE conversation_id=? AND user_id=? ORDER BY id",
                (conversation_id, uid),
            )
        ]

    summary = habit_summary_for_user(uid, 30)
    baselines = summary.get("baselines", {})
    lower = text.lower()
    if lower in ("yes", "yes please", "start it", "let's start"):
        sleep = baselines.get("sleep", {})
        answer = "I can prepare a consistent sleep goal for you. Please confirm the target before it is saved."
        pending_action = {
            "habit_key": "sleep_schedule",
            "title": "Build a consistent sleep routine",
            "target_text": "Aim for a 30-minute consistent bedtime window, 5 nights this week.",
            "target_value": 0.5,
            "unit": "hours",
            "baseline_value": sleep.get("current"),
        }
    elif any(word in lower for word in ("stressed", "stress", "anxious", "anxiety")):
        stress = baselines.get("stress")
        sleep = baselines.get("sleep")
        evidence = []
        if stress:
            evidence.append(f"stress averaged {stress['current']:.1f} in the latest 7 valid days")
        if sleep:
            evidence.append(f"sleep averaged {sleep['current']:.1f} hours with variation {sleep['variation']:.2f}")
        answer = (
            ("Your recent check-ins show " + " and ".join(evidence) + ". ") if evidence
            else "Your check-in history does not have enough recent evidence to explain stress reliably. "
        )
        answer += "These values occurred together; that does not establish that one caused the other. "
        answer += "A small wind-down or sleep-routine goal may be a practical next step. Would you like to start one?"
        pending_action = None
    elif "progress" in lower or "adherence" in lower:
        goals = get_habit_goals(request)
        if goals:
            parts = [
                f"{goal['title']}: {goal['adherence_percent']}% adherence"
                if goal["adherence_percent"] is not None
                else f"{goal['title']}: no tracking entries yet"
                for goal in goals[:2]
            ]
            answer = "Your goal progress is " + "; ".join(parts) + ". Missing check-in days are not counted as missed habits."
        else:
            answer = "You do not have a habit goal yet. I can help you choose one small, realistic target."
        pending_action = None
    else:
        patterns = summary.get("patterns", [])
        if patterns:
            answer = "Here is what the recent check-ins show: " + " ".join(
                pattern["observation"] for pattern in patterns[:2]
            ) + " These are observational patterns, not diagnoses or proof of cause."
        elif summary["valid_observations"] == 0:
            answer = "There are no personal check-ins available yet. Add real daily check-ins before I estimate patterns."
        else:
            answer = f"There are {summary['valid_observations']} valid observations in the selected period, but no strong repeated pattern is available yet."
        pending_action = None

    if data.external_processing_consent:
        if pilot_consent_active(uid):
            raise HTTPException(403, "External AI is disabled for pilot-consented accounts")
        answer = generate_gemini_reply(
            text,
            summary,
            get_habit_goals(request),
            history,
        )

    with db() as con:
        con.execute(
            "INSERT INTO chat_messages(conversation_id,user_id,role,content,created_at) "
            "VALUES (?,?,?,?,?)",
            (conversation_id, uid, "assistant", answer, now),
        )
        con.execute(
            "UPDATE chat_conversations SET updated_at=? WHERE id=? AND user_id=?",
            (now, conversation_id, uid),
        )
    return {
        "conversation_id": conversation_id,
        "answer": answer,
        "pending_action": pending_action,
        "data_basis": {
            "data_label": "PERSONAL DATA",
            "valid_observations": summary.get("valid_observations", 0),
        },
    }

@app.post("/api/chat/generate")
def chat_generate(data: ExternalChatRequest, request: Request):
    user_id = session_user(request)["user_id"]
    if data.external_processing_consent is not True:
        raise HTTPException(400, "External AI processing requires explicit consent for this request")
    if pilot_consent_active(user_id):
        raise HTTPException(403, "External AI is disabled for pilot-consented accounts")
    try:
        context_size = len(json.dumps(data.context, ensure_ascii=True))
    except (TypeError, ValueError) as error:
        raise HTTPException(422, "Analysis context must be JSON serializable") from error
    if context_size > 12000:
        raise HTTPException(413, "The provided analysis summary is too large")
    answer = generate_gemini_reply(
        data.message.strip(),
        {"data_limitations": "Use only the supplied browser-local summary."},
        [],
        [{"role": "user", "content": data.message.strip()}],
        provided_context=data.context,
    )
    return {
        "answer": answer,
        "provider": "Google Gemini",
        "external_processing": (
            "Google Gemini received this message and its supplied derived summary. "
            "Raw check-in history and chat history were not sent or stored by this endpoint."
        ),
    }

@app.post("/api/chat/confirm-action")
def confirm_chat_action(data: ChatConfirmAction, request: Request):
    uid = session_user(request)["user_id"]
    if data.end_day < data.start_day:
        raise HTTPException(400, "Goal end date must not be before start date")
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with db() as con:
        conversation = con.execute(
            "SELECT id FROM chat_conversations WHERE id=? AND user_id=?",
            (data.conversation_id, uid),
        ).fetchone()
        if not conversation:
            raise HTTPException(404, "Conversation not found")
        active_count = con.execute(
            "SELECT COUNT(*) FROM habit_goals WHERE user_id=? AND status='active'",
            (uid,),
        ).fetchone()[0]
        if active_count >= 2:
            raise HTTPException(409, "Keep habit goals manageable: pause or stop an existing goal")
        cur = con.execute(
            "INSERT INTO habit_goals("
            "user_id,habit_key,title,target_text,target_value,unit,start_day,end_day,"
            "status,baseline_value,created_at,updated_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                uid, data.habit_key, data.title, data.target_text, data.target_value,
                data.unit, data.start_day.isoformat(), data.end_day.isoformat(),
                "active", data.baseline_value, now, now,
            ),
        )
        goal_id = cur.lastrowid
        con.execute(
            "INSERT INTO chat_messages(conversation_id,user_id,role,content,created_at) "
            "VALUES (?,?,?,?,?)",
            (data.conversation_id, uid, "assistant", f"Created habit goal #{goal_id}: {data.title}.", now),
        )
    return {"created": True, "goal_id": goal_id}

@app.get("/api/chat/conversations")
def list_chat_conversations(request: Request):
    uid = session_user(request)["user_id"]
    with db() as con:
        conversations = [
            dict(row)
            for row in con.execute(
                "SELECT c.id,c.title,c.created_at,c.updated_at,"
                "COUNT(m.id) AS message_count,"
                "MAX(m.created_at) AS latest_message_at "
                "FROM chat_conversations c "
                "LEFT JOIN chat_messages m ON m.conversation_id=c.id AND m.user_id=c.user_id "
                "WHERE c.user_id=? "
                "GROUP BY c.id ORDER BY c.updated_at DESC,c.id DESC",
                (uid,),
            )
        ]
    return conversations

@app.get("/api/chat/conversations/{conversation_id}")
def get_chat_conversation(conversation_id: int, request: Request):
    uid = session_user(request)["user_id"]
    with db() as con:
        conversation = con.execute(
            "SELECT id,title,created_at,updated_at FROM chat_conversations "
            "WHERE id=? AND user_id=?",
            (conversation_id, uid),
        ).fetchone()
        if not conversation:
            raise HTTPException(404, "Conversation not found")
        messages = [
            dict(row)
            for row in con.execute(
                "SELECT id,role,content,created_at FROM chat_messages "
                "WHERE conversation_id=? AND user_id=? ORDER BY id",
                (conversation_id, uid),
            )
        ]
    return {"conversation": dict(conversation), "messages": messages}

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
            {
                **{k: r[k] for k in CH},
                "energy": r["energy"],
                "context_tags": json.loads(r["context_json"]) if r["context_json"] is not None else None,
                "context_recorded": r["context_json"] is not None,
                "d": r["day"],
            }
            for r in c.execute(
                "SELECT * FROM checkins WHERE user_id=? ORDER BY day",
                (uid,),
            )
        ]
        history = [
            dict(r)
            for r in c.execute(
                "SELECT day,mood,anx,sleep,sq,stress,act,screen,soc,caf,energy,context_json,recorded_at "
                "FROM checkin_history WHERE user_id=? ORDER BY day,recorded_at",
                (uid,),
            )
        ]
        for item in history:
            try:
                raw_context = item.pop("context_json", None)
                item["context_tags"] = json.loads(raw_context) if raw_context is not None else None
            except (json.JSONDecodeError, TypeError) as error:
                raise HTTPException(500, "Stored check-in history context is invalid") from error
            item["context_recorded"] = item["context_tags"] is not None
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
        confirmed_habits = [dict(r) for r in c.execute(
            "SELECT * FROM confirmed_habits WHERE user_id=?",
            (uid,),
        )]
        habit_goals = [dict(r) for r in c.execute(
            "SELECT * FROM habit_goals WHERE user_id=?",
            (uid,),
        )]
        habit_completions = [dict(r) for r in c.execute(
            "SELECT hc.* FROM habit_completions hc "
            "JOIN habit_goals hg ON hg.id=hc.goal_id "
            "WHERE hc.user_id=?",
            (uid,),
        )]
        recommendations = [dict(r) for r in c.execute(
            "SELECT * FROM personalized_recommendations WHERE user_id=?",
            (uid,),
        )]
        evaluations = [dict(r) for r in c.execute(
            "SELECT * FROM habit_evaluations WHERE user_id=?",
            (uid,),
        )]
        conversations = [dict(r) for r in c.execute(
            "SELECT * FROM chat_conversations WHERE user_id=?",
            (uid,),
        )]
        chat_messages = [dict(r) for r in c.execute(
            "SELECT cm.* FROM chat_messages cm "
            "JOIN chat_conversations cc ON cc.id=cm.conversation_id "
            "WHERE cm.user_id=?",
            (uid,),
        )]
    return {
        "export_version": 2,
        "exported_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "checkins": checkins,
        "checkin_history": history,
        "experiments": experiments,
        "confirmed_habits": confirmed_habits,
        "habit_goals": habit_goals,
        "habit_completions": habit_completions,
        "recommendations": recommendations,
        "recommendation_evaluations": evaluations,
        "chat_conversations": conversations,
        "chat_messages": chat_messages,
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

@app.delete("/api/pilot/consent")
def withdraw_pilot_consent(request: Request):
    uid = session_user(request)["user_id"]
    with db() as c:
        c.execute(
            "UPDATE pilot_consent SET consented=0 WHERE user_id=?",
            (uid,),
        )
    return {
        "consented": False,
        "status": "pilot_consent_withdrawn",
        "message": "Future pilot events are disabled. Existing events remain subject to the approved retention policy; use account deletion to remove this account's records.",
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
        c.execute("DELETE FROM chat_messages WHERE user_id=?", (uid,))
        c.execute("DELETE FROM chat_conversations WHERE user_id=?", (uid,))
        c.execute("DELETE FROM habit_evaluations WHERE user_id=?", (uid,))
        c.execute("DELETE FROM recommendation_history WHERE user_id=?", (uid,))
        c.execute("DELETE FROM personalized_recommendations WHERE user_id=?", (uid,))
        c.execute("DELETE FROM habit_completions WHERE user_id=?", (uid,))
        c.execute("DELETE FROM habit_goals WHERE user_id=?", (uid,))
        c.execute("DELETE FROM confirmed_habits WHERE user_id=?", (uid,))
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

@app.get("/habitlens.js")
def habitlens_engine():
    return FileResponse(os.path.join(HERE, "habitlens.js"), media_type="application/javascript")

@app.get("/habitlens-store.js")
def habitlens_store():
    return FileResponse(os.path.join(HERE, "habitlens-store.js"), media_type="application/javascript")

@app.get("/habitlens-worker.js")
def habitlens_worker():
    return FileResponse(os.path.join(HERE, "habitlens-worker.js"), media_type="application/javascript")

@app.get("/habitlens-app.js")
def habitlens_app():
    return FileResponse(os.path.join(HERE, "habitlens-app.js"), media_type="application/javascript")

@app.get("/")
def frontend():
    with open(os.path.join(HERE, "BETTER HEALTH.html"), encoding="utf-8") as frontend_file:
        content = frontend_file.read()
    content = content.replace(
        "</head>",
        '<script src="/habitlens.js"></script><script src="/habitlens-store.js"></script></head>',
        1,
    )
    content = content.replace(
        "</body>",
        '<script src="/habitlens-app.js"></script></body>',
        1,
    )
    content = content.replace("go();loadApiData();", "go();", 1)
    return HTMLResponse(content)
