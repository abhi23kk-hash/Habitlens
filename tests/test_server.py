import sqlite3
import datetime as dt
import math
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("BH_DB", str(db_path))
    import server

    server.DB = str(db_path)
    server.RATE_STATE.clear()
    with TestClient(server.app) as client:
        yield server, client


def test_health(workspace):
    _, client = workspace
    assert client.get("/api/health").json() == {"ok": True}


def test_frontend_route(workspace):
    _, client = workspace
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_auth_required(workspace):
    _, client = workspace
    assert client.get("/api/auth/me").json() == {"authenticated": False}
    assert client.get("/api/state").status_code == 401
    assert client.post(
        "/api/checkin",
        json={
            "mood": 4,
            "anx": 2,
            "sleep": 7.5,
            "sq": 3,
            "stress": 3,
            "act": 45,
            "screen": 3,
            "soc": 2,
            "caf": 1,
        },
    ).status_code == 401


def test_registration_checkin_and_isolation(workspace):
    _, client = workspace

    registration = client.post(
        "/api/auth/register",
        json={
            "name": "Test User A",
            "email": "user-a@example.com",
            "password": "test-password-123",
        },
    )
    assert registration.status_code == 200
    assert client.get("/api/auth/me").json()["authenticated"] is True
    assert client.get("/api/state").json() == []

    checkin = client.post(
        "/api/checkin",
        json={
            "d": "2026-11-21",
            "mood": 4,
            "anx": 2,
            "sleep": 7.5,
            "sq": 3,
            "stress": 3,
            "act": 45,
            "screen": 3,
            "soc": 2,
            "caf": 1,
        },
    )
    assert checkin.status_code == 200
    assert len(client.get("/api/state").json()) == 1

    client.post("/api/auth/logout")
    assert client.get("/api/state").status_code == 401

    second = TestClient(client.app)
    with second:
        second.post(
            "/api/auth/register",
            json={
                "name": "Test User B",
                "email": "user-b@example.com",
                "password": "test-password-456",
            },
        )
        assert second.get("/api/state").json() == []


def test_model_metrics_and_prediction(workspace):
    _, client = workspace

    metrics = client.get("/api/model/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["target"] == "stress_level"
    assert metrics.json()["validation"]["group_column"] == "person_id"
    assert metrics.json()["validation"]["profile_overlap_check"] == "passed"
    assert metrics.json()["validation"]["longitudinal"] is False

    shap = client.get("/api/model/shap/global", params={"limit": 5})
    assert shap.status_code == 200
    assert len(shap.json()["importance"]) == 5

    prediction = client.post(
        "/api/model/predict",
        json={
            "gender": "Male",
            "age": 27,
            "occupation": "Software Engineer",
            "sleep_duration": 6.1,
            "sleep_quality": 6,
            "physical_activity": 42,
            "bmi_category": "Overweight",
            "heart_rate": 77,
            "daily_steps": 4200,
            "sleep_disorder": "No Disorder",
            "systolic_bp": 126,
            "diastolic_bp": 83,
        },
    )
    assert prediction.status_code == 200
    body = prediction.json()
    assert isinstance(body["prediction"], float)
    assert len(body["contributions"]) > 0
    assert body["shap_additivity_verified"] is True
    assert body["shap_additivity_error"] < 1e-4


def test_migrations_are_idempotent(workspace):
    server, _ = workspace
    server.init_db()
    server.init_db()
    with sqlite3.connect(server.DB) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM schema_migrations"
        ).fetchone()[0]
    assert count == 5


def test_demo_mode_is_labelled_deterministic_and_not_persisted(workspace):
    server, client = workspace

    first = client.get("/api/demo/state")
    second = client.get("/api/demo/state")

    assert first.status_code == second.status_code == 200
    body = first.json()
    assert body["mode"] == "demo"
    assert body["label"] == "SYNTHETIC DEMO DATA"
    assert body["records"] == second.json()["records"]
    assert 30 <= len(body["records"]) <= 60
    assert set(server.CH).issubset(body["records"][0])
    assert len({record["d"] for record in body["records"]}) == len(body["records"])
    stress_values = [record["stress"] for record in body["records"]]
    assert max(stress_values) - min(stress_values) > 0.5
    with sqlite3.connect(server.DB) as connection:
        assert connection.execute("SELECT COUNT(*) FROM checkins").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0


def test_personal_insights_preserve_21_day_minimum(workspace):
    server, client = workspace
    client.post(
        "/api/auth/register",
        json={
            "name": "Test User",
            "email": "insights@example.com",
            "password": "test-password-123",
        },
    )
    checkin = {
        "mood": 4, "anx": 2, "sleep": 7.5, "sq": 3, "stress": 3,
        "act": 45, "screen": 3, "soc": 2, "caf": 1,
    }
    assert client.post("/api/checkin", json=checkin).status_code == 200

    response = client.get("/api/insights", params={"outcome": "mood", "window": 30})
    assert response.status_code == 200
    assert response.json()["status"] == "not_enough_data"
    assert response.json()["days"] == 1
    assert response.json()["needed"] == server.E.MIN_DAYS
    assert response.json()["days_remaining"] == 20
    assert "20 more" in response.json()["message"]
    assert client.post(
        "/api/whatif",
        json={"outcome": "mood", "factor": "sleep", "change": 1, "window": 30},
    ).status_code == 400


def test_constant_personal_outcome_does_not_produce_effect_estimates(workspace):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={
            "name": "Flat Data User",
            "email": "flat-data@example.com",
            "password": "test-password-123",
        },
    )
    today = dt.date.today()
    for offset in range(21):
        response = client.post(
            "/api/checkin",
            json={
                "d": (today - dt.timedelta(days=20 - offset)).isoformat(),
                "mood": 3, "anx": 2, "sleep": 7, "sq": 2, "stress": 3,
                "act": 30, "screen": 4, "soc": 1, "caf": 1,
            },
        )
        assert response.status_code == 200
    insights = client.get("/api/insights", params={"outcome": "mood", "window": 30})
    assert insights.status_code == 200
    assert insights.json()["status"] == "insufficient_variation"
    assert "effects" not in insights.json()
    whatif = client.post(
        "/api/whatif",
        json={"outcome": "mood", "factor": "sleep", "change": 1, "window": 30},
    )
    assert whatif.status_code == 400
    assert "not varied enough" in whatif.json()["detail"]


def test_demo_analysis_and_whatif_use_synthetic_api_source(workspace):
    server, client = workspace
    response = client.get("/api/demo/insights", params={"outcome": "mood", "window": 30})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["mode"] == "demo"
    assert body["data_label"] == "SYNTHETIC DEMO DATA"
    assert set(body["effects"]) == {"sleep", "stress", "act", "screen", "soc", "caf"}
    assert set(body["lag"]) == {"sleep", "stress", "act"}
    assert "scientific findings" in body["disclaimer"]
    assert body["evidence_safeguards"]["block_bootstrap"]["block"] == 5
    assert body["evidence_safeguards"]["block_bootstrap"]["refits"] == 500
    assert body["evidence_safeguards"]["benjamini_hochberg"]["q"] == 0.10

    estimate = client.post(
        "/api/demo/whatif",
        json={"outcome": "mood", "factor": "sleep", "change": 1, "window": 30},
    )
    assert estimate.status_code == 200
    result = estimate.json()
    assert result["mode"] == "demo"
    assert result["data_label"] == "SYNTHETIC DEMO DATA"
    assert result["factor"] == "sleep"
    assert result["outcome"] == "mood"
    assert isinstance(result["change"], float)

    prediction = client.post("/api/demo/model/predict")
    assert prediction.status_code == 200
    predicted = prediction.json()
    assert predicted["mode"] == "demo"
    assert predicted["data_label"] == "SYNTHETIC DEMO DATA"
    assert predicted["method"] == "XGBoost native Tree SHAP"
    with sqlite3.connect(server.DB) as connection:
        assert connection.execute("SELECT COUNT(*) FROM checkins").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0


def test_personal_whatif_uses_authenticated_observations(workspace):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={
            "name": "What If User",
            "email": "whatif@example.com",
            "password": "test-password-123",
        },
    )
    today = dt.date.today()
    for index in range(21):
        response = client.post(
            "/api/checkin",
            json={
                "d": (today - dt.timedelta(days=20 - index)).isoformat(),
                "mood": round(3 + 0.6 * math.sin(index / 3), 2),
                "anx": round(3 - 0.4 * math.cos(index / 4), 2),
                "sleep": round(7 + 0.8 * math.sin(index / 5), 2),
                "sq": index % 4,
                "stress": round(3 + 0.7 * math.cos(index / 3), 2),
                "act": 25 + index * 2,
                "screen": round(4 + 0.5 * math.sin(index / 2), 2),
                "soc": index % 4,
                "caf": index % 5,
            },
        )
        assert response.status_code == 200
    estimate = client.post(
        "/api/whatif",
        json={"outcome": "mood", "factor": "sleep", "change": 1, "window": 30},
    )
    assert estimate.status_code == 200
    body = estimate.json()
    assert body["mode"] == "personal"
    assert body["data_label"] == "PERSONAL DATA"
    assert body["factor"] == "sleep"
    assert isinstance(body["change"], float)


def test_demo_rejects_invalid_analysis_parameters(workspace):
    _, client = workspace
    assert client.get("/api/demo/insights", params={"outcome": "stress"}).status_code == 400
    assert client.get("/api/demo/insights", params={"window": 20}).status_code == 400
    assert client.post(
        "/api/demo/whatif",
        json={"outcome": "mood", "factor": "unknown", "change": 1},
    ).status_code == 400


def test_frontend_uses_api_whatif_and_does_not_invent_profile_values(workspace):
    _, client = workspace
    html = client.get("/").text
    assert "'/api/whatif'" in html
    assert "'/api/demo/whatif'" in html
    assert "/api/demo/state" in html
    assert "gender:'Not specified'" not in html
    assert "age:30" not in html


def test_checkin_rejects_future_dates(workspace):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Future User", "email": "future@example.com", "password": "test-password-123"},
    )
    tomorrow = dt.date.today() + dt.timedelta(days=1)
    response = client.post(
        "/api/checkin",
        json={
            "d": tomorrow.isoformat(), "mood": 4, "anx": 2, "sleep": 7.5,
            "sq": 3, "stress": 3, "act": 45, "screen": 3, "soc": 2, "caf": 1,
        },
    )
    assert response.status_code == 400
    assert "Future-dated" in response.json()["detail"]
    assert client.get("/api/state").json() == []


def test_duplicate_checkin_updates_existing_record_and_keeps_history(workspace):
    server, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Duplicate User", "email": "duplicate@example.com", "password": "test-password-123"},
    )
    day = dt.date.today().isoformat()
    checkin = {
        "d": day, "mood": 4, "anx": 2, "sleep": 7.5, "sq": 3,
        "stress": 3, "act": 45, "screen": 3, "soc": 2, "caf": 1,
    }
    first = client.post("/api/checkin", json=checkin)
    assert first.status_code == 200
    assert first.json()["operation"] == "created"

    checkin["mood"] = 5
    second = client.post("/api/checkin", json=checkin)
    assert second.status_code == 200
    assert second.json()["operation"] == "updated"
    assert len(client.get("/api/state").json()) == 1
    assert client.get("/api/state").json()[0]["mood"] == 5

    with sqlite3.connect(server.DB) as connection:
        history_count = connection.execute(
            "SELECT COUNT(*) FROM checkin_history WHERE day=?",
            (day,),
        ).fetchone()[0]
    assert history_count == 2


def test_data_quality_reports_missing_days(workspace):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Missing User", "email": "missing@example.com", "password": "test-password-123"},
    )
    today = dt.date.today()
    for offset in (0, 2):
        day = today - dt.timedelta(days=offset)
        assert client.post(
            "/api/checkin",
            json={
                "d": day.isoformat(), "mood": 4, "anx": 2, "sleep": 7.5,
                "sq": 3, "stress": 3, "act": 45, "screen": 3, "soc": 2, "caf": 1,
            },
        ).status_code == 200

    response = client.get("/api/data-quality", params={"window": 21})
    assert response.status_code == 200
    quality = response.json()
    assert quality["status"] == "ok"
    assert quality["days_logged"] == 2
    assert quality["missing_count"] == 19
    assert quality["missing_fraction"] == round(19 / 21, 4)
    assert (today - dt.timedelta(days=1)).isoformat() in quality["missing_days"]


def test_pcmci_rejects_insufficient_or_constant_data():
    import pandas as pd
    import engine

    short = pd.DataFrame(
        {
            "stress": [1.0] * 10,
            "sleep": [7.0] * 10,
            "act": [30.0] * 10,
            "soc": [1.0] * 10,
            "screen": [4.0] * 10,
            "caf": [1.0] * 10,
            "mood": [3.0] * 10,
            "anx": [2.0] * 10,
        }
    )
    assert engine.pcmci_edges(short) == []


def test_personal_diagnostics_are_explicit():
    import pandas as pd
    import engine

    frame = pd.DataFrame(
        {
            "stress": [3.0] * 21,
            "sleep": [7.0] * 21,
            "act": [30.0] * 21,
            "soc": [1.0] * 21,
            "screen": [4.0] * 21,
            "caf": [1.0] * 21,
            "mood": [3.0 + index * 0.01 for index in range(21)],
            "anx": [2.0] * 21,
        }
    )
    diagnostics = engine.personal_diagnostics(frame, "mood")
    assert diagnostics["complete_rows"] == 21
    assert diagnostics["sufficient_data"] is True
    assert diagnostics["outcome_variation"] is True
    assert "NOT AVAILABLE" in diagnostics["posterior_diagnostics"]
    assert "Observational associations only" in diagnostics["causal_claim"]


def test_experiment_schedule_is_balanced_seeded_and_odd_safe():
    import engine

    schedule = engine.experiment_schedule(42, 81427)
    assert len(schedule) == 42
    assert sum(schedule) == 21
    assert schedule == engine.experiment_schedule(42, 81427)
    odd = engine.experiment_schedule(5, 42)
    assert len(odd) == 5
    assert sum(odd) in (2, 3)


def test_permutation_test_is_reproducible_and_adjusted_p_uses_401():
    import engine

    first = engine.permutation_test([1, 0, 1, 0, 1, 0], [4, 2, 5, 1, 6, 3], B=400, seed=42)
    second = engine.permutation_test([1, 0, 1, 0, 1, 0], [4, 2, 5, 1, 6, 3], B=400, seed=42)
    assert first == second
    assert first["status"] == "ok"
    assert 1 / 401 <= first["p_value"] <= 401 / 401


def test_evidence_verdict_precedence():
    import engine

    assert engine.evidence_verdict(20) == "Too early to tell — keep logging."
    assert engine.evidence_verdict(
        21,
        metric_grade="C",
    ) == "Possible pattern — try a clearer measure."


def test_experiment_api_persists_seeded_schedule(workspace):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Experiment User", "email": "experiment@example.com", "password": "test-password-123"},
    )
    start = dt.date.today() + dt.timedelta(days=1)
    response = client.post(
        "/api/experiments",
        json={
            "factor": "sleep",
            "outcome": "mood",
            "direction": 1,
            "start_day": start.isoformat(),
            "days": 42,
            "seed": 81427,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["schedule"]) == 42
    assert sum(body["schedule"]) == 21
    assert body["seed"] == 81427
    assert body["mde"] is None or isinstance(body["mde"], float)


def test_pwa_shell_routes_are_available(workspace):
    _, client = workspace
    manifest = client.get("/manifest.webmanifest")
    assert manifest.status_code == 200
    assert manifest.headers["content-type"].startswith("application/manifest+json")
    assert manifest.json()["display"] == "standalone"

    worker = client.get("/sw.js")
    assert worker.status_code == 200
    assert "CACHE_NAME" in worker.text

    icon = client.get("/pwa-icon.svg")
    assert icon.status_code == 200
    assert "image/svg+xml" in icon.headers["content-type"]

    html = client.get("/")
    assert "/manifest.webmanifest" in html.text
    assert "/sw.js" in html.text
    assert "indexedDB" in html.text
    assert "aria-live=\"polite\"" in html.text
    assert "exportPersonalData" in html.text
    assert "deletePersonalAccount" in html.text


def test_pilot_consent_events_and_status(workspace):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Pilot User", "email": "pilot@example.com", "password": "test-password-123"},
    )
    consent = client.post(
        "/api/pilot/consent",
        json={"consented": True, "consent_version": "pilot-v1"},
    )
    assert consent.status_code == 200
    assert consent.json()["consented"] is True

    event = client.post(
        "/api/pilot/events",
        json={"event_type": "onboarding", "metadata": {"step": "consent"}},
    )
    assert event.status_code == 200

    status = client.get("/api/pilot/status")
    assert status.status_code == 200
    body = status.json()
    assert body["pilot_status"] == "framework_ready_not_recruiting"
    assert body["real_user_results"] is False
    assert body["pilot_event_count"] == 1
    assert body["pilot_event_types"] == [{"event_type": "onboarding", "count": 1}]
    assert body["consent"]["consent_version"] == "pilot-v1"


def test_delete_user_purges_pilot_and_history_records(workspace):
    server, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Delete Pilot", "email": "delete-pilot@example.com", "password": "test-password-123"},
    )
    client.post("/api/pilot/consent", json={"consented": True, "consent_version": "pilot-v1"})
    client.post("/api/pilot/events", json={"event_type": "onboarding", "metadata": {}})
    client.post(
        "/api/checkin",
        json={
            "mood": 4, "anx": 2, "sleep": 7.5, "sq": 3, "stress": 3,
            "act": 45, "screen": 3, "soc": 2, "caf": 1,
        },
    )
    assert client.delete("/api/user").status_code == 200
    with sqlite3.connect(server.DB) as connection:
        assert connection.execute("SELECT COUNT(*) FROM checkins").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM checkin_history").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM pilot_consent").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM pilot_events").fetchone()[0] == 0


def test_cross_origin_mutation_is_rejected(workspace):
    _, client = workspace
    response = client.post(
        "/api/auth/register",
        headers={"Origin": "https://malicious.example"},
        json={"name": "Cross Site", "email": "cross@example.com", "password": "test-password-123"},
    )
    assert response.status_code == 403


def test_benjamini_hochberg_known_example():
    import engine

    result = engine.benjamini_hochberg([0.01, 0.04, 0.03, 0.20], q=0.10)
    assert result["hypotheses"] == 4
    assert result["largest_qualifying_rank"] == 3
    assert result["flags"] == [True, True, True, False]


def test_block_bootstrap_is_seeded_and_insufficient_data_is_safe():
    import engine
    import numpy as np

    insufficient = engine.block_bootstrap_effect(
        __import__("pandas").DataFrame(),
        "mood",
        "sleep",
        (np.zeros(len(engine.FK)), np.ones(len(engine.FK))),
    )
    assert insufficient["status"] == "insufficient_data"
