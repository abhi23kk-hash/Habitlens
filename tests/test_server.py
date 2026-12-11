import sqlite3
import datetime as dt
import json
import io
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
    assert '<script src="/habitlens.js"></script>' in response.text
    assert '<script src="/habitlens-store.js"></script>' in response.text
    assert '<script src="/habitlens-app.js"></script>' in response.text
    assert "go();loadApiData();" not in response.text


def test_local_browser_modules_are_served(workspace):
    _, client = workspace
    for path in (
        "/habitlens.js",
        "/habitlens-store.js",
        "/habitlens-worker.js",
        "/habitlens-app.js",
    ):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/javascript")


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
    assert count == 9


def test_local_fields_migration_preserves_legacy_checkins(workspace, tmp_path):
    server, _ = workspace
    legacy_db = tmp_path / "legacy-before-local-fields.db"
    with sqlite3.connect(legacy_db) as connection:
        connection.execute(
            "CREATE TABLE schema_migrations(version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        for version, migration in server.MIGRATIONS[:-1]:
            connection.executescript(migration)
            connection.execute(
                "INSERT INTO schema_migrations(version,applied_at) VALUES (?,?)",
                (version, dt.datetime.now(dt.timezone.utc).isoformat()),
            )
        connection.execute(
            "INSERT INTO users(id,name,email,password_hash) VALUES (?,?,?,?)",
            ("legacy-user", "Legacy User", "legacy-migration@example.com", "hash"),
        )
        connection.execute(
            "INSERT INTO checkins(user_id,day,mood,anx,sleep,sq,stress,act,screen,soc,caf) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("legacy-user", "2026-01-02", 4, 2, 7, 2, 3, 30, 4, 2, 1),
        )
        connection.commit()

    server.DB = str(legacy_db)
    server.init_db()
    with sqlite3.connect(legacy_db) as connection:
        row = connection.execute(
            "SELECT mood,sleep,energy,context_json FROM checkins WHERE user_id=?",
            ("legacy-user",),
        ).fetchone()
    assert row == (4.0, 7.0, None, None)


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


def test_habit_goal_completion_isolation_and_chat(workspace, monkeypatch):
    server, client = workspace
    monkeypatch.setattr(
        server,
        "generate_gemini_reply",
        lambda message, summary, goals, history: (
            "Recent stress and sleep patterns occurred together; that does not establish cause."
        ),
    )
    client.post(
        "/api/auth/register",
        json={
            "name": "Goal User",
            "email": "goal@example.com",
            "password": "test-password-123",
        },
    )
    today = dt.date.today()
    for offset in range(14):
        client.post(
            "/api/checkin",
            json={
                "d": (today - dt.timedelta(days=13 - offset)).isoformat(),
                "mood": 3,
                "anx": 2,
                "sleep": 6.5,
                "sq": 2,
                "stress": 4,
                "act": 20,
                "screen": 6,
                "soc": 1,
                "caf": 2,
            },
        )
    confirmed = client.post(
        "/api/habits/confirm",
        json={"habit_key": "sleep_schedule", "label": "Sleep schedule"},
    )
    assert confirmed.status_code == 200
    goal = client.post(
        "/api/goals",
        json={
            "habit_key": "sleep_schedule",
            "title": "Consistent bedtime",
            "target_text": "Keep bedtime within 30 minutes",
            "target_value": 0.5,
            "unit": "hours",
            "start_day": today.isoformat(),
            "end_day": (today + dt.timedelta(days=13)).isoformat(),
            "baseline_value": 6.5,
        },
    )
    assert goal.status_code == 200
    goal_id = goal.json()["id"]
    completion = client.post(
        f"/api/goals/{goal_id}/completion",
        json={"day": today.isoformat(), "status": "completed", "reason": None},
    )
    assert completion.status_code == 200
    duplicate = client.post(
        f"/api/goals/{goal_id}/completion",
        json={"day": today.isoformat(), "status": "missed", "reason": "Busy"},
    )
    assert duplicate.status_code == 200
    progress = client.get(f"/api/goals/{goal_id}/progress")
    assert progress.status_code == 200
    assert progress.json()["completed"] + progress.json()["missed"] == 1

    chat = client.post("/api/chat", json={
        "message": "Why am I feeling stressed frequently?",
        "external_processing_consent": True,
    })
    assert chat.status_code == 200
    assert "does not establish" in chat.json()["answer"]
    assert chat.json()["data_basis"]["data_label"] == "PERSONAL DATA"
    conversations = client.get("/api/chat/conversations")
    assert conversations.status_code == 200
    assert len(conversations.json()) == 1
    conversation_id = conversations.json()[0]["id"]
    history = client.get(f"/api/chat/conversations/{conversation_id}")
    assert history.status_code == 200
    assert [message["role"] for message in history.json()["messages"]] == ["user", "assistant"]
    assert history.json()["messages"][0]["content"] == "Why am I feeling stressed frequently?"

    client.post("/api/auth/logout")
    second = TestClient(client.app)
    with second:
        second.post(
            "/api/auth/register",
            json={
                "name": "Other User",
                "email": "other-goal@example.com",
                "password": "test-password-456",
            },
        )
        assert second.get("/api/goals").json() == []
        assert second.get(f"/api/goals/{goal_id}/progress").status_code == 404
        assert second.get("/api/chat/conversations").json() == []
        assert second.get(f"/api/chat/conversations/{conversation_id}").status_code == 404


def test_gemini_client_uses_server_key_and_habit_summary(workspace, monkeypatch):
        server, _ = workspace
        monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
        captured = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return b'{"candidates":[{"content":{"parts":[{"text":"Try a small routine change."}]}}]}'

        def fake_urlopen(request, timeout):
            captured["request"] = request
            captured["timeout"] = timeout
            return FakeResponse()

        monkeypatch.setattr(server, "urlopen", fake_urlopen)
        reply = server.generate_gemini_reply(
            "What habit should I work on?",
            {
                "window_days": 30,
                "valid_observations": 12,
                "baselines": {"sleep": {"current": 6.5}},
                "patterns": [{"observation": "Sleep varied in the recent check-ins."}],
                "correlations": {},
                "data_limitations": "Only 12 valid observations.",
            },
            [],
            [{"role": "user", "content": "What habit should I work on?"}],
        )
        assert reply == "Try a small routine change."
        assert captured["request"].get_header("X-goog-api-key") == "test-only-key"
        assert captured["timeout"] == 30
        assert "Sleep varied in the recent check-ins." in captured["request"].data.decode("utf-8")


def test_gemini_provider_error_is_specific_and_redacts_key(workspace, monkeypatch):
        server, _ = workspace
        monkeypatch.setenv("GEMINI_API_KEY", "never-show-this-key")
        response_body = json.dumps({
            "error": {
                "message": "models/gemini-3.5-flash-lite is unavailable for generateContent"
            }
        }).encode("utf-8")

        def fake_urlopen(_request, timeout):
            raise server.HTTPError(
                "https://generativelanguage.googleapis.com/",
                404,
                "Not Found",
                {},
                io.BytesIO(response_body),
            )

        monkeypatch.setattr(server, "urlopen", fake_urlopen)
        with pytest.raises(server.HTTPException) as error:
            server.generate_gemini_reply(
                "What next?",
                {"window_days": 30, "valid_observations": 0},
                [],
                [{"role": "user", "content": "What next?"}],
            )
        assert error.value.status_code == 502
        assert "unavailable for generateContent" in error.value.detail
        assert "never-show-this-key" not in error.value.detail


def test_chat_returns_clear_error_when_gemini_is_not_configured(workspace, monkeypatch):
        server, client = workspace
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        client.post(
            "/api/auth/register",
            json={
                "name": "No AI User",
                "email": "no-ai@example.com",
                "password": "test-password-123",
            },
        )
        response = client.post("/api/chat", json={"message": "What should I improve?"})
        assert response.status_code == 200
        assert response.json()["answer"]
        response = client.post(
            "/api/chat/generate",
            json={
                "message": "What should I improve?",
                "context": {"findings": []},
                "external_processing_consent": True,
            },
        )
        assert response.status_code == 503
        assert "GEMINI_API_KEY" in response.json()["detail"]


def test_external_chat_endpoint_requires_explicit_consent(workspace, monkeypatch):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Consent User", "email": "ai-consent@example.com", "password": "test-password-123"},
    )
    response = client.post(
        "/api/chat/generate",
        json={"message": "Summarize my results", "context": {"findings": []}},
    )
    assert response.status_code == 400
    assert "explicit consent" in response.json()["detail"]


def test_external_chat_uses_only_supplied_summary_and_does_not_store(workspace, monkeypatch):
    server, client = workspace
    captured = {}
    client.post(
        "/api/auth/register",
        json={"name": "External AI User", "email": "external-ai@example.com", "password": "test-password-123"},
    )

    def fake_reply(message, summary, goals, history, provided_context=None):
        captured.update({
            "message": message,
            "summary": summary,
            "goals": goals,
            "history": history,
            "provided_context": provided_context,
        })
        return "Grounded test reply."

    monkeypatch.setattr(server, "generate_gemini_reply", fake_reply)
    response = client.post(
        "/api/chat/generate",
        json={
            "message": "What do these results mean?",
            "context": {"findings": [{"habit": "screen time", "adjusted_p_value": 0.2}]},
            "external_processing_consent": True,
        },
    )
    assert response.status_code == 200
    assert response.json()["answer"] == "Grounded test reply."
    assert captured["provided_context"]["findings"][0]["adjusted_p_value"] == 0.2
    assert captured["history"] == [{"role": "user", "content": "What do these results mean?"}]
    assert client.get("/api/chat/conversations").json() == []


def test_feature_engineering_uses_real_records_only(workspace):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={
            "name": "Feature User",
            "email": "features@example.com",
            "password": "test-password-123",
        },
    )
    today = dt.date.today()
    for offset in range(14):
        client.post(
            "/api/checkin",
            json={
                "d": (today - dt.timedelta(days=13 - offset)).isoformat(),
                "mood": 3 + (offset % 2),
                "anx": 2,
                "sleep": 7.5 - (0.25 if offset % 3 == 0 else 0),
                "sq": 2,
                "stress": 3,
                "act": 20 + offset * 3,
                "screen": 5 if offset % 2 else 3,
                "soc": 1,
                "caf": 2,
            },
        )
    response = client.get("/api/habit/features", params={"window": 30})
    assert response.status_code == 200
    body = response.json()
    assert body["data_label"] == "PERSONAL DATA"
    assert len(body["daily"]) == 14
    assert "recorded" in body["daily"][0]
    assert "derived" in body["daily"][0]
    assert body["summary"]["valid_observations"] == 14
    assert "correlations" in body["summary"]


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
    assert body["evidence_safeguards"]["benjamini_hochberg"]["family"] == {
        "scope": "one user, one outcome, one analysis window",
        "outcome": "mood",
        "window_days": 30,
        "factors": ["sleep", "stress", "act", "screen", "soc", "caf"],
    }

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
    assert "SERVER_INSIGHTS?.status!=='ok'" in html
    assert "gender:'Not specified'" not in html
    assert "age:30" not in html


def test_frontend_exposes_experiment_and_gated_pilot_flows(workspace):
    _, client = workspace
    html = client.get("/").text

    assert "async function createExperiment()" in html
    assert "async function recordExperimentAdherence(" in html
    assert "fetch('/api/experiments'" in html
    assert ".experimentFields input,.experimentFields select,.experimentFields textarea" in html
    assert "font:500 16px/1.45 Inter" in html
    assert "class=\"card experimentCard\"" in html
    assert "class=\"experimentStatus\"" in html
    assert "fetch('/api/pilot/config')" in html
    assert "async function submitPilotConsent()" in html
    assert "async function getQueuedCheckins()" in html
    assert "async function clearQueuedCheckins()" in html
    assert "sendPilotEvent('offline_sync_completed'" in html
    assert "addEventListener('appinstalled'" in html
    assert "Pilot participation is optional" in html
    assert ".pilotLayout" in html
    assert ".pilotNotice" in html
    assert ".pilotConsentText" in html
    assert "class=\"card pilotCard\"" in html
    assert "Enrollment is not open" in html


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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mood", 6),
        ("anx", 0),
        ("sleep", 15),
        ("sq", 4),
        ("stress", 0),
        ("act", 1441),
        ("screen", 25),
        ("soc", 6),
        ("caf", 16),
    ],
)
def test_checkin_rejects_out_of_range_values(workspace, field, value):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Range User", "email": "range@example.com", "password": "test-password-123"},
    )
    payload = {
        "mood": 4, "anx": 2, "sleep": 7, "sq": 2, "stress": 3,
        "act": 30, "screen": 4, "soc": 1, "caf": 1,
    }
    payload[field] = value
    assert client.post("/api/checkin", json=payload).status_code == 422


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


def test_partial_checkin_preserves_missing_values_and_context(workspace):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Partial User", "email": "partial@example.com", "password": "test-password-123"},
    )
    day = dt.date.today().isoformat()
    response = client.post(
        "/api/checkin",
        json={"d": day, "mood": 4, "energy": 3, "context_tags": ["illness", "travel"]},
    )
    assert response.status_code == 200
    assert response.json()["complete_days"] == 0
    record = client.get("/api/state").json()[0]
    assert record["mood"] == 4
    assert record["energy"] == 3
    assert record["sleep"] is None
    assert record["context_tags"] == ["illness", "travel"]
    assert record["context_recorded"] is True
    update = client.post("/api/checkin", json={"d": day, "sleep": 7.25})
    assert update.status_code == 200
    record = client.get("/api/state").json()[0]
    assert record["mood"] == 4
    assert record["energy"] == 3
    assert record["sleep"] == 7.25
    assert record["context_tags"] == ["illness", "travel"]
    exported = client.get("/api/export").json()
    assert exported["export_version"] == 2
    assert exported["checkins"][0]["energy"] == 3
    assert exported["checkins"][0]["sleep"] == 7.25
    assert exported["checkins"][0]["context_tags"] == ["illness", "travel"]


def test_checkin_requires_at_least_one_recorded_value(workspace):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Empty User", "email": "empty@example.com", "password": "test-password-123"},
    )
    response = client.post("/api/checkin", json={"context_tags": ["illness"]})
    assert response.status_code == 422


def test_export_contains_only_authenticated_users_personal_data(workspace):
    server, client = workspace
    client.post(
        "/api/auth/register",
        json={
            "name": "Export A",
            "email": "export-a@example.com",
            "password": "test-password-123",
        },
    )
    client.post(
        "/api/checkin",
        json={
            "d": dt.date.today().isoformat(),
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
    start = dt.date.today() + dt.timedelta(days=1)
    client.post(
        "/api/experiments",
        json={
            "factor": "sleep",
            "outcome": "mood",
            "direction": 1,
            "plan": "Increase sleep by 30 minutes",
            "start_day": start.isoformat(),
            "days": 14,
            "seed": 42,
        },
    )

    client.post("/api/auth/logout")
    client.post(
        "/api/auth/register",
        json={
            "name": "Export B",
            "email": "export-b@example.com",
            "password": "test-password-456",
        },
    )
    exported = client.get("/api/export")
    assert exported.status_code == 200
    body = exported.json()
    assert body["export_version"] == 2
    assert body["checkins"] == []
    assert body["checkin_history"] == []
    assert body["experiments"] == []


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


def test_pcmci_diagnostics_report_sufficiency_missingness_and_causality():
    import numpy as np
    import pandas as pd
    import engine

    rng = np.random.default_rng(81427)
    frame = pd.DataFrame(
        rng.normal(size=(40, len(engine.COLS))),
        columns=engine.COLS,
    )
    frame.loc[3, "sleep"] = np.nan
    frame["mood"] = 0.35 * frame["sleep"].shift(1).fillna(frame["sleep"].mean()) + rng.normal(scale=0.2, size=40)

    diagnostics = engine.pcmci_diagnostics(frame)

    assert diagnostics["status"] == "eligible"
    assert diagnostics["complete_rows"] == 39
    assert diagnostics["missing_fraction"] == 0.0031
    assert diagnostics["constant_columns"] == []
    assert diagnostics["tau_max"] == 2
    assert "no causal conclusion" in diagnostics["interpretation"]
    assert diagnostics["multiple_testing"] == {
        "method": "Benjamini-Yekutieli",
        "q": 0.10,
        "family": "all directed non-self edges across tested lags",
    }


def test_pcmci_edges_apply_by_correction_over_the_full_lagged_family(monkeypatch):
    import numpy as np
    import pandas as pd
    import engine

    class FakePCMCI:
        def __init__(self, dataframe, cond_ind_test, verbosity):
            self.variable_count = len(engine.COLS)

        def run_pcmci(self, **kwargs):
            p_values = np.ones((self.variable_count, self.variable_count, 3))
            strengths = np.zeros_like(p_values)
            p_values[1, 6, 1] = 0.0001
            strengths[1, 6, 1] = 0.7
            p_values[2, 6, 1] = 0.02
            strengths[2, 6, 1] = 0.3
            return {"p_matrix": p_values, "val_matrix": strengths}

    monkeypatch.setattr(engine, "PCMCI", FakePCMCI)
    frame = pd.DataFrame(
        np.random.default_rng(42).normal(size=(40, len(engine.COLS))),
        columns=engine.COLS,
    )

    edges = engine.pcmci_edges(frame)

    assert edges == [
        {"source": "sleep", "target": "mood", "lag": 1, "strength": 0.7}
    ]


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
    assert "Analytical Normal posterior" in diagnostics["posterior_diagnostics"]
    assert "Markov-chain convergence" in diagnostics["posterior_diagnostics"]
    assert "Observational associations only" in diagnostics["causal_claim"]


def test_longitudinal_posterior_diagnostics_and_prior_sensitivity():
    import numpy as np
    import pandas as pd
    import engine

    rng = np.random.default_rng(81427)
    frame = pd.DataFrame(
        rng.normal(size=(36, len(engine.COLS))),
        columns=engine.COLS,
    )
    frame["mood"] = (
        0.35 * frame["sleep"]
        - 0.25 * frame["stress"]
        + 0.20 * frame["act"]
        + rng.normal(scale=0.25, size=len(frame))
    )
    prior = (np.zeros(len(engine.FK) + 1), np.ones(len(engine.FK) + 1))

    diagnostics = engine.longitudinal_posterior_diagnostics(frame, "mood", prior)
    sensitivity = diagnostics["prior_sensitivity"]

    assert diagnostics["status"] == "ok"
    assert diagnostics["complete_rows"] == 36
    assert diagnostics["convergence"] == "not_applicable_analytical_normal_posterior"
    assert set(diagnostics["credible_interval_widths"]) == set(engine.FK)
    assert sensitivity["status"] == "ok"
    assert set(sensitivity["estimates"]) == {"0.25", "1.0", "4.0"}
    assert sensitivity["maximum_interval_midpoint_shift"] >= 0


def test_experiment_schedule_is_balanced_seeded_and_odd_safe():
    import engine

    schedule = engine.experiment_schedule(42, 81427)
    assert len(schedule) == 42
    assert sum(schedule) == 21
    assert schedule == engine.experiment_schedule(42, 81427)
    odd = engine.experiment_schedule(5, 42)
    assert len(odd) == 5
    assert sum(odd) in (2, 3)


def test_experiment_diagnostics_report_balance_missingness_and_carryover():
    import numpy as np
    import engine

    labels = [1, 1, 1, 0, 0, 0, 1, 0]
    outcomes = np.array([4.0, 4.2, np.nan, 3.0, 3.1, 3.2, 4.1, 3.4])
    diagnostics = engine.experiment_diagnostics(
        labels,
        outcomes,
        adherence={"2026-12-01": True, "2026-12-02": True, "2026-12-03": False},
    )

    assert diagnostics["status"] == "ok"
    assert diagnostics["allocation_balance"]["on"] == 4
    assert diagnostics["allocation_balance"]["off"] == 4
    assert diagnostics["valid_observations"] == 7
    assert diagnostics["missing_observations"] == 1
    assert diagnostics["adherence_percent"] == pytest.approx(66.7)
    assert diagnostics["carryover_risk"] in ("low", "high")


def test_permutation_test_is_reproducible_and_adjusted_p_uses_401():
    import engine

    first = engine.permutation_test([1, 0, 1, 0, 1, 0], [4, 2, 5, 1, 6, 3], B=400, seed=42)
    second = engine.permutation_test([1, 0, 1, 0, 1, 0], [4, 2, 5, 1, 6, 3], B=400, seed=42)
    assert first == second
    assert first["status"] == "ok"
    assert 1 / 401 <= first["p_value"] <= 401 / 401


def test_permutation_test_preserves_full_schedule_with_missing_outcomes():
    import engine

    labels = [1, 1, 1, 0, 0, 0]
    outcome = [2.0, float("nan"), 3.0, 5.0, float("nan"), 6.0]
    first = engine.permutation_test(labels, outcome, B=400, seed=42)
    second = engine.permutation_test(labels, outcome, B=400, seed=42)

    assert first == second
    assert first["status"] == "ok"
    assert first["permutation_scheme"] == "fixed_count_full_schedule"
    assert first["schedule_length"] == 6
    assert first["schedule_on_count"] == 3
    assert first["valid_observations"] == 4
    assert first["on_observations"] == first["off_observations"] == 2


def test_evidence_verdict_precedence():
    import engine

    assert engine.evidence_verdict(20) == "Too early to tell — keep logging."
    assert engine.evidence_verdict(
        21,
        metric_grade="C",
    ) == "Possible pattern — try a clearer measure."
    assert engine.evidence_verdict(
        21,
        interval_lo=-1.0,
        interval_hi=1.0,
    ) == "No clear link yet — could be chance."
    assert engine.evidence_verdict(
        21,
        interval_lo=-1.0,
        interval_hi=1.0,
        bh_flag=True,
    ) == "Likely linked — worth a 6-week test."
    assert engine.evidence_verdict(
        21,
        interval_lo=0.1,
        interval_hi=0.8,
        bh_flag=True,
        experiment={
            "status": "completed",
            "p_value": 0.01,
            "adherence_known": True,
            "adherence_percent": 80,
        },
    ) == "Your experiment showed a possible difference — results remain uncertain."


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
            "plan": "Increase sleep by 30 minutes",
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
    assert body["plan"] == "Increase sleep by 30 minutes"
    assert body["mde"] is None or isinstance(body["mde"], float)
    listed = client.get("/api/experiments")
    assert listed.status_code == 200
    assert listed.json()[0]["schedule"] == body["schedule"]
    assert listed.json()[0]["adherence"] == {}


def test_experiment_adherence_is_validated_and_overlaps_are_rejected(workspace):
    _, client = workspace
    client.post(
        "/api/auth/register",
        json={"name": "Adherence User", "email": "adherence@example.com", "password": "test-password-123"},
    )
    start = dt.date.today()
    experiment = client.post(
        "/api/experiments",
        json={
            "factor": "sleep", "outcome": "mood", "direction": 1,
            "plan": "Increase sleep by 30 minutes",
            "start_day": start.isoformat(), "days": 7, "seed": 42,
        },
    )
    assert experiment.status_code == 200
    experiment_id = experiment.json()["id"]

    record = {
        "day": start.isoformat(),
        "followed": True,
    }
    assert client.post(
        f"/api/experiments/{experiment_id}/adherence", json=record
    ).status_code == 200
    assert client.post(
        f"/api/experiments/{experiment_id}/adherence", json=record
    ).status_code == 409
    assert client.post(
        f"/api/experiments/{experiment_id}/adherence",
        json={"day": (start + dt.timedelta(days=1)).isoformat(), "followed": True},
    ).status_code == 400

    overlapping = client.post(
        "/api/experiments",
        json={
            "factor": "stress", "outcome": "mood", "direction": -1,
            "plan": "Reduce stress using a safe daily routine",
            "start_day": start.isoformat(), "days": 7, "seed": 43,
        },
    )
    assert overlapping.status_code == 409


def test_experiment_result_keeps_missing_schedule_positions(workspace):
    import pandas as pd

    server, _ = workspace
    start = dt.date.today() - dt.timedelta(days=8)
    end = start + dt.timedelta(days=5)
    days = pd.date_range(start, end, freq="D")
    frame = pd.DataFrame(
        {"mood": [2.0, float("nan"), 3.0, 5.0, float("nan"), 6.0]},
        index=days,
    )
    experiment = {
        "start_day": start.isoformat(),
        "end_day": end.isoformat(),
        "outcome": "mood",
        "schedule_json": "[1,1,1,0,0,0]",
        "adherence_json": json.dumps({day.date().isoformat(): True for day in days}),
        "random_seed": 42,
    }

    result = server.exp_result(experiment, frame)

    assert result["status"] == "completed"
    assert result["message"] == "Permutation result available; interpret it with adherence and missingness."
    assert result["permutation_scheme"] == "fixed_count_full_schedule"
    assert result["schedule_length"] == 6
    assert result["schedule_on_count"] == 3
    assert result["valid_observations"] == 4
    assert result["missing_observations"] == 2


def test_pwa_shell_routes_are_available(workspace):
    _, client = workspace
    manifest = client.get("/manifest.webmanifest")
    assert manifest.status_code == 200
    assert manifest.headers["content-type"].startswith("application/manifest+json")
    assert manifest.json()["display"] == "standalone"
    assert manifest.json()["start_url"] == "/"
    assert manifest.json()["scope"] == "/"

    worker = client.get("/sw.js")
    assert worker.status_code == 200
    assert 'CACHE_NAME = "habitlens-shell-v5"' in worker.text
    assert 'if (url.pathname === "/sw.js") return;' in worker.text
    assert 'if (url.pathname === "/")' in worker.text
    assert 'url.pathname.startsWith("/api/")' in worker.text
    assert '"This API is unavailable offline."' in worker.text

    icon = client.get("/pwa-icon.svg")
    assert icon.status_code == 200
    assert "image/svg+xml" in icon.headers["content-type"]

    html = client.get("/")
    assert "/manifest.webmanifest" in html.text
    assert "/sw.js" in html.text
    assert 'name="viewport"' in html.text
    assert 'name="theme-color"' in html.text
    assert "indexedDB" in html.text
    assert "aria-live=\"polite\"" in html.text
    assert "exportPersonalData" in html.text
    assert "deletePersonalAccount" in html.text


def test_pilot_consent_events_and_status(workspace, monkeypatch):
    _, client = workspace
    monkeypatch.setenv("BH_PILOT_CONSENT_TEXT", "Approved test consent notice")
    monkeypatch.setenv("BH_PILOT_CONSENT_VERSION", "pilot-test-v1")
    client.post(
        "/api/auth/register",
        json={"name": "Pilot User", "email": "pilot@example.com", "password": "test-password-123"},
    )
    assert client.get("/api/pilot/config").json() == {
        "enabled": True,
        "consent_text": "Approved test consent notice",
        "consent_version": "pilot-test-v1",
    }
    assert client.post(
        "/api/pilot/events",
        json={"event_type": "onboarding", "metadata": {"step": "before-consent"}},
    ).status_code == 403
    consent = client.post(
        "/api/pilot/consent",
        json={"consented": True, "consent_version": "pilot-test-v1"},
    )
    assert consent.status_code == 200
    assert consent.json()["consented"] is True

    event = client.post(
        "/api/pilot/events",
        json={"event_type": "onboarding", "metadata": {"step": "consent"}},
    )
    assert event.status_code == 200

    for event_type in ("pwa_installed", "offline_sync_completed"):
        assert client.post(
            "/api/pilot/events",
            json={"event_type": event_type, "metadata": {}},
        ).status_code == 200

    status = client.get("/api/pilot/status")
    assert status.status_code == 200
    body = status.json()
    assert body["pilot_status"] == "framework_ready_not_recruiting"
    assert body["real_user_results"] is False
    assert body["pilot_event_count"] == 3
    assert {event["event_type"] for event in body["pilot_event_types"]} == {
        "onboarding",
        "offline_sync_completed",
        "pwa_installed",
    }
    assert body["consent"]["consent_version"] == "pilot-test-v1"


def test_pilot_consent_is_disabled_until_configuration_is_present(workspace, monkeypatch):
    _, client = workspace
    monkeypatch.delenv("BH_PILOT_CONSENT_TEXT", raising=False)
    monkeypatch.delenv("BH_PILOT_CONSENT_VERSION", raising=False)
    client.post(
        "/api/auth/register",
        json={"name": "Pilot Disabled", "email": "pilot-disabled@example.com", "password": "test-password-123"},
    )

    configuration = client.get("/api/pilot/config")
    assert configuration.status_code == 200
    assert configuration.json() == {
        "enabled": False,
        "consent_text": "",
        "consent_version": None,
    }
    response = client.post(
        "/api/pilot/consent",
        json={"consented": True, "consent_version": "pilot-v1"},
    )
    assert response.status_code == 503


def test_pilot_consented_account_cannot_send_chat_to_external_ai(workspace, monkeypatch):
    server, client = workspace
    monkeypatch.setenv("BH_PILOT_CONSENT_TEXT", "Approved test consent notice")
    monkeypatch.setenv("BH_PILOT_CONSENT_VERSION", "pilot-test-v1")
    registration = client.post(
        "/api/auth/register",
        json={"name": "Pilot User", "email": "pilot-chat@example.com", "password": "test-password-123"},
    )
    assert registration.status_code == 200
    consent = client.post(
        "/api/pilot/consent",
        json={"consented": True, "consent_version": "pilot-test-v1"},
    )
    assert consent.status_code == 200

    def reject_if_called(*args, **kwargs):
        raise AssertionError("Gemini must not be called for a pilot-consented account")

    monkeypatch.setattr(server, "generate_gemini_reply", reject_if_called)
    for path, body in (
        ("/api/chat/generate", {
            "message": "Explain photosynthesis",
            "context": {},
            "external_processing_consent": True,
        }),
        ("/api/chat", {
            "message": "Explain photosynthesis",
            "external_processing_consent": True,
        }),
    ):
        response = client.post(path, json=body)
        assert response.status_code == 403
        assert "disabled for pilot-consented accounts" in response.json()["detail"]


def test_pilot_consented_account_cannot_send_chat_to_external_ai(workspace, monkeypatch):
    server, client = workspace
    monkeypatch.setenv("BH_PILOT_CONSENT_TEXT", "Approved test consent notice")
    monkeypatch.setenv("BH_PILOT_CONSENT_VERSION", "pilot-test-v1")
    registration = client.post(
        "/api/auth/register",
        json={"name": "Pilot User", "email": "pilot-chat@example.com", "password": "test-password-123"},
    )
    assert registration.status_code == 200
    consent = client.post(
        "/api/pilot/consent",
        json={"consented": True, "consent_version": "pilot-test-v1"},
    )
    assert consent.status_code == 200

    def reject_if_called(*args, **kwargs):
        raise AssertionError("Gemini must not be called for a pilot-consented account")

    monkeypatch.setattr(server, "generate_gemini_reply", reject_if_called)
    for path, body in (
        ("/api/chat/generate", {
            "message": "Explain photosynthesis",
            "context": {},
            "external_processing_consent": True,
        }),
        ("/api/chat", {
            "message": "Explain photosynthesis",
            "external_processing_consent": True,
        }),
    ):
        response = client.post(path, json=body)
        assert response.status_code == 403
        assert "disabled for pilot-consented accounts" in response.json()["detail"]


def test_withdrawing_pilot_consent_stops_new_events_and_keeps_history(workspace, monkeypatch):
    _, client = workspace
    monkeypatch.setenv("BH_PILOT_CONSENT_TEXT", "Approved test consent notice")
    monkeypatch.setenv("BH_PILOT_CONSENT_VERSION", "pilot-test-v1")
    client.post(
        "/api/auth/register",
        json={"name": "Pilot Withdraw", "email": "pilot-withdraw@example.com", "password": "test-password-123"},
    )
    assert client.post(
        "/api/pilot/consent",
        json={"consented": True, "consent_version": "pilot-test-v1"},
    ).status_code == 200
    assert client.post(
        "/api/pilot/events",
        json={"event_type": "onboarding", "metadata": {}},
    ).status_code == 200

    withdrawal = client.delete("/api/pilot/consent")
    assert withdrawal.status_code == 200
    assert withdrawal.json()["consented"] is False
    assert client.post(
        "/api/pilot/events",
        json={"event_type": "checkin_completed", "metadata": {}},
    ).status_code == 403
    status = client.get("/api/pilot/status").json()
    assert status["consent"]["consented"] == 0
    assert status["pilot_event_count"] == 1


def test_pilot_consent_rejects_stale_notice_version(workspace, monkeypatch):
    _, client = workspace
    monkeypatch.setenv("BH_PILOT_CONSENT_TEXT", "Approved test consent notice")
    monkeypatch.setenv("BH_PILOT_CONSENT_VERSION", "pilot-v2")
    client.post(
        "/api/auth/register",
        json={"name": "Pilot Version", "email": "pilot-version@example.com", "password": "test-password-123"},
    )

    response = client.post(
        "/api/pilot/consent",
        json={"consented": True, "consent_version": "pilot-v1"},
    )
    assert response.status_code == 409


def test_consented_pilot_tracks_checkins_experiments_and_adherence(workspace, monkeypatch):
    _, client = workspace
    monkeypatch.setenv("BH_PILOT_CONSENT_TEXT", "Approved test consent notice")
    monkeypatch.setenv("BH_PILOT_CONSENT_VERSION", "pilot-test-v1")
    client.post(
        "/api/auth/register",
        json={"name": "Pilot Tracking", "email": "pilot-tracking@example.com", "password": "test-password-123"},
    )
    assert client.post(
        "/api/pilot/consent",
        json={"consented": True, "consent_version": "pilot-test-v1"},
    ).status_code == 200
    assert client.post(
        "/api/checkin",
        json={
            "mood": 4, "anx": 2, "sleep": 7.5, "sq": 3, "stress": 3,
            "act": 45, "screen": 3, "soc": 2, "caf": 1,
        },
    ).status_code == 200

    start = dt.date.today()
    experiment = client.post(
        "/api/experiments",
        json={
            "factor": "sleep", "outcome": "mood", "direction": 1,
            "plan": "Increase sleep by 30 minutes",
            "start_day": start.isoformat(), "days": 7, "seed": 42,
        },
    )
    assert experiment.status_code == 200
    experiment_id = experiment.json()["id"]
    assert client.post(
        f"/api/experiments/{experiment_id}/adherence",
        json={"day": start.isoformat(), "followed": True},
    ).status_code == 200
    assert client.get("/api/export").status_code == 200

    events = client.get("/api/pilot/status").json()["pilot_event_types"]
    assert {event["event_type"]: event["count"] for event in events} == {
        "checkin_completed": 1,
        "experiment_adherence": 1,
        "experiment_started": 1,
    }


def test_delete_user_purges_pilot_and_history_records(workspace, monkeypatch):
    server, client = workspace
    monkeypatch.setenv("BH_PILOT_CONSENT_TEXT", "Approved test consent notice")
    monkeypatch.setenv("BH_PILOT_CONSENT_VERSION", "pilot-test-v1")
    client.post(
        "/api/auth/register",
        json={"name": "Delete Pilot", "email": "delete-pilot@example.com", "password": "test-password-123"},
    )
    client.post("/api/pilot/consent", json={"consented": True, "consent_version": "pilot-test-v1"})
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
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_same_origin_mutation_is_allowed(workspace):
    _, client = workspace
    response = client.post(
        "/api/auth/register",
        headers={"Origin": "http://testserver"},
        json={"name": "Same Origin", "email": "same-origin@example.com", "password": "test-password-123"},
    )
    assert response.status_code == 200


def test_rate_limit_rejection_includes_security_headers(workspace):
    _, client = workspace
    payload = {"email": "missing@example.com", "password": "no-such-password"}
    for _ in range(10):
        assert client.post("/api/auth/login", json=payload).status_code == 401

    limited = client.post("/api/auth/login", json=payload)
    assert limited.status_code == 429
    assert limited.headers["X-Frame-Options"] == "DENY"
    assert limited.headers["X-Content-Type-Options"] == "nosniff"


def test_benjamini_hochberg_known_example():
    import engine

    result = engine.benjamini_hochberg([0.01, 0.04, 0.03, 0.20], q=0.10)
    assert result["hypotheses"] == 4
    assert result["largest_qualifying_rank"] == 3
    assert result["flags"] == [True, True, True, False]
    assert result["adjusted_p_values"] == pytest.approx([0.04, 0.0533333333, 0.0533333333, 0.2])


def test_block_bootstrap_sensitivity_compares_three_block_lengths(monkeypatch):
    import numpy as np
    import pandas as pd
    import engine

    rng = np.random.default_rng(81427)
    frame = pd.DataFrame(
        rng.normal(size=(36, len(engine.COLS))),
        columns=engine.COLS,
    )
    prior = (np.zeros(len(engine.FK) + 1), np.ones(len(engine.FK) + 1))

    monkeypatch.setattr(
        engine,
        "effects",
        lambda sample, outcome, prior: {
            "sleep": {
                "raw": float(sample["sleep"].mean()),
                "b": float(sample["sleep"].mean()),
            }
        },
    )
    sensitivity = engine.block_bootstrap_sensitivity(
        frame,
        "mood",
        "sleep",
        prior,
        blocks=(3, 5, 7),
        B=20,
        seed=19,
    )

    assert sensitivity["status"] == "ok"
    assert sensitivity["blocks"] == [3, 5, 7]
    assert sensitivity["refits_per_block"] == 20
    assert len(sensitivity["results"]) == 3


def test_block_bootstrap_success_is_reproducible_and_insufficient_data_is_safe(monkeypatch):
    import engine
    import numpy as np
    import pandas as pd

    insufficient = engine.block_bootstrap_effect(
        pd.DataFrame(),
        "mood",
        "sleep",
        (np.zeros(len(engine.FK)), np.ones(len(engine.FK))),
    )
    assert insufficient["status"] == "insufficient_data"

    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        rng.normal(size=(36, len(engine.COLS))),
        columns=engine.COLS,
    )
    frame["mood"] = 0.3 * frame["sleep"] - 0.2 * frame["stress"] + rng.normal(size=36)
    prior = (np.zeros(len(engine.FK) + 1), np.ones(len(engine.FK) + 1))
    monkeypatch.setattr(
        engine,
        "effects",
        lambda sample, outcome, prior: {
            "sleep": {
                "raw": float(sample["sleep"].mean()),
                "b": float(sample["sleep"].mean()),
            }
        },
    )
    first = engine.block_bootstrap_effect(
        frame, "mood", "sleep", prior, block=5, B=20, seed=19
    )
    second = engine.block_bootstrap_effect(
        frame, "mood", "sleep", prior, block=5, B=20, seed=19
    )
    assert first == second
    assert first["status"] == "ok"
    assert first["block"] == 5
    assert first["refits"] == 20
    assert first["valid_refits"] >= 10
