import feature_engineering


def test_daily_features_preserve_missing_values_and_calendar_gaps():
    rows = feature_engineering.daily_features([
        {
            "d": "2026-01-01",
            "mood": 3,
            "energy": 4,
            "sleep": 7,
            "act": None,
            "context_tags": None,
        },
        {
            "d": "2026-01-02",
            "mood": 1,
            "energy": 2,
            "sleep": 6,
            "act": 30,
            "context_tags": ["illness"],
        },
        {
            "d": "2026-01-04",
            "mood": 4,
            "energy": 3,
            "sleep": 8,
            "act": 45,
        },
    ])

    assert rows[0]["recorded"]["energy"] == 4
    assert rows[0]["derived"]["activity_target_met"] is None
    assert rows[0]["derived"]["context_recorded"] is False
    assert rows[1]["derived"]["sleep_change_hours"] == -1
    assert rows[1]["derived"]["mood_drop"] is True
    assert rows[1]["derived"]["activity_change_minutes"] is None
    assert rows[1]["derived"]["context_tags"] == ["illness"]
    assert rows[2]["derived"]["sleep_change_hours"] is None
    assert rows[2]["derived"]["activity_change_minutes"] is None
    assert rows[2]["derived"]["mood_drop"] is None
