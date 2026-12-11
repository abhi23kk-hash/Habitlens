"""Derived habit features calculated only from real or explicitly demo check-ins."""

import json
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd


FACTOR_KEYS = ("sleep", "stress", "act", "screen", "soc", "caf", "mood", "anx", "energy")
CONTEXT_TAGS = {"illness", "unusual_stress", "travel", "alcohol", "late_work", "other"}


def daily_features(records):
    """Create derived fields without creating or duplicating observations."""
    if not records:
        return []
    frame = pd.DataFrame(records).copy()
    if "d" in frame:
        frame["day"] = pd.to_datetime(frame["d"])
    elif "day" in frame:
        frame["day"] = pd.to_datetime(frame["day"])
    else:
        return []
    frame = frame.sort_values("day").reset_index(drop=True)

    for key in FACTOR_KEYS:
        if key not in frame:
            frame[key] = np.nan

    adjacent_days = frame["day"].diff().eq(pd.Timedelta(days=1))
    frame["sleep_change"] = frame["sleep"].diff().where(adjacent_days)
    frame["activity_change"] = frame["act"].diff().where(
        adjacent_days & frame["act"].notna() & frame["act"].shift().notna()
    )
    frame["screen_change"] = frame["screen"].diff().where(
        adjacent_days & frame["screen"].notna() & frame["screen"].shift().notna()
    )
    frame["sleep_consistent"] = frame["sleep_change"].abs().le(1).where(frame["sleep_change"].notna())
    frame["sleep_below_7"] = frame["sleep"].lt(7).where(frame["sleep"].notna())
    frame["activity_met"] = frame["act"].ge(30).where(frame["act"].notna())
    frame["screen_low"] = frame["screen"].le(3).where(frame["screen"].notna())
    frame["social_active"] = frame["soc"].ge(1).where(frame["soc"].notna())
    frame["mood_drop"] = frame["mood"].diff().lt(-1).where(adjacent_days & frame["mood"].notna() & frame["mood"].shift().notna())
    frame["anxiety_spike"] = frame["anx"].diff().gt(1).where(adjacent_days & frame["anx"].notna() & frame["anx"].shift().notna())
    frame["stress_spike"] = frame["stress"].diff().gt(1).where(adjacent_days & frame["stress"].notna() & frame["stress"].shift().notna())
    frame["caffeine_late_proxy"] = frame["caf"].ge(3).where(frame["caf"].notna())
    frame["weekday"] = frame["day"].dt.day_of_week
    frame["weekend"] = frame["weekday"].ge(5)

    # Preserve each original observation and only add explicit derived fields.
    output = []
    for _, row in frame.iterrows():
        raw_context = row.get("context_tags")
        if (
            raw_context is not None
            and not isinstance(raw_context, (list, str))
            and pd.api.types.is_scalar(raw_context)
            and pd.isna(raw_context)
        ):
            raw_context = None
        if isinstance(raw_context, str):
            try:
                raw_context = json.loads(raw_context)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid context tags for {row['day'].date().isoformat()}") from error
        if raw_context is not None and (
            not isinstance(raw_context, list)
            or any(tag not in CONTEXT_TAGS for tag in raw_context)
        ):
            raise ValueError(f"Invalid context tags for {row['day'].date().isoformat()}")
        item = {
            "d": row["day"].date().isoformat(),
            "recorded": {
                key: None if pd.isna(row[key]) else float(row[key])
                for key in FACTOR_KEYS
            },
            "derived": {
                "sleep_change_hours": None if pd.isna(row["sleep_change"]) else round(float(row["sleep_change"]), 2),
                "activity_change_minutes": None if pd.isna(row["activity_change"]) else round(float(row["activity_change"]), 1),
                "screen_change_hours": None if pd.isna(row["screen_change"]) else round(float(row["screen_change"]), 2),
                "sleep_consistent": None if pd.isna(row["sleep_consistent"]) else bool(row["sleep_consistent"]),
                "mood_drop": None if pd.isna(row["mood_drop"]) else bool(row["mood_drop"]),
                "anxiety_spike": None if pd.isna(row["anxiety_spike"]) else bool(row["anxiety_spike"]),
                "stress_spike": None if pd.isna(row["stress_spike"]) else bool(row["stress_spike"]),
                "weekday": "weekend" if bool(row["weekend"]) else "weekday",
                "context_tags": raw_context,
                "context_recorded": raw_context is not None,
            },
        }
        for key in ("sleep_below_7", "activity_met", "screen_low", "social_active", "caffeine_late_proxy"):
            item["derived"][{
                "sleep_below_7": "sleep_below_7_hours",
                "activity_met": "activity_target_met",
                "screen_low": "screen_target_met",
                "social_active": "social_contact_recorded",
                "caffeine_late_proxy": "caffeine_high",
            }[key]] = None if pd.isna(row[key]) else bool(row[key])
        output.append(item)
    return output


def _mean(series):
    values = series.dropna()
    return float(values.mean()) if len(values) else None


def _trend(series):
    values = series.dropna()
    if len(values) < 14:
        return "insufficient_data"
    first = float(values.iloc[:7].mean())
    last = float(values.iloc[-7:].mean())
    delta = last - first
    if abs(delta) < 0.15:
        return "stable"
    return "improving" if delta > 0 else "declining"


def behavioural_summary(records, window=30):
    """Summarize stable averages, variations, trends, weekday differences, and correlations."""
    if not records:
        return {
            "status": "no_data",
            "valid_observations": 0,
            "patterns": [],
        }
    frame = pd.DataFrame(records).copy()
    if "d" in frame:
        frame["day"] = pd.to_datetime(frame["d"])
    elif "day" in frame:
        frame["day"] = pd.to_datetime(frame["day"])
    frame = frame.sort_values("day").tail(window).reset_index(drop=True)
    patterns = []

    metrics = {
        "sleep": ("Sleep duration", "hours"),
        "act": ("Physical activity", "recorded minutes"),
        "screen": ("Recreational screen time", "hours"),
        "soc": ("Social interaction", "level"),
        "stress": ("Stress", "1-5 level"),
        "mood": ("Mood", "1-5 level"),
        "anx": ("Anxiety", "1-5 level"),
        "energy": ("Energy", "1-5 level"),
        "caf": ("Caffeine", "recorded cups"),
    }
    for key in metrics:
        if key not in frame:
            frame[key] = np.nan

    baselines = {}
    for key, (label, unit) in metrics.items():
        valid = frame[key].dropna()
        if not valid.empty:
            baselines[key] = {
                "label": label,
                "unit": unit,
                "current": round(_mean(valid.tail(7)), 2) if len(valid.tail(7)) else None,
                "previous_7_day_average": round(_mean(valid.tail(14).head(7)), 2) if len(valid) >= 14 else None,
                "previous_30_day_average": round(_mean(valid.tail(30)), 2) if len(valid) else None,
                "variation": round(float(valid.std(ddof=1)), 2) if len(valid) >= 2 else 0,
                "valid_observations": int(len(valid)),
                "trend": _trend(valid),
            }

    sleep = frame["sleep"].dropna()
    if len(sleep) >= 7:
        consistency = float(sleep.tail(7).std(ddof=1))
        if consistency <= 0.75:
            patterns.append({
                "habit": "sleep_schedule",
                "kind": "positive",
                "observation": f"Sleep duration was relatively consistent over the latest 7 valid days (variation {consistency:.2f} hours).",
                "evidence_observations": int(len(sleep.tail(7))),
                "confidence": "moderate" if len(sleep) >= 21 else "low",
            })
        elif consistency >= 1.5:
            patterns.append({
                "habit": "sleep_schedule",
                "kind": "negative",
                "observation": f"Sleep duration varied substantially over the latest 7 valid days (variation {consistency:.2f} hours).",
                "evidence_observations": int(len(sleep.tail(7))),
                "confidence": "moderate" if len(sleep) >= 21 else "low",
            })

    screen = frame["screen"].dropna()
    if len(screen) >= 7:
        recent = float(screen.tail(7).mean())
        if recent >= 5:
            patterns.append({
                "habit": "screen_time",
                "kind": "negative",
                "observation": f"Recreational screen time averaged {recent:.1f} hours/day over the latest 7 valid days.",
                "evidence_observations": int(len(screen.tail(7))),
                "confidence": "moderate" if len(screen) >= 21 else "low",
            })

    activity = frame["act"].dropna()
    if len(activity) >= 7:
        met_days = int(activity.tail(14).ge(30).sum())
        patterns.append({
            "habit": "physical_activity",
            "kind": "positive" if met_days >= 7 else "negative",
            "observation": f"The activity target was met on {met_days} of the latest {len(activity.tail(14))} valid days.",
            "evidence_observations": int(len(activity.tail(14))),
            "confidence": "moderate" if len(activity) >= 21 else "low",
        })

    # Correlations are only descriptive associations.
    correlations = {}
    available = frame[["mood", "anx", "energy", "sleep", "stress", "act", "screen", "soc", "caf"]]
    if len(available.dropna(how="all")) >= 7:
        corr = available.corr()
        for source in ("sleep", "stress", "act", "screen", "soc", "caf"):
            for target in ("mood", "anx", "energy"):
                value = corr.loc[source, target] if source in corr.index and target in corr.columns else None
                if value is not None and abs(float(value)) >= 0.35:
                    correlations[f"{source}_vs_{target}"] = {
                        "correlation": round(float(value), 3),
                        "valid_observations": int(available[[source, target]].dropna().shape[0]),
                        "interpretation": "Descriptive association only; not causal.",
                    }

    weekday = {}
    if "d" in frame:
        frame["weekday"] = frame["day"].dt.weekday
        for key in ("sleep", "screen", "act", "mood", "anx", "energy", "stress"):
            weekday_rows = {}
            for name, mask in (("weekday", frame["weekday"] < 5), ("weekend", frame["weekday"] >= 5)):
                values = frame.loc[mask, key].dropna()
                if len(values):
                    weekday_rows[name] = {
                        "average": round(float(values.mean()), 2),
                        "valid_observations": int(len(values)),
                    }
            if weekday_rows:
                weekday[key] = weekday_rows

    return {
        "status": "ok",
        "valid_observations": int(len(frame.dropna(how="all").index)),
        "window_days": int(window),
        "baselines": baselines,
        "patterns": patterns,
        "correlations": correlations,
        "weekday_vs_weekend": weekday,
        "data_limitations": "Missing days are excluded, not counted as failures. Fewer observations reduce confidence.",
    }
