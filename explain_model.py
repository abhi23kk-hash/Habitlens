"""SHAP-compatible explanations using XGBoost native Tree SHAP contributions."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "artifacts" / "stress_xgb.joblib"
METRICS_PATH = HERE / "artifacts" / "stress_metrics.json"
DATA_PATH = HERE / "data" / "sleep_health_prepared.csv"


def load_pipeline():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Stress model artifact not found")
    return joblib.load(MODEL_PATH)


def load_metrics():
    if not METRICS_PATH.exists():
        raise FileNotFoundError("Stress metrics artifact not found")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def transformed_features(pipeline, rows):
    preprocessing = pipeline.named_steps["preprocessing"]
    transformed = preprocessing.transform(rows)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    feature_names = preprocessing.get_feature_names_out().tolist()
    return np.asarray(transformed), feature_names


def contributions(pipeline, rows):
    transformed, feature_names = transformed_features(pipeline, rows)
    booster = pipeline.named_steps["model"].get_booster()
    matrix = xgb.DMatrix(transformed)
    values = booster.predict(matrix, pred_contribs=True)
    return np.asarray(values), feature_names


def global_importance(limit=20):
    pipeline = load_pipeline()
    metrics = load_metrics()
    df = pd.read_csv(DATA_PATH)
    feature_columns = metrics["feature_columns"]
    rows = df[feature_columns].drop_duplicates()
    values, feature_names = contributions(pipeline, rows)
    feature_contributions = values[:, :-1]

    importance = np.abs(feature_contributions).mean(axis=0)
    ranked = sorted(
        (
            {
                "feature": name,
                "mean_absolute_shap": float(round(float(score), 6)),
            }
            for name, score in zip(feature_names, importance)
        ),
        key=lambda item: item["mean_absolute_shap"],
        reverse=True,
    )
    return {
        "method": "XGBoost native Tree SHAP",
        "target": "stress_level",
        "rows_explained": int(len(rows)),
        "importance": ranked[:limit],
        "disclaimer": "SHAP values describe the trained model's associations, not medical causation.",
    }


def predict_with_explanation(values):
    pipeline = load_pipeline()
    metrics = load_metrics()
    row = pd.DataFrame([values], columns=metrics["feature_columns"])
    prediction = float(pipeline.predict(row)[0])
    contribution_values, feature_names = contributions(pipeline, row)
    values_row = contribution_values[0]
    base_value = float(values_row[-1])
    reconstructed_prediction = float(base_value + np.sum(values_row[:-1]))
    additivity_error = float(abs(prediction - reconstructed_prediction))

    ranked = sorted(
        (
            {
                "feature": name,
                "shap_value": float(round(float(value), 6)),
            }
            for name, value in zip(feature_names, values_row[:-1])
        ),
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )
    return {
        "method": "XGBoost native Tree SHAP",
        "target": "stress_level",
        "prediction": round(prediction, 3),
        "base_value": round(base_value, 3),
        "contributions": ranked,
        "shap_additivity_verified": bool(additivity_error < 1e-4),
        "shap_additivity_error": round(additivity_error, 8),
        "disclaimer": "SHAP values explain this model prediction; they do not establish causation or provide medical advice.",
    }
