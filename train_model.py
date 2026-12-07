"""Train and evaluate an XGBoost stress-level model."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


TARGET = "stress_level"
ID_COLUMN = "person_id"


def train(input_path: Path, artifact_dir: Path, test_size: float, random_state: int):
    df = pd.read_csv(input_path)
    if TARGET not in df.columns:
        raise ValueError(f"Missing target column: {TARGET}")
    if ID_COLUMN not in df.columns:
        raise ValueError(f"Missing subject identifier column: {ID_COLUMN}")

    feature_columns = [
        column
        for column in df.columns
        if column not in (TARGET, ID_COLUMN)
    ]
    X = df[feature_columns]
    y = df[TARGET]
    profile_columns = feature_columns + [TARGET]
    model_data = df[[ID_COLUMN] + profile_columns].drop_duplicates(subset=profile_columns)
    X = model_data[feature_columns]
    y = model_data[TARGET]
    groups = model_data[ID_COLUMN]

    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )

    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=random_state,
        n_jobs=1,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("model", model),
        ]
    )

    if len(model_data) < 20:
        raise ValueError("At least 20 unique person profiles are required for validation")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_indices, test_indices = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
    overlap_rows = X_train.reset_index(drop=True).merge(
        X_test.reset_index(drop=True),
        how="inner",
    )
    if not overlap_rows.empty:
        raise ValueError("Duplicate feature profiles found across train and test splits")

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    cv_mae, cv_rmse, cv_r2 = [], [], []
    if len(groups.unique()) >= 5:
        cv = GroupKFold(n_splits=5)
        for cv_train, cv_test in cv.split(X, y, groups=groups):
            cv_pipeline = clone(pipeline)
            cv_pipeline.fit(X.iloc[cv_train], y.iloc[cv_train])
            cv_predictions = cv_pipeline.predict(X.iloc[cv_test])
            cv_mae.append(mean_absolute_error(y.iloc[cv_test], cv_predictions))
            cv_rmse.append(mean_squared_error(y.iloc[cv_test], cv_predictions) ** 0.5)
            cv_r2.append(r2_score(y.iloc[cv_test], cv_predictions))

    metrics = {
        "target": TARGET,
        "model": "XGBRegressor",
        "source_rows": int(len(df)),
        "deduplicated_rows": int(len(model_data)),
        "duplicate_profiles_removed": int(len(df) - len(model_data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": test_size,
        "random_state": random_state,
        "excluded_columns": [ID_COLUMN],
        "feature_columns": feature_columns,
        "numeric_features": numeric_columns,
        "categorical_features": categorical_columns,
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
        "validation": {
            "method": "grouped_subject_holdout",
            "group_column": ID_COLUMN,
            "profile_overlap_check": "passed",
            "cross_validation": (
                {
                    "method": "group_k_fold",
                    "folds": 5,
                    "mae": float(sum(cv_mae) / len(cv_mae)),
                    "rmse": float(sum(cv_rmse) / len(cv_rmse)),
                    "r2": float(sum(cv_r2) / len(cv_r2)),
                }
                if cv_mae
                else {"method": "not_available", "reason": "fewer than 5 subject groups"}
            ),
            "longitudinal": False,
            "longitudinal_claim": (
                "This is a cross-sectional held-out subject/profile evaluation, "
                "not longitudinal or causal validation."
            ),
        },
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact_dir / "stress_xgb.joblib")
    with (artifact_dir / "stress_metrics.json").open("w", encoding="utf-8") as output:
        json.dump(metrics, output, indent=2)

    return pipeline, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data") / "sleep_health_prepared.csv",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts"),
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    _, metrics = train(
        args.input,
        args.artifact_dir,
        args.test_size,
        args.random_state,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
