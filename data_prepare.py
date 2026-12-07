"""Prepare the public Sleep Health and Lifestyle dataset for model training."""
import argparse
from pathlib import Path

import pandas as pd


SOURCE_NAME = "Sleep_health_and_lifestyle_dataset.csv"
TARGET = "stress_level"


def prepare(input_path: Path, output_path: Path) -> pd.DataFrame:
    df = pd.read_csv(input_path)

    required = {
        "Age",
        "Gender",
        "Occupation",
        "Sleep Duration",
        "Quality of Sleep",
        "Physical Activity Level",
        "Stress Level",
        "BMI Category",
        "Blood Pressure",
        "Heart Rate",
        "Daily Steps",
        "Sleep Disorder",
    }
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df = df.rename(
        columns={
            "Person ID": "person_id",
            "Age": "age",
            "Gender": "gender",
            "Occupation": "occupation",
            "Sleep Duration": "sleep_duration",
            "Quality of Sleep": "sleep_quality",
            "Physical Activity Level": "physical_activity",
            "Stress Level": TARGET,
            "BMI Category": "bmi_category",
            "Blood Pressure": "blood_pressure",
            "Heart Rate": "heart_rate",
            "Daily Steps": "daily_steps",
            "Sleep Disorder": "sleep_disorder",
        }
    ).copy()

    blood_pressure = df["blood_pressure"].str.split("/", expand=True)
    if blood_pressure.shape[1] != 2:
        raise ValueError("Blood Pressure must contain systolic/diastolic values")

    df["systolic_bp"] = pd.to_numeric(blood_pressure[0], errors="coerce")
    df["diastolic_bp"] = pd.to_numeric(blood_pressure[1], errors="coerce")
    df["sleep_disorder"] = df["sleep_disorder"].fillna("No Disorder")
    df = df.drop(columns="blood_pressure")

    numeric_columns = [
        "age",
        "sleep_duration",
        "sleep_quality",
        "physical_activity",
        TARGET,
        "heart_rate",
        "daily_steps",
        "systolic_bp",
        "diastolic_bp",
    ]
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="coerce")

    if df[numeric_columns].isna().any().any():
        raise ValueError("Unexpected missing numeric values in required training columns")
    if df[TARGET].min() < 1 or df[TARGET].max() > 10:
        raise ValueError("Stress Level must remain within the public-dataset range 1-10")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data") / SOURCE_NAME,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data") / "sleep_health_prepared.csv",
    )
    args = parser.parse_args()
    df = prepare(args.input, args.output)
    print(f"Prepared {len(df)} rows")
    print(f"Target: {TARGET}")
    print(f"Features: {df.drop(columns=TARGET).columns.tolist()}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
