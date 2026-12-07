# Sleep Health and Lifestyle Dataset

## Source

- **Name:** Sleep Health and Lifestyle Dataset
- **Publisher:** Kaggle
- **Dataset page:** https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset
- **Original file:** `Sleep_health_and_lifestyle_dataset.csv`
- **Local archive:** no longer retained after extraction
- **License:** CC0: Public Domain

## Intended use

This is a public cross-sectional wellness dataset for an academic regression prototype. It is not a diagnosis dataset and must not be presented as evidence of medical causation.

## Target

The prepared target is `stress_level`, an integer score in the source dataset range 1-10.

## Prepared features

- `age`
- `gender`
- `occupation`
- `sleep_duration`
- `sleep_quality`
- `physical_activity`
- `bmi_category`
- `heart_rate`
- `daily_steps`
- `sleep_disorder`
- `systolic_bp`
- `diastolic_bp`
- `person_id` (identifier retained for split hygiene but excluded from model features)

## Cleaning decisions

- Split `Blood Pressure` into systolic and diastolic numeric values.
- Fill missing `Sleep Disorder` values with `No Disorder`.
- Convert numeric source columns to numeric types.
- Preserve all source records; deduplicate in a later training stage only if leakage analysis requires it.
- Retain `person_id` only for split hygiene; it is never used as a model feature.

The source is not a longitudinal personal diary, so it cannot demonstrate within-person time relationships or causation.
