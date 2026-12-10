# HabitLens

**HabitLens** (branded **BETTER HEALTH** in the app) is a locally run wellness journaling and analysis project. It helps people record daily habits and feelings, explore personal patterns over time, and optionally plan structured self-experiments.

> HabitLens is an exploratory wellness tool, not a medical device, diagnostic service, or substitute for professional care. The analyses are uncertain and observational; they do not prove that a habit causes a change in mood, anxiety, sleep, or stress.

[Open the illustrated user guide](HabitLens_User_Guide.pdf) for a step-by-step walkthrough with screenshots.

## What the app does

- **Dashboard:** summarizes recent check-ins and visualizes trends and exploratory relationships.
- **Daily Check-in:** records mood, anxiety, sleep, sleep quality, stress, physical activity, screen time, social contact, and caffeine.
- **Insights & Analysis:** combines a public-dataset stress-model demonstration with exploratory personal analysis. Personal insights require at least **21 complete daily check-ins**.
- **Personal patterns:** estimates lagged associations for mood or anxiety, displays uncertainty and data-suitability diagnostics, and includes relationship, lag, and What-If views.
- **Experiments:** creates randomized ON/OFF schedules for an individual habit and lets the user record adherence. Results are exploratory and may be inconclusive.
- **Pilot:** provides optional consent and operational event tracking for a future, formally reviewed study. Enrollment is disabled unless study owners configure both required consent settings.
- **Data controls:** lets a signed-in user export personal records or delete their account and associated data.
- **Demo Mode:** presents read-only, clearly labelled synthetic examples. Demo records are separate from personal check-ins.
- **Installable web app:** includes a PWA shell and limited offline support. Check-ins can be queued while offline and synced after the server is reachable again; analysis and other API operations require a connection to the app server.

## How it works

HabitLens has a single-page HTML frontend, a FastAPI backend, and a local SQLite database. The backend serves the frontend and API from the same origin. On startup it initializes the database and model priors; the included trained model and dataset files support the stress-model view.

| Area | Implementation |
|---|---|
| Web app and PWA | `BETTER HEALTH.html`, `manifest.webmanifest`, `sw.js`, `pwa-icon.svg` |
| API, accounts, and storage | `server.py` (FastAPI and SQLite) |
| Personal time-series analysis | `engine.py` (Bayesian lagged estimates, PCMCI diagnostics, bootstrap sensitivity, and multiple-comparison handling) |
| Population stress-model demonstration | `explain_model.py` (XGBoost pipeline, metrics, and SHAP explanations) |
| Dataset preparation and training | `data_prepare.py`, `train_model.py`, and `data/` |
| Model files | `artifacts/stress_xgb.joblib`, `artifacts/stress_metrics.json` |
| Tests | `tests/test_server.py` |
| Pilot planning | `PILOT_PLAN.md`, `PILOT_EVALUATION_TEMPLATE.md` |

### Analysis scope and limitations

The population stress model is trained on the public [Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset). It is cross-sectional, not longitudinal, and is not a personalized clinical prediction. Global feature importance and an individual model explanation describe the model's output; they do not establish medical risk or causation. See [`data/DATASET.md`](data/DATASET.md) for source and preparation notes.

Personal analysis uses a separate time series entered by the account holder. It requires sufficient complete, non-constant data and reports uncertainty and suitability information. Short, incomplete, or highly variable series may not support useful estimates. The analysis is exploratory and should not be used to make health-care decisions.

## Run locally

### Requirements

- Python 3.10 or later
- Windows PowerShell for the commands below (on macOS/Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`)

### Install and start

From the repository folder, create an environment and install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Validate that the local data, trained model, and startup configuration are present:

```powershell
.\.venv\Scripts\python.exe validate_startup.py
```

Start the app:

```powershell
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Leave that terminal running and open **http://127.0.0.1:8000/** in a browser. Create an account for personal use, or select **Try Demo Mode** to explore synthetic sample records without creating or changing personal records.

To stop the local server, press **Ctrl+C** in the terminal running Uvicorn. The default host is `127.0.0.1`, which keeps the development server bound to the local computer.

### Start from a fresh checkout (Windows)

```powershell
git clone https://github.com/abhi23kk-hash/Habitlens.git
Set-Location Habitlens
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe validate_startup.py
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

## Typical use

1. Start the server and open the local address in your browser.
2. Create an account, or choose Demo Mode to explore labelled synthetic examples.
3. In **Daily Check-in**, enter your observations and save the day's record. Update that day's check-in if you need to correct it.
4. Use the **Dashboard** to review recent records and trends.
5. After at least 21 complete days, open **Insights & Analysis** to review personal patterns. Check data-quality messages and uncertainty before interpreting a result.
6. If desired, create a clearly defined ON/OFF schedule in **Experiments**, follow the assignment where practical, and record adherence. Do not treat a small or uncertain result as proof.
7. Use **Export Data** to download a copy of your records, or **Delete Account** to remove your account and associated personal data.

## Data, privacy, and local development

- Personal accounts, check-ins, experiments, consent records, and pilot events are stored in the local SQLite database `better_health.db`, created in the project folder on first start.
- The database is excluded from Git by `.gitignore`. Keep it that way: do not commit personal records, credentials, or consent information.
- The local server is configured to listen on `127.0.0.1` by default. This repository is a development project and is **not configured as a production internet service**. Do not expose it publicly without a separate security, privacy, and operational review.
- `BH_DB` can point the app to a different SQLite file when you need an isolated local database. Use a new path only when the server is stopped and keep the database outside version control.
- The Demo Mode examples are generated synthetic data, are labelled in the interface, and are not real participant observations or scientific findings.
- Review the privacy and deletion behavior before using the app with sensitive information. Do not use a shared or untrusted computer for personal records.

## Optional pilot enrollment

Pilot enrollment is **off by default**. The server requires both `BH_PILOT_CONSENT_TEXT` and `BH_PILOT_CONSENT_VERSION` to be set in the same environment used to launch Uvicorn. The consent notice must be reviewed and approved for the actual study and participant population; a placeholder or sample notice is not valid consent.

Do not recruit participants or configure enrollment until the study protocol, eligibility rules, safety procedures, data handling, and consent notice have received the appropriate review. The pilot pages and planning documents are scaffolding only; the repository does not claim that a real-user pilot has taken place or report participant outcomes.

## Optional model workflow

The repository includes the prepared dataset and trained model artifacts, so retraining is not needed for normal use. To repeat preparation and training after installing the requirements:

```powershell
.\.venv\Scripts\python.exe data_prepare.py
.\.venv\Scripts\python.exe train_model.py
```

Training evaluates a cross-sectional model with subject-grouped splits. It does not validate longitudinal or causal claims. The generated artifacts are written to `artifacts/`.

## Tests

Run the test suite from the repository folder:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Project documents

- [Illustrated HabitLens User Guide](HabitLens_User_Guide.pdf)
- [Dataset source and preparation notes](data/DATASET.md)
- [Pilot framework and safeguards](PILOT_PLAN.md)
- [Pilot evaluation template](PILOT_EVALUATION_TEMPLATE.md)
