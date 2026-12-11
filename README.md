# HabitLens

**HabitLens** (branded **BETTER HEALTH** in the app) is a locally run wellness journaling and analysis project. It helps people record daily habits and feelings, explore personal patterns over time, and optionally plan structured self-experiments.

> HabitLens is an exploratory wellness tool, not a medical device, diagnostic service, or substitute for professional care. The analyses are uncertain and observational; they do not prove that a habit causes a change in mood, anxiety, sleep, or stress.

[Open the illustrated user guide](HabitLens_User_Guide.pdf) for a step-by-step walkthrough with screenshots.

## What the app does

- **Dashboard:** summarizes recent check-ins and visualizes trends and exploratory relationships.
- **Daily Check-in:** records optional values for mood, energy, sleep, sleep quality, stress, physical activity, screen time, social contact, caffeine, and context tags. Blank values remain missing.
- **Insights & Analysis:** runs personal analysis in a browser Web Worker. It requires at least **21 valid adjacent-date habit/outcome pairs** (usually 22 consecutive complete calendar-day records) and reports next-day estimates.
- **Personal patterns:** uses standardized personal Ridge regression (λ=2), previous-day habits, prior outcome where distinct, context indicators, and linear calendar time. Five-day moving-block bootstrap-t intervals use a Bartlett-HAC studentizer; residual block-bootstrap p-values and Benjamini–Hochberg correction are exploratory. Synthetic coverage remains below nominal in some scenarios; results do not establish causation.
- **Experiments:** creates reproducible, approximately balanced randomized ON/OFF schedules (42 days by default), records adherence separately, and evaluates next-day outcomes with a fixed-count randomization test adjusted for linear calendar time. Its confidence interval inverts the test under a constant additive effect. Missingness, nonlinear trends, carryover, and nonadherence can still invalidate interpretation.
- **Pilot:** provides optional consent and operational event tracking for a future, formally reviewed study. Enrollment is disabled unless study owners configure both required consent settings.
- **Data controls:** lets a signed-in user export personal records or delete their account and associated data.
- **Habit analysis:** derives check-in features and separates detected patterns from habits confirmed by the user.
- **Personal recommendations:** suggests small, reversible tests only when personal evidence meets the exploratory evidence rule; otherwise it recommends collecting more data or running an experiment.
- **Habit goals and tracking:** stores local goals, records completed/partial/missed status, and reports missing tracking separately. Goal progress is not causal evidence.
- **Progress evaluation:** compares baseline and recent observations and records adherence without claiming causation.
- **HabitLens Companion:** answers personal-data, analysis, goal, and experiment questions locally. These questions are never sent to Gemini because generated claims cannot be guaranteed to match the statistical evidence. An unrelated general question may be sent to Gemini with per-message consent; only that message is sent, without personal context or chat history.
- **Conversation history:** stored in account-partitioned browser IndexedDB.
- **Demo Mode:** presents read-only, clearly labelled synthetic examples. Demo records are separate from personal check-ins.
- **Installable web app:** caches the app shell and local analysis modules. Authentication and the initial legacy-data migration still require the app server; old unassigned offline queue records are not automatically synced.

## How it works

HabitLens has a single-page HTML frontend, browser-local IndexedDB storage and analysis modules, and a FastAPI backend. The backend provides authentication, a one-time legacy export/import, optional pilot operations, and explicitly opted-in Gemini requests. Existing SQLite records remain untouched after import. Legacy API and model implementations remain available for compatibility but are not the source of the new browser-local personal analysis.

| Area | Implementation |
|---|---|
| Web app and PWA | `BETTER HEALTH.html`, `manifest.webmanifest`, `sw.js`, `pwa-icon.svg` |
| API, accounts, legacy storage | `server.py` (FastAPI and SQLite) |
| Browser-local storage and analysis | `habitlens-store.js`, `habitlens.js`, `habitlens-worker.js`, `habitlens-app.js` |
| Legacy personal time-series analysis | `engine.py` (Bayesian lagged estimates, PCMCI diagnostics, bootstrap sensitivity, and multiple-comparison handling) |
| Habit feature engineering | `feature_engineering.py` (recorded-versus-derived features, trends, correlations, and weekday comparisons) |
| Population stress-model demonstration | `explain_model.py` (XGBoost pipeline, metrics, and SHAP explanations) |
| Dataset preparation and training | `data_prepare.py`, `train_model.py`, and `data/` |
| Model files | `artifacts/stress_xgb.joblib`, `artifacts/stress_metrics.json` |
| Tests | `tests/test_server.py`, `tests/habitlens.test.cjs` |
| Synthetic method validation | `validation/validate_simulations.py`, `validation/simulation_results.json` |
| Pilot planning | `PILOT_PLAN.md`, `PILOT_EVALUATION_TEMPLATE.md` |

### Analysis scope and limitations

The population stress model is trained on the public [Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset). It is cross-sectional, not longitudinal, and is not a personalized clinical prediction. Global feature importance and an individual model explanation describe the model's output; they do not establish medical risk or causation. See [`data/DATASET.md`](data/DATASET.md) for source and preparation notes.

Browser-local personal analysis uses only records imported into or entered in this browser profile. It requires sufficient complete, non-constant, adjacent-date data. Short, incomplete, or highly variable series may not support useful estimates. The bootstrap-t inference procedure is under active simulation testing; calibration is not established, and the results should not guide health-care decisions.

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

### Configure the AI Companion

The Companion answers personal-data questions locally. To enable Gemini for unrelated general questions, copy `.env.example` to `.env`, set `GEMINI_API_KEY`, and restart the server. `GEMINI_MODEL` may be changed to a model available to your API key. The key is read only by the backend and `.env` is excluded from Git. A per-message checkbox is required; only the unrelated general message is sent to Google Gemini, without personal analysis, check-in data, or chat history. Avoid entering identifying details.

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
5. After at least 21 valid adjacent-date pairs, open **Insights & Analysis** to review personal patterns. Missing calendar days and incomplete prior-day records break pairs. Check data-quality messages and uncertainty before interpreting a result.
6. If desired, create a clearly defined ON/OFF schedule in **Experiments**, follow the assignment where practical, and record adherence. Do not treat a small or uncertain result as proof.
7. Use **Export Data** to download a copy of your records, or **Delete Account** to remove your account and associated personal data.

## Data, privacy, and local development

- New check-ins, statistical analysis, goals, experiments, recommendations, and chat history are stored in the browser's account-partitioned IndexedDB. They are not synchronized between browsers or devices. The first signed-in session copies legacy records from `/api/export` into the browser; it does not delete or update the SQLite source.
- Authentication, legacy records, pilot consent/events, and opted-in Gemini requests still use the local FastAPI server. Pilot activity remains server-side and optional.
- IndexedDB records are not encrypted at rest by HabitLens; use a private browser profile on a trusted device and rely on device/OS security. Exported backups use AES-GCM with a passphrase-derived key; loss of that passphrase means the backup cannot be recovered.
- Account deletion requests remove legacy server records and the current browser's account-partitioned records. Other browser profiles may retain their own imported copy and must be cleared separately.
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

Run the backend test suite from the repository folder:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run browser-local statistical unit tests (Node.js 18+):

```powershell
node --test tests\habitlens.test.cjs
```

Install the optional browser-test dependency and run the Chrome/Chromium end-to-end flows:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-e2e.txt
.\.venv\Scripts\python.exe -m pytest -q tests\test_browser_e2e.py
```

The browser tests use disposable accounts and a temporary SQLite database. They cover check-in edits, legacy import, account isolation, encrypted backup/restore, chat consent, deletion, responsive layout, local analysis, and experiment adherence. Set `HABITLENS_CHROME_PATH` if Chrome or Edge is not at a standard Windows path.

Run the local Ridge/bootstrap-t and trend-adjusted experiment randomization stress simulations (defaults: 100 trials, 199 resamples; synthetic diagnostics only):

```powershell
node validation\validate_local_analysis.cjs
```

For device-specific, offline, and keyboard accessibility checks beyond the automated flows, follow [`validation/MANUAL_BROWSER_VERIFICATION.md`](validation/MANUAL_BROWSER_VERIFICATION.md).

Run the deterministic synthetic method-validation suite:

```powershell
.\.venv\Scripts\python.exe validation\validate_simulations.py --output validation\simulation_results.json
```

It measures selected operating characteristics for the permutation test, multiple-testing corrections, analytical intervals, PCMCI edge selection, and block-bootstrap intervals. Results use simulated data only; they are not real-user, clinical, or external validation and do not replace a reviewed pilot.

## Project documents

- [Illustrated HabitLens User Guide](HabitLens_User_Guide.pdf)
- [Dataset source and preparation notes](data/DATASET.md)
- [Synthetic validation notes](SIMULATION_VALIDATION.md)
- [Pilot framework and safeguards](PILOT_PLAN.md)
- [Pilot evaluation template](PILOT_EVALUATION_TEMPLATE.md)
