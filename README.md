# BETTER HEALTH / HabitLens

A personal wellness application with a FastAPI backend, static HTML frontend, XGBoost stress prediction, SHAP explanations, and personal longitudinal analysis.

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python validate_startup.py
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/`.

## Test

```powershell
python -m pytest -q
```
