# Retentia

Retentia is a customer churn analysis and prediction app with a React dashboard and a FastAPI machine-learning backend.

## Screenshots

### Overview

![Retentia overview](docs/screenshots/overview.png)

### Data workspace

![Retentia data workspace](docs/screenshots/data-workspace.png)

### Batch prediction

![Retentia batch prediction](docs/screenshots/batch-prediction.png)

## Features

- Upload customer CSVs, inspect data quality, and explore churn distributions.
- Prepare data and train an XGBoost churn model.
- Review model metrics, feature importance, and SHAP-based risk explanations.
- Score a single customer or upload a batch for predictions.
- Draft a customer outreach email for a selected at-risk account.

Model metrics are calculated from the selected dataset and can vary between training runs. Use suitable, representative data and review evaluation results before relying on predictions.

## Run locally

Prerequisites: Python 3.10+ and Node.js/npm.

Create a Python environment and install backend dependencies from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

Start the API in one terminal:

```powershell
Set-Location backend
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Start the frontend in a second terminal:

```powershell
Set-Location frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open http://127.0.0.1:5173. The frontend expects the API at http://127.0.0.1:8000.

## Data and generated files

Uploaded CSVs, saved model artifacts, local session state, virtual environments, and build output are excluded by the root `.gitignore`. These files stay on your machine and are not included in Git by default. The built-in Telco demo is fetched when requested, so loading it requires internet access.

## Project layout

- `frontend/` - React and Vite application.
- `backend/` - FastAPI routes, training, prediction, and persistence.
- `src/` - Shared model data-loading, preprocessing, training, and prediction modules.
- `docs/screenshots/` - Product screenshots used in this README.

