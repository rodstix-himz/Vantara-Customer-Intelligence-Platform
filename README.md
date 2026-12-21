# Customer Behavior Prediction

End-to-end machine learning project on the [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) dataset (UCI). It predicts **which customers are about to stop buying (churn)**, **how much they will spend (customer lifetime value, CLV)**, groups them into **segments**, flags **unusual customers**, and explains every prediction in plain language.

It ships with a REST API, an interactive dashboard, Jupyter notebooks, tests and Docker files.

---

## Table of contents

1. [Features](#features)
2. [Project structure](#project-structure)
3. [Quick start](#quick-start)
4. [Data](#data)
5. [Using the project](#using-the-project)
6. [How it works](#how-it-works)
7. [Configuration](#configuration)
8. [Docker](#docker)
9. [Testing](#testing)
10. [Troubleshooting](#troubleshooting)
11. [Limitations](#limitations)
12. [Dataset citation](#dataset-citation)

---

## Features

| Area | What it does | Code |
|---|---|---|
| Data pipeline | Loading, cleaning (duplicates, returns, bad prices, outliers) and validation | `src/data/` |
| Feature engineering | RFM, purchase trend, order gaps, returns, discount sensitivity, category affinity, built with a strict point-in-time cutoff (no leakage) | `src/features/` |
| Churn prediction | Logistic regression, decision tree, random forest, XGBoost, LightGBM, KNN, plus a neural network (ANN) and an LSTM | `src/models/` |
| CLV prediction | Regression on net spend in the next 180 days | `src/models/classical.py` |
| Segmentation | K-Means (k chosen by silhouette) compared with a Gaussian Mixture, with business-friendly names | `src/segmentation/` |
| Anomaly detection | Autoencoder that flags unusual spending patterns | `src/models/deep.py` |
| Explainability | SHAP, LIME, partial dependence and plain-language sentences | `src/explainability/` |
| REST API | Single and batch scoring, stored-customer lookup | `api/` |
| Dashboard | Segments, churn leaderboard, revenue trend, per-customer explanation, batch upload | `frontend/` |
| Database | SQLite by default, PostgreSQL via `DATABASE_URL` | `src/serving/db.py` |

## Project structure

```
customer-behavior-prediction/
├── api/                 FastAPI service (routers, request/response schemas)
├── config/config.yaml   All settings: paths, cutoff date, hyper-parameters, thresholds
├── data/                raw/ (put the dataset here), interim/, processed/  (generated)
├── docs/                Diagrams, math notes, generated model report
├── frontend/dashboard.py  Streamlit dashboard
├── models_artifacts/    Trained models and metadata (generated)
├── notebooks/           01_eda, 02_feature_engineering, 03_model_experiments
├── src/
│   ├── data/            load, clean, validate, synthetic fallback
│   ├── features/        feature building, preprocessing, sequences, revenue
│   ├── models/          classical ML, deep learning, metrics
│   ├── segmentation/    clustering
│   ├── explainability/  SHAP / LIME / plain-language explanations
│   ├── serving/         shared Scorer class and database layer
│   ├── pipeline.py      end-to-end run
│   └── reporting.py     figures and the model report
├── tests/               pytest suite
├── Dockerfile, docker-compose.yml
└── requirements.txt
```

## Quick start

**Requirements:** Python 3.10 to 3.13 (TensorFlow does not support 3.14 yet). On macOS also run `brew install libomp`.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train everything (writes models, scores and a report)
python -m src.pipeline --fast        # quick run, about 1 minute on synthetic data
# python -m src.pipeline             # full run, slower, better tuned

# 4. Open the dashboard
streamlit run frontend/dashboard.py  # http://localhost:8501
```

**One-click alternative:** macOS: double-click `run.command`. Linux: `./run.sh`. Both set up the environment, train a quick demo and open the dashboard.

> You must run the pipeline (step 3) once before starting the dashboard or API. They read the models and scores it produces.

## Data

1. Download `online_retail_II.xlsx` from the [UCI page](https://archive.ics.uci.edu/dataset/502/online+retail+ii).
2. Place it in `data/raw/`.
3. Run `python -m src.pipeline`.

The first run on the real file takes a few minutes to read the Excel workbook, then caches it as Parquet so later runs are fast.

If the file is missing, the code tries to download it. If that also fails, it falls back to a **synthetic dataset** with the same columns and the same kinds of problems (missing IDs, returns, duplicates, zero prices) and prints a warning. Synthetic results only prove that the code runs, and the dashboard and report label them clearly.

## Using the project

### Pipeline

```bash
python -m src.pipeline                 # full run
python -m src.pipeline --fast          # small search, few epochs (smoke test)
python -m src.pipeline --skip-deep     # skip TensorFlow models (ANN, LSTM, autoencoder)
```

Outputs: trained models in `models_artifacts/`, customer scores in `data/processed/`, figures in `docs/figures/`, and a summary in `docs/model_report.md`.

### API

```bash
uvicorn api.main:app --reload          # interactive docs at http://localhost:8000/docs
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score one customer from engineered features (add `?explain=true` for a plain-language explanation) |
| `POST /predict/batch` | Upload a CSV/XLSX of raw transactions and score every customer (`output=json` or `csv`) |
| `GET /customers/{id}` | Latest stored score for a customer |
| `GET /model/metadata` | Production model, threshold and test metrics |
| `GET /health` | Service and model status |

### Dashboard

`streamlit run frontend/dashboard.py` provides filters by segment, country and value tier, a churn leaderboard ranked by expected revenue at risk, a revenue trend with a simple forecast, per-customer SHAP explanations, and batch scoring of an uploaded file.

### Notebooks

Open the folder in VS Code or JupyterLab, select the `.venv` kernel, and run `01_eda`, `02_feature_engineering`, then `03_model_experiments` in order.

## How it works

1. **Cutoff date.** Features use only transactions *before* `2011-06-09`. Targets come from the period *after* it.
2. **Churn target.** A customer churns if they make no purchase in the following 90 days.
3. **CLV target.** Net spend (purchases minus returns, never below zero) in the following 180 days.
4. **Split.** 70% train, 15% validation, 15% test, stratified by churn with a fixed seed.
5. **Training.** Hyper-parameters are tuned with cross-validation on the training set only. Class weights handle imbalance (SMOTE is optional in the config).
6. **Threshold.** The decision threshold is chosen on the validation set to reach at least 70% recall on churners. The test set is scored once.
7. **Production model.** The churn model is picked by validation ROC-AUC among random forest, XGBoost and LightGBM. The CLV model is picked by validation R².
8. **One scoring class.** The API and dashboard share `src/serving/scorer.py`, so they always give the same answers.

Mathematical background for each technique is in `docs/math_foundations.md`.

## Configuration

Everything lives in `config/config.yaml`: cutoff date, churn and CLV windows, split ratios, cross-validation settings, neural-network sizes, risk-band thresholds and database URL. Nothing is hard-coded in the code.

To use PostgreSQL instead of SQLite, set the environment variable (see `.env.example`):

```
DATABASE_URL=postgresql+psycopg2://user:password@host:5432/dbname
```

Never commit a real `.env` file. It is already listed in `.gitignore`.

## Docker

```bash
docker compose up --build
```

Starts PostgreSQL, trains the models once, then serves the API on port 8000 and the dashboard on port 8501. Put `online_retail_II.xlsx` in `data/raw/` first to train on real data.

## Testing

```bash
pytest                                  # all tests
pytest --cov=src --cov=api              # with coverage
```

The suite covers data cleaning and validation, feature correctness, point-in-time leakage checks, the full pipeline, the API, and regression tests for previously fixed bugs.

## Troubleshooting

| Problem | Fix |
|---|---|
| Dashboard says "No scored customers yet" or API returns 503 | Run `python -m src.pipeline` first |
| TensorFlow fails to install or import | Use Python 3.10 to 3.13, or run the pipeline with `--skip-deep` |
| LightGBM / XGBoost error on macOS | `brew install libomp` |
| `ArrowTypeError` while caching the dataset | Update to the latest code (numeric `Description` cells are now converted to text) |
| Pipeline is slow on the real data | Use `--fast` while experimenting; the Excel file is only read once |

## Limitations

- Results from synthetic data say nothing about real customers.
- CLV is heavy-tailed, so R² can be low. The report states whether each target was met.
- Churn probabilities come from class-weighted models, so treat them as risk scores rather than exact probabilities.
- Product categories are guessed from description keywords because the data has none.
- Neural networks roughly match the tree models on a few thousand customers, so they serve as comparisons. Gradient-boosted trees remain the production choice.
- Docker/PostgreSQL has not been exercised in every environment.

## Dataset citation

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. Licensed under CC BY 4.0.
