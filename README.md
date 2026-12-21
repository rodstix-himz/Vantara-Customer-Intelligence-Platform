# Customer Behavior Prediction

Churn prediction, customer lifetime value (CLV), customer segmentation, anomaly detection and model explainability on the
*Online Retail II* dataset (UCI). Includes a REST API, a Streamlit dashboard, three Jupyter notebooks, tests and Docker files.

## Data

Put `online_retail_II.xlsx` in `data/raw/` ([UCI page](https://archive.ics.uci.edu/dataset/502/online+retail+ii)).
If the file is missing, the code tries to download it. If that fails, it falls back to a **synthetic dataset** with the same
columns and the same kinds of problems (missing IDs, returns, duplicates, zero prices) and prints a warning. Results from synthetic
data only show that the code runs; the dashboard and report are labelled when it is used.

## Run it

macOS: double-click `run.command` (first time: right-click > Open), or run `./run.command`.
Linux: `./run.sh`. It sets up the environment, trains a quick demo and opens the dashboard.

Manual setup (Python 3.10 - 3.13; on macOS also `brew install libomp`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.pipeline            # full run: clean -> features -> models -> explainability -> scoring -> report
python -m src.pipeline --fast     # quick run (~30 s)

streamlit run frontend/dashboard.py      # dashboard on http://localhost:8501
uvicorn api.main:app --reload            # API docs on http://localhost:8000/docs
pytest --cov=src --cov=api               # tests
```

In VS Code: open the project folder, select the `.venv` interpreter, then open the notebooks in order
(`01_eda`, `02_feature_engineering`, `03_model_experiments`) and select the `.venv` kernel.

## What is included

| Part | Location |
|---|---|
| Loading, cleaning, validation | `src/data/` |
| Customer features (RFM, trend, affinity, returns, ...) with a point-in-time cutoff | `src/features/` |
| Churn models: logistic regression, decision tree, random forest, XGBoost, LightGBM, KNN | `src/models/classical.py` |
| CLV regression | `src/models/classical.py` |
| ANN, LSTM, anomaly autoencoder (TensorFlow/Keras) | `src/models/deep.py` |
| K-Means and Gaussian Mixture segmentation | `src/segmentation/` |
| SHAP, LIME, partial dependence, plain-language explanations | `src/explainability/` |
| API (`/predict`, `/predict/batch`, `/model/metadata`, `/health`, `/customers/{id}`) | `api/` |
| Dashboard | `frontend/dashboard.py` |
| Database layer (SQLite by default, PostgreSQL via `DATABASE_URL`) | `src/serving/db.py` |
| Docker Compose (db, pipeline, api, dashboard) | `Dockerfile`, `docker-compose.yml` |
| Diagrams | `docs/architecture_diagram.png`, `docs/er_diagram.png` |
| Math notes | `docs/math_foundations.md` |
| Settings | `config/config.yaml` |

## Method notes

- Features use data before the cutoff (`2011-06-09`). Churn means no purchase in the next 90 days; the CLV target is net spend in the next 180 days.
- Class weights handle the imbalance (SMOTE is optional in the config). The decision threshold is chosen on the validation set to reach 70% recall; the test set is scored once.
- The production churn model is picked by validation ROC-AUC among the tree ensembles.
- With a few thousand customers, the neural networks roughly match the tree models, so they serve as comparisons.
- CLV is heavy-tailed, so R² can be low; the report states whether each target was met.
- Product categories come from description keywords (`src/utils/categories.py`), since the data has none.
- The API and dashboard share one scoring class (`src/serving/scorer.py`), so they give the same answers.

## Status

Tests: 34 pass (22 original + 12 regression tests in `tests/test_regressions.py`). Not yet exercised: Docker/PostgreSQL and the real-data download path. If something fails on the real file,
start with `src/data/load.py` and `src/data/clean.py`.

Dataset: Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository (CC BY 4.0).
