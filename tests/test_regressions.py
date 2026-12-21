"""Regression tests for bugs found during the project review (each test fails on the old code)."""

import pandas as pd
import pytest

from src.data.clean import clean_transactions
from src.data.synthetic import generate_transactions
from src.data.load import standardize
from src.features.build import build_dataset
from src.features.preprocess import Preprocessor, split_data
from src.models import classical
from src.models.metrics import latest_runs, log_run
from src.utils.categories import categorize


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("VINTAGE PICTURE FRAME", "home_decor"),  # used to be stationery_gifts: "TAG" matched inside VINTAGE
        ("VINTAGE CUSHION COVER", "home_decor"),
        ("RETROSPOT DESIGN APRON", "other"),  # "SIGN" used to match inside DESIGN
        ("OPEN SIGN", "home_decor"),  # "PEN " used to match inside OPEN
        ("KEY HOLDER", "other"),  # a bare "HOLDER" used to make every holder a lighting product
        ("T-LIGHT HOLDER", "lighting"),
        ("SET OF 6 TEALIGHT HOLDERS", "lighting"),
        ("GIFT TAG", "stationery_gifts"),
        ("CHRISTMAS TREE DECORATION", "christmas"),
        (None, "other"),
    ],
)
def test_category_keywords_match_whole_word_starts(description, expected):
    assert categorize(description) == expected


def test_experiment_log_keeps_values_under_the_right_columns(tmp_path):
    """Churn, CLV and anomaly runs have different metric columns; they must not be written under one header."""
    path = tmp_path / "log.csv"
    log_run(path, "churn", "xgboost", {"a": 1}, {"roc_auc": 0.9, "recall": 0.8}, 1.0)
    log_run(path, "clv", "ridge", {"alpha": 1}, {"mae": 12.5, "rmse": 20.0, "r2": 0.4}, 0.1)
    log_run(path, "anomaly", "autoencoder", {}, {"threshold": 5.0, "test_flag_rate": 0.01}, 0.2)
    log = pd.read_csv(path)
    assert len(log) == 3
    clv = log[log["task"] == "clv"].iloc[0]
    assert clv["mae"] == 12.5 and clv["r2"] == 0.4 and pd.isna(clv["roc_auc"])
    assert log.loc[log["task"] == "churn", "roc_auc"].iloc[0] == 0.9
    assert latest_runs(path, "clv")["model"].tolist() == ["ridge"]


def test_churn_training_works_with_smote_enabled(cfg, tmp_path):
    """use_smote=True used to crash at the LightGBM refit (the SMOTE pipeline's params were passed to LGBMClassifier)."""
    cfg = {**cfg, "training": {**cfg["training"], "use_smote": True, "search_iter": 1, "cv_folds": 2}}
    tx = clean_transactions(standardize(generate_transactions(250, seed=5)), cfg)
    splits = split_data(build_dataset(tx, cfg), cfg)
    pre = Preprocessor(cfg["features"]["top_countries"]).fit(splits["train"])
    models, res = classical.train_churn_models(splits, pre, cfg, tmp_path / "log.csv")
    assert {"xgboost", "lightgbm"} <= set(models) and res["roc_auc"].between(0, 1).all()
