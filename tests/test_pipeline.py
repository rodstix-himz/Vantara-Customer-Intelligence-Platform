import json

import pandas as pd


def test_pipeline_artifacts_and_report(trained_env):
    cfg = trained_env["cfg"]
    art, proc = cfg["paths"]["artifacts"], cfg["paths"]["processed"]
    from pathlib import Path

    for f in (
        "preprocessor.joblib",
        "churn_model.joblib",
        "clv_model.joblib",
        "segmenter.joblib",
        "ann.keras",
        "lstm.keras",
        "autoencoder.keras",
        "metadata.json",
    ):
        assert (Path(art) / f).exists(), f
    meta = json.loads((Path(art) / "metadata.json").read_text())
    assert meta["data_source"] == "synthetic"
    log = pd.read_csv(Path(art) / "experiment_log.csv")
    churn_models = set(log.loc[log["task"] == "churn", "model"])
    assert {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
        "lightgbm",
        "knn",
        "ann",
        "lstm",
    } <= churn_models  # >= 6 classical + 2 DL
    assert "autoencoder" in set(log["task"].map(lambda t: "autoencoder" if t == "anomaly" else t))
    scored = pd.read_csv(Path(proc) / "scored_customers.csv")
    assert scored["churn_probability"].between(0, 1).all() and scored["explanation"].str.len().min() > 20
    assert (Path(cfg["paths"]["docs"]) / "model_report.md").exists()


def test_test_set_metrics_are_sane(trained_env):
    s = trained_env["summary"]
    assert s["test_roc_auc"] > 0.70 and s["p95_ms"] < 400


def test_segments_are_business_readable(trained_env):
    prof = pd.read_csv(trained_env["cfg"]["paths"]["processed"] + "/segment_profiles.csv")
    assert not prof["segment"].str.fullmatch(r"\d+").any() and prof["customers"].sum() > 0
