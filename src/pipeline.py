"""End-to-end pipeline: raw data -> clean -> features -> models -> explainability -> scoring -> DB -> report.

Single command (PRD acceptance criterion #1)::

    python -m src.pipeline            # full run
    python -m src.pipeline --fast     # smaller search / fewer epochs (smoke test, a few minutes)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import reporting
from src.data.clean import clean_transactions
from src.data.load import load_transactions
from src.data.validate import validate_transactions
from src.explainability import explain as xai
from src.features.build import build_dataset, build_features, make_engagement_reference
from src.features.preprocess import Preprocessor, split_data
from src.features.revenue import forecast_revenue, monthly_revenue
from src.features.sequences import build_sequences
from src.models import classical, deep
from src.models.metrics import latest_runs
from src.segmentation.cluster import fit_segmentation
from src.serving import db
from src.serving.scorer import Scorer
from src.utils.config import FAST_OVERRIDES, load_config, path_for
from src.utils.logger import get_logger

log = get_logger("pipeline")


def run(cfg: dict[str, Any], skip_deep: bool = False) -> dict[str, Any]:
    """Run the whole pipeline and return a summary dict."""
    t_start = time.time()
    seed = cfg["project"]["seed"]
    np.random.seed(seed)
    interim, processed, art, fig_dir, docs = (path_for(cfg, k) for k in ("interim", "processed", "artifacts", "figures", "docs"))
    log_path = art / "experiment_log.csv"
    if log_path.exists():
        log_path.unlink()  # one log per full run; comparison tables regenerate from it

    # 1 ── data -------------------------------------------------------------------------------------------------
    log.info("[1/9] Loading + validating data")
    raw, source = load_transactions(cfg)
    validate_transactions(raw, cfg)
    tx = clean_transactions(raw, cfg)
    tx.to_parquet(interim / "transactions_clean.parquet", index=False)

    # 2 ── features ---------------------------------------------------------------------------------------------
    log.info("[2/9] Feature engineering (point-in-time cutoff %s)", cfg["features"]["cutoff_date"])
    ds = build_dataset(tx, cfg)
    ds.to_csv(processed / "customer_features.csv", index=False)
    log.info("customer table: %d rows, churn rate %.1f%%", len(ds), 100 * ds["churn"].mean())
    splits = split_data(ds, cfg)
    pre = Preprocessor(cfg["features"]["top_countries"]).fit(splits["train"])
    pre.save(art / "preprocessor.joblib")

    # 3 ── classical ML -----------------------------------------------------------------------------------------
    log.info("[3/9] Classical churn models + CLV regression")
    churn_models, churn_res = classical.train_churn_models(splits, pre, cfg, log_path)
    clv_models, clv_res = classical.train_clv_models(splits, pre, cfg, log_path)
    (art / "classical").mkdir(exist_ok=True)
    for n, m in churn_models.items():
        joblib.dump(m, art / "classical" / f"{n}.joblib")

    # 4 ── deep learning ----------------------------------------------------------------------------------------
    histories: dict[str, dict[str, list[float]]] = {}
    deep_rows: list[dict[str, Any]] = []
    y = {k: v["churn"].to_numpy() for k, v in splits.items()}
    anomaly = {"threshold": float("nan"), "n": 0, "err": np.array([0.0])}
    if not skip_deep:
        log.info("[4/9] Deep learning: ANN, LSTM, autoencoder")
        x_ann = {k: pre.transform_scaled(v) for k, v in splits.items()}
        ann, row, histories["ANN"] = deep.train_classifier("ann", x_ann, y, cfg, log_path)
        ann.save(art / "ann.keras")
        deep_rows.append(row)
        seq_len = cfg["features"]["sequence_length"]
        cutoff = cfg["features"]["cutoff_date"]
        x_seq = {k: build_sequences(tx, cutoff, v["customer_id"].to_numpy(), seq_len) for k, v in splits.items()}
        lstm, row, histories["LSTM"] = deep.train_classifier("lstm", x_seq, y, cfg, log_path)
        lstm.save(art / "lstm.keras")
        deep_rows.append(row)
        ae, ae_scaler, ae_thr, histories["Autoencoder"], ae_cols = deep.train_autoencoder(splits, pre, cfg, log_path)
        ae.save(art / "autoencoder.keras")
        joblib.dump(ae_scaler, art / "autoencoder_scaler.joblib")
        err = deep.reconstruction_error(ae, ae_scaler, ds, ae_cols)
        anomaly = {"threshold": ae_thr, "n": int((err > ae_thr).sum()), "err": err}
        reporting.plot_history(histories, fig_dir / "deep_loss_curves.png")
        reporting.plot_anomaly(err, ae_thr, fig_dir / "anomaly_error_hist.png")
    else:
        log.info("[4/9] Deep learning skipped")

    all_churn = pd.concat([churn_res, pd.DataFrame(deep_rows)], ignore_index=True) if deep_rows else churn_res
    all_churn.to_csv(processed / "churn_model_comparison.csv", index=False)

    # 5 ── choose production models (validation metrics only - never the test set) ---------------------------------
    candidates = churn_res[churn_res["model"].isin(["xgboost", "lightgbm", "random_forest"])]
    best_name = candidates.loc[candidates["val_roc_auc"].idxmax(), "model"]
    best_row = churn_res.loc[churn_res["model"] == best_name].iloc[0]
    clv_best = clv_res.loc[clv_res["val_r2"].idxmax()]
    joblib.dump(churn_models[best_name], art / "churn_model.joblib")
    joblib.dump(clv_models[clv_best["model"]], art / "clv_model.joblib")
    log.info("[5/9] Production churn model: %s | CLV model: %s", best_name, clv_best["model"])

    # 6 ── segmentation -----------------------------------------------------------------------------------------
    log.info("[6/9] Customer segmentation")
    seg = fit_segmentation(ds, cfg)
    seg["segmenter"].save(art / "segmenter.joblib")
    seg["profile"].to_csv(processed / "segment_profiles.csv")
    reporting.plot_k_selection(seg["k_table"], seg["segmenter"].k, fig_dir / "kmeans_k_selection.png")
    reporting.plot_segments(seg["pca_coords"], seg["assignments"]["segment_label"], seg["pca_variance"], fig_dir / "segments_pca.png")

    # 7 ── explainability ---------------------------------------------------------------------------------------
    log.info("[7/9] Explainability (SHAP, LIME, partial dependence)")
    model = churn_models[best_name]
    x_val, x_train = pre.transform_tree(splits["val"]), pre.transform_tree(splits["train"])
    xai.global_shap_plot(model, x_val, fig_dir)
    p_val = model.predict_proba(x_val)[:, 1]
    picks = xai.individual_shap_plots(model, x_val, p_val, fig_dir)
    sv, _ = xai.shap_values_for(model, x_val)
    top_feats = list(pd.Series(np.abs(sv).mean(axis=0), index=x_val.columns).sort_values(ascending=False).index[:3])
    xai.partial_dependence_plots(model, x_val, top_feats, fig_dir)
    lime_cmp = xai.lime_vs_shap(model, x_train, x_val.iloc[[picks["borderline"]]], sv[picks["borderline"]], seed)
    lime_cmp.to_csv(processed / "lime_vs_shap_example.csv", index=False)

    # test-set figures
    probas = {n: classical.predict_proba_df(n, m, splits["test"], pre) for n, m in churn_models.items()}
    if not skip_deep:
        probas["ann"] = ann.predict(pre.transform_scaled(splits["test"]), verbose=0).ravel()
        probas["lstm"] = lstm.predict(x_seq["test"], verbose=0).ravel()
    reporting.plot_roc(y["test"], probas, fig_dir / "roc_curves.png")
    reporting.plot_confusion(
        y["test"], probas[best_name], float(best_row["threshold"]), f"{best_name} (test)", fig_dir / "confusion_matrix.png"
    )

    # 8 ── artifacts + batch scoring ----------------------------------------------------------------------------
    log.info("[8/9] Batch scoring all customers as of the end of the data")
    as_of = tx["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    ref = make_engagement_reference(ds)
    (art / "engagement_reference.json").write_text(json.dumps(ref))
    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "data_source": source,
        "cutoff": cfg["features"]["cutoff_date"],
        "churn_window_days": cfg["features"]["churn_window_days"],
        "clv_horizon_days": cfg["features"]["clv_horizon_days"],
        "churn_model_name": best_name,
        "churn_threshold": float(best_row["threshold"]),
        "clv_model_name": clv_best["model"],
        "clv_uses_scaled_features": bool(clv_best["uses_scaled_features"]),
        "clv_log_target": bool(clv_best["log_target"]),
        "anomaly_threshold": float(anomaly["threshold"]),
        "n_customers": int(len(ds)),
        "test_metrics": {k: float(best_row[k]) for k in ("roc_auc", "recall", "precision", "f1", "accuracy")},
        "feature_names": pre.feature_names_,
        "segments": list(seg["segmenter"].labels.values()),
    }
    (art / "metadata.json").write_text(json.dumps(meta, indent=2))
    scorer = Scorer(cfg)
    feats_now = build_features(tx, as_of, ref)
    scored = scorer.score_features(feats_now, explain=True, anomaly=not skip_deep, as_of=as_of)
    if skip_deep:
        scored["anomaly_score"], scored["is_anomaly"] = np.nan, False
    scored["scored_at"] = datetime.now()
    scored.to_csv(processed / "scored_customers.csv", index=False)

    cust = feats_now[["customer_id", "country", "frequency", "monetary_total"]].rename(
        columns={"frequency": "n_orders", "monetary_total": "total_spend"}
    )
    dates = (
        tx.loc[tx["customer_id"].notna() & tx["is_product"] & ~tx["is_return"]].groupby("customer_id")["invoice_date"].agg(["min", "max"])
    )
    dates.index = dates.index.astype("int64")
    cust["first_order_date"] = cust["customer_id"].map(dates["min"])
    cust["last_order_date"] = cust["customer_id"].map(dates["max"])
    seg_tbl = pd.DataFrame(
        {
            "customer_id": feats_now["customer_id"],
            **scorer.segmenter.predict(feats_now).reset_index(drop=True).to_dict("series"),
            "method": "kmeans",
        }
    )
    pred_cols = [
        "customer_id",
        "scored_at",
        "as_of_date",
        "churn_probability",
        "churn_flag",
        "risk_band",
        "predicted_clv",
        "anomaly_score",
        "is_anomaly",
        "engagement_score",
        "explanation",
        "model_name",
    ]
    persist_tx = None
    if cfg["db"]["persist_transactions"]:
        persist_tx = tx.loc[
            tx["customer_id"].notna(),
            ["invoice", "stock_code", "description", "quantity", "invoice_date", "price", "customer_id", "country"],
        ]
    engine = db.get_engine(cfg)
    db.save_scored_customers(engine, cust, scored[pred_cols], seg_tbl, persist_tx)

    monthly = monthly_revenue(tx)
    reporting.plot_revenue(monthly, forecast_revenue(monthly), fig_dir / "revenue_forecast.png")

    # latency (in-process, includes SHAP explanation)
    sample = feats_now.sample(min(40, len(feats_now)), random_state=seed)
    times = []
    for i in range(len(sample)):
        t0 = time.perf_counter()
        scorer.score_features(sample.iloc[[i]], explain=True)
        times.append((time.perf_counter() - t0) * 1000)
    p95 = float(np.percentile(times, 95))

    # 9 ── report -----------------------------------------------------------------------------------------------
    log.info("[9/9] Writing report")
    churn_table = latest_runs(log_path, "churn")
    ctx = {
        "data_source": source,
        "n_customers": len(ds),
        "churn_rate": float(ds["churn"].mean()),
        "cutoff": cfg["features"]["cutoff_date"],
        "seed": seed,
        "min_recall": cfg["training"]["min_recall"],
        "churn_results": churn_table,
        "best_churn_row": best_row,
        "churn_model_name": best_name,
        "clv_results": clv_res,
        "clv_model_name": clv_best["model"],
        "clv_days": cfg["features"]["clv_horizon_days"],
        "seg_compare": seg["comparison"],
        "seg_profile": seg["profile"],
        "anomaly_pct": cfg["deep"]["anomaly_percentile"],
        "anomaly_threshold": anomaly["threshold"],
        "n_anomalies": anomaly["n"],
        "api_p95_ms": p95,
    }
    reporting.write_report(docs / "model_report.md", ctx)
    summary = {
        "seconds": round(time.time() - t_start, 1),
        "data_source": source,
        "customers": len(ds),
        "best_churn_model": best_name,
        "test_roc_auc": float(best_row["roc_auc"]),
        "test_recall": float(best_row["recall"]),
        "clv_r2": float(clv_best["r2"]),
        "p95_ms": round(p95, 1),
    }
    log.info("DONE %s", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the Vantara customer behaviour prediction pipeline")
    ap.add_argument("--config", default=None, help="path to a YAML config (default config/config.yaml)")
    ap.add_argument("--fast", action="store_true", help="small search + few epochs (smoke test)")
    ap.add_argument("--skip-deep", action="store_true", help="skip TensorFlow models")
    args = ap.parse_args()
    cfg = load_config(args.config, FAST_OVERRIDES if args.fast else None)
    run(cfg, skip_deep=args.skip_deep)


if __name__ == "__main__":
    main()
