"""Classical ML: six churn classifiers + CLV regression, all with cross-validated tuning on the TRAIN split only."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

from src.features.preprocess import Preprocessor
from src.models.metrics import classification_metrics, log_run, pick_threshold, regression_metrics
from src.utils.logger import get_logger

log = get_logger(__name__)

SCALED_MODELS = {"logistic_regression", "knn"}  # scale-sensitive -> use standardised features
TREE_MODELS = {"decision_tree", "random_forest", "xgboost", "lightgbm"}


def _specs(seed: int, pos_weight: float) -> dict[str, tuple[Any, dict[str, list]]]:
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
            {"C": [0.01, 0.1, 1, 10]},
            # {"C": [0.01, 0.1, 1, 10], "penalty": ["l2"]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=seed),
            {"max_depth": [3, 4, 5, 7], "min_samples_leaf": [10, 20, 40]},
        ),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1),
            {"n_estimators": [150, 300], "max_depth": [4, 6, 8, None], "min_samples_leaf": [3, 5, 10]},
        ),
        "xgboost": (
            XGBClassifier(n_estimators=200, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=seed, n_jobs=-1, verbosity=0),
            {
                "learning_rate": [0.03, 0.05, 0.1],
                "max_depth": [2, 3, 4, 5],
                "subsample": [0.7, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
            },
        ),
        "lightgbm": (
            LGBMClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1),
            {
                "learning_rate": [0.03, 0.05, 0.1],
                "num_leaves": [7, 15, 31],
                "subsample": [0.7, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "min_child_samples": [10, 20, 40],
            },
        ),
        "knn": (KNeighborsClassifier(n_jobs=-1), {"n_neighbors": [5, 11, 21, 41], "weights": ["uniform", "distance"]}),
    }


def predict_proba_df(name: str, model: Any, df: pd.DataFrame, pre: Preprocessor) -> np.ndarray:
    """Churn probability for a customer-feature DataFrame (applies the right encoding for the model family)."""
    x = pre.transform_scaled(df) if name in SCALED_MODELS else pre.transform_tree(df)
    return model.predict_proba(x)[:, 1]


def train_churn_models(
    splits: dict[str, pd.DataFrame], pre: Preprocessor, cfg: dict[str, Any], log_path: Any
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train every classical churn model; returns ``(fitted_models, results_df)``.

    * hyper-parameter search: ``RandomizedSearchCV`` with stratified k-fold on TRAIN only
    * XGBoost / LightGBM are re-fitted with early stopping on the validation fold
    * decision threshold is chosen on validation; the TEST set is scored exactly once per model
    """
    seed, tcfg = cfg["project"]["seed"], cfg["training"]
    y = {k: v["churn"].to_numpy() for k, v in splits.items()}
    xt = {k: pre.transform_tree(v) for k, v in splits.items()}
    xs = {k: pre.transform_scaled(v) for k, v in splits.items()}
    pos_weight = float((y["train"] == 0).sum() / max((y["train"] == 1).sum(), 1))
    cv = StratifiedKFold(n_splits=tcfg["cv_folds"], shuffle=True, random_state=seed)

    fitted: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for name, (est, grid) in _specs(seed, pos_weight).items():
        t0 = time.time()
        scaled = name in SCALED_MODELS
        x_tr = xs["train"] if scaled else xt["train"]
        if tcfg["use_smote"] and name != "xgboost":  # SMOTE lives inside the CV pipeline -> only ever touches train folds
            est_cv: Any = ImbPipeline([("smote", SMOTE(random_state=seed)), ("clf", est)])
            grid_cv = {f"clf__{k}": v for k, v in grid.items()}
        else:
            est_cv, grid_cv = est, grid
        n_iter = min(tcfg["search_iter"], int(np.prod([len(v) for v in grid.values()])))
        search = RandomizedSearchCV(est_cv, grid_cv, n_iter=n_iter, cv=cv, scoring="roc_auc", random_state=seed, n_jobs=1)
        search.fit(x_tr, y["train"])
        best = search.best_estimator_
        best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}

        if name in ("xgboost", "lightgbm"):  # refit with early stopping on the validation fold
            core = best.named_steps["clf"] if hasattr(best, "named_steps") else best  # unwrap the SMOTE pipeline
            base_params = {k: v for k, v in core.get_params().items() if k != "n_estimators"}
            if name == "xgboost":
                best = XGBClassifier(**{**base_params, "n_estimators": 600, "early_stopping_rounds": tcfg["early_stopping_rounds"]})
                best.fit(xt["train"], y["train"], eval_set=[(xt["val"], y["val"])], verbose=False)
                best_params["best_iteration"] = int(best.best_iteration)
            else:
                import lightgbm as lgb

                best = LGBMClassifier(**{**base_params, "n_estimators": 600})
                best.fit(
                    xt["train"],
                    y["train"],
                    eval_set=[(xt["val"], y["val"])],
                    callbacks=[lgb.early_stopping(tcfg["early_stopping_rounds"], verbose=False)],
                )
                best_params["best_iteration"] = int(best.best_iteration_)

        x_va = xs["val"] if scaled else xt["val"]
        x_te = xs["test"] if scaled else xt["test"]
        thr = pick_threshold(y["val"], best.predict_proba(x_va)[:, 1], tcfg["min_recall"])
        m_test = classification_metrics(y["test"], best.predict_proba(x_te)[:, 1], thr)  # test touched once
        m_val = classification_metrics(y["val"], best.predict_proba(x_va)[:, 1], thr)
        secs = time.time() - t0
        row = {
            "model": name,
            "cv_roc_auc": float(search.best_score_),
            "val_roc_auc": m_val["roc_auc"],
            **m_test,
            "train_seconds": round(secs, 1),
        }
        rows.append(row)
        fitted[name] = best
        log_run(log_path, "churn", name, best_params, {"cv_roc_auc": row["cv_roc_auc"], "val_roc_auc": m_val["roc_auc"], **m_test}, secs)
        log.info(
            "%-20s cv_auc=%.3f test_auc=%.3f recall=%.3f f1=%.3f thr=%.3f",
            name,
            row["cv_roc_auc"],
            m_test["roc_auc"],
            m_test["recall"],
            m_test["f1"],
            thr,
        )
    return fitted, pd.DataFrame(rows)


def train_clv_models(
    splits: dict[str, pd.DataFrame], pre: Preprocessor, cfg: dict[str, Any], log_path: Any
) -> tuple[dict[str, Any], pd.DataFrame]:
    """CLV regression (net spend in the next ``clv_horizon_days``). Metrics are on the original money scale.

    Models trained on ``log1p(target)`` handle the heavy right tail but under-predict big spenders; models trained on the
    raw target optimise R2 directly. Both families are compared and the winner is picked on VALIDATION R2.
    """
    seed = cfg["project"]["seed"]
    xs = {k: pre.transform_scaled(v) for k, v in splits.items()}
    xt = {k: pre.transform_tree(v) for k, v in splits.items()}
    y = {k: v["clv_future"].to_numpy() for k, v in splits.items()}
    # name -> (model, uses_scaled_features, trained_on_log_target)
    models = {
        "ridge_log": (Ridge(alpha=1.0), True, True),
        "xgboost_reg_log": (
            XGBRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.9, colsample_bytree=0.8, random_state=seed, verbosity=0
            ),
            False,
            True,
        ),
        "random_forest_reg": (RandomForestRegressor(n_estimators=300, min_samples_leaf=15, random_state=seed, n_jobs=-1), False, False),
        "xgboost_reg": (
            XGBRegressor(
                n_estimators=200,
                learning_rate=0.03,
                max_depth=2,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=10,
                random_state=seed,
                verbosity=0,
            ),
            False,
            False,
        ),
    }
    fitted, rows = {}, []
    for name, (model, scaled, log_target) in models.items():
        t0 = time.time()
        x_tr, x_va, x_te = (xs["train"], xs["val"], xs["test"]) if scaled else (xt["train"], xt["val"], xt["test"])
        model.fit(x_tr, np.log1p(y["train"]) if log_target else y["train"])

        def predict(x: np.ndarray, model: Any = model, log_target: bool = log_target) -> np.ndarray:
            p = model.predict(x)
            return np.clip(np.expm1(p) if log_target else p, 0, None)

        m = regression_metrics(y["test"], predict(x_te))
        m["r2_log"] = regression_metrics(np.log1p(y["test"]), np.log1p(predict(x_te)))["r2"]
        m["val_r2"] = regression_metrics(y["val"], predict(x_va))["r2"]
        fitted[name] = model
        rows.append({"model": name, "uses_scaled_features": scaled, "log_target": log_target, **m})
        log_run(log_path, "clv", name, model.get_params(), m, time.time() - t0)
        log.info("%-20s MAE=%.1f RMSE=%.1f R2=%.3f (log-scale R2=%.3f)", name, m["mae"], m["rmse"], m["r2"], m["r2_log"])
    return fitted, pd.DataFrame(rows)
