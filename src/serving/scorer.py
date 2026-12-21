"""Inference: one class used by the batch pipeline, the FastAPI service and the Streamlit dashboard.

It reuses ``src.data.clean`` and ``src.features.build`` so training and serving run identical logic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.clean import clean_transactions
from src.data.load import standardize
from src.explainability.explain import explain_sentence, shap_values_for
from src.features.build import BASE_FEATURES, build_features
from src.features.preprocess import Preprocessor
from src.segmentation.cluster import Segmenter
from src.utils.config import load_config, path_for


class ArtifactsMissing(RuntimeError):
    """Raised when the trained artifacts are not on disk yet (run ``python -m src.pipeline``)."""


def risk_band(p: float, cfg: dict[str, Any]) -> str:
    return "high" if p >= cfg["risk_bands"]["high"] else "medium" if p >= cfg["risk_bands"]["medium"] else "low"


class Scorer:
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        self.dir: Path = path_for(self.cfg, "artifacts")
        meta = self.dir / "metadata.json"
        if not meta.exists():
            raise ArtifactsMissing(f"No trained artifacts in {self.dir}. Run:  python -m src.pipeline")
        self.meta: dict[str, Any] = json.loads(meta.read_text())
        self.pre: Preprocessor = Preprocessor.load(self.dir / "preprocessor.joblib")
        self.churn_model = joblib.load(self.dir / "churn_model.joblib")
        self.clv_model = joblib.load(self.dir / "clv_model.joblib")
        self.segmenter: Segmenter = Segmenter.load(self.dir / "segmenter.joblib")
        self.engagement_ref = json.loads((self.dir / "engagement_reference.json").read_text())
        self.threshold: float = self.meta["churn_threshold"]
        self._ae = None

    # ------------------------------------------------------------------ scoring
    def _anomaly(self, feats: pd.DataFrame) -> np.ndarray:
        from src.models.deep import SPENDING_COLUMNS, reconstruction_error  # TensorFlow is imported lazily

        if self._ae is None:
            import keras

            self._ae = (keras.models.load_model(self.dir / "autoencoder.keras"), joblib.load(self.dir / "autoencoder_scaler.joblib"))
        return reconstruction_error(self._ae[0], self._ae[1], feats, SPENDING_COLUMNS)

    def score_features(self, feats: pd.DataFrame, explain: bool = True, anomaly: bool = False, as_of: Any = None) -> pd.DataFrame:
        """Score a customer-level feature table (columns: ``BASE_FEATURES`` + ``country`` [+ ``customer_id``])."""
        feats = feats.reset_index(drop=True).copy()
        anonymous = "customer_id" not in feats
        if anonymous:
            feats["customer_id"] = np.arange(len(feats))
        x = self.pre.transform_tree(feats)
        proba = self.churn_model.predict_proba(x)[:, 1]
        clv_x = self.pre.transform_scaled(feats) if self.meta["clv_uses_scaled_features"] else x
        raw_clv = self.clv_model.predict(clv_x)
        clv = np.clip(np.expm1(raw_clv) if self.meta["clv_log_target"] else raw_clv, 0, None)
        if "engagement_score" not in feats:
            from src.features.build import engagement_score

            feats["engagement_score"] = engagement_score(feats, self.engagement_ref)
        seg = self.segmenter.predict(feats)
        out = pd.DataFrame(
            {
                "customer_id": feats["customer_id"].to_numpy(),
                "as_of_date": pd.Timestamp(as_of) if as_of is not None else pd.NaT,
                "churn_probability": proba,
                "churn_flag": proba >= self.threshold,
                "risk_band": [risk_band(p, self.cfg) for p in proba],
                "predicted_clv": clv,
                "engagement_score": feats["engagement_score"].to_numpy(),
                "segment_id": seg["segment_id"].to_numpy(),
                "segment_label": seg["segment_label"].to_numpy(),
                "model_name": self.meta["churn_model_name"],
            }
        )
        if anomaly:
            err = self._anomaly(feats)
            out["anomaly_score"] = err
            out["is_anomaly"] = err > self.meta["anomaly_threshold"]
        if explain:
            sv, _ = shap_values_for(self.churn_model, x)
            out["explanation"] = [
                explain_sentence(
                    None if anonymous else out.at[i, "customer_id"], proba[i], out.at[i, "risk_band"], feats.loc[i], sv[i], list(x.columns)
                )
                for i in range(len(out))
            ]
        return out

    def score_transactions(self, raw: pd.DataFrame, **kw: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Raw Online-Retail-II style transactions -> (scored customers, feature table), as of the day after the last order."""
        cols = {"Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"}
        if not cols.issubset(raw.columns):
            raise ValueError(f"Missing columns: {sorted(cols - set(raw.columns))}")
        raw = raw.copy()
        if "Description" not in raw:
            raw["Description"] = None
        tx = clean_transactions(standardize(raw), self.cfg)
        as_of = tx["invoice_date"].max().normalize() + pd.Timedelta(days=1)
        feats = build_features(tx, as_of, self.engagement_ref)
        if feats.empty:
            raise ValueError("No customer-level purchases found in the uploaded file (is 'Customer ID' filled in?)")
        return self.score_features(feats, as_of=as_of, **kw), feats

    def explain_one(self, feats_row: pd.DataFrame) -> dict[str, Any]:
        """SHAP contributions + plain-language sentence for a single-row feature table."""
        x = self.pre.transform_tree(feats_row.reset_index(drop=True))
        sv, base = shap_values_for(self.churn_model, x)
        scored = self.score_features(feats_row, explain=True)
        contrib = pd.Series(sv[0], index=x.columns).sort_values(key=np.abs, ascending=False)
        return {
            "sentence": scored.at[0, "explanation"],
            "base_value": base,
            "contributions": contrib,
            "x": x.iloc[0],
            "scored": scored.iloc[0],
        }


def required_feature_columns() -> list[str]:
    return [*BASE_FEATURES, "country"]
