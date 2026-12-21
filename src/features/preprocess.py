"""Encoders / scalers fitted on the TRAIN split only and persisted so inference applies the identical transform."""

from __future__ import annotations

import re
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.features.build import BASE_FEATURES

LOG_COLS = [
    "recency_days",
    "frequency",
    "monetary_total",
    "monetary_avg",
    "historical_clv",
    "avg_basket_size",
    "avg_unique_items",
    "tenure_days",
    "gap_mean",
    "gap_std",
    "orders_last_90d",
    "orders_prev_90d",
]


def _slug(name: str) -> str:
    return re.sub(r"\W+", "_", str(name)).strip("_")


class Preprocessor:
    """One-hot encodes Country (top-N + other) and standard-scales (after log1p) for scale-sensitive models.

    Tree models use :meth:`transform_tree` (unscaled); LR / KNN / ANN / autoencoder use :meth:`transform_scaled`.
    """

    def __init__(self, top_countries: int = 4) -> None:
        self.top_countries = top_countries
        self.countries_: list[str] = []
        self.scaler_ = StandardScaler()
        self.feature_names_: list[str] = []

    def _design(self, df: pd.DataFrame, log: bool) -> pd.DataFrame:
        x = df[BASE_FEATURES].astype(float).copy()
        for c in self.countries_:
            x[f"country_{_slug(c)}"] = (df["country"] == c).astype(float).to_numpy()
        if log:
            x[LOG_COLS] = np.log1p(x[LOG_COLS].clip(lower=0))
        return x

    def fit(self, df: pd.DataFrame) -> Preprocessor:
        self.countries_ = df["country"].value_counts().head(self.top_countries).index.tolist()
        design = self._design(df, log=True)
        self.feature_names_ = list(design.columns)
        self.scaler_.fit(design)
        return self

    def transform_tree(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._design(df, log=False)[self.feature_names_]

    def transform_scaled(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(self._design(df, log=True)[self.feature_names_])

    def save(self, path: Any) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Any) -> Preprocessor:
        return joblib.load(path)


def split_data(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Stratified train/validation/test split (default 70/15/15) with a fixed seed."""
    s, seed = cfg["split"], cfg["project"]["seed"]
    train, rest = train_test_split(df, train_size=s["train"], stratify=df["churn"], random_state=seed)
    val_share = s["val"] / (s["val"] + s["test"])
    val, test = train_test_split(rest, train_size=val_share, stratify=rest["churn"], random_state=seed)
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test.reset_index(drop=True)}
