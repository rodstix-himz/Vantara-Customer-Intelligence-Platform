"""Customer segmentation: K-Means (k chosen by elbow + silhouette) vs Gaussian Mixture, with business-readable labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger

log = get_logger(__name__)

SEGMENT_FEATURES = ["recency_days", "frequency", "monetary_total", "avg_basket_size", "seasonal_concentration", "discount_sensitivity"]
_LOG = {"recency_days", "frequency", "monetary_total", "avg_basket_size"}


def _design(df: pd.DataFrame) -> np.ndarray:
    x = df[SEGMENT_FEATURES].astype(float).copy()
    for c in _LOG:
        x[c] = np.log1p(x[c].clip(lower=0))
    return x.to_numpy()


@dataclass
class Segmenter:
    """Fitted segmentation: scaler + K-Means + human-readable label per cluster id."""

    scaler: StandardScaler
    kmeans: KMeans
    labels: dict[int, str]
    k: int

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        ids = self.kmeans.predict(self.scaler.transform(_design(df)))
        return pd.DataFrame({"segment_id": ids, "segment_label": [self.labels[i] for i in ids]}, index=df.index)

    def save(self, path: Any) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Any) -> Segmenter:
        return joblib.load(path)


def select_k(x: np.ndarray, k_min: int, k_max: int, seed: int) -> pd.DataFrame:
    """Elbow (inertia) + silhouette + Davies-Bouldin for each candidate k."""
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        rows.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(x, km.labels_),
                "davies_bouldin": davies_bouldin_score(x, km.labels_),
            }
        )
    return pd.DataFrame(rows)


def name_segments(df: pd.DataFrame, cluster: np.ndarray) -> dict[int, str]:
    """Translate numeric clusters into marketing language by comparing each cluster's medians with the whole base."""
    g = df.assign(_c=cluster).groupby("_c")[SEGMENT_FEATURES].median()
    q = df[SEGMENT_FEATURES].quantile([0.33, 0.67, 0.75])
    names: dict[int, str] = {}
    for cid, r in g.iterrows():
        lapsed = r["recency_days"] > q.loc[0.67, "recency_days"]
        recent = r["recency_days"] < q.loc[0.33, "recency_days"]
        high_val = r["monetary_total"] > q.loc[0.67, "monetary_total"]
        low_val = r["monetary_total"] < q.loc[0.33, "monetary_total"]
        high_freq = r["frequency"] > q.loc[0.67, "frequency"]
        seasonal = r["seasonal_concentration"] > q.loc[0.75, "seasonal_concentration"]
        if lapsed and high_val:
            n = "Lapsed high-value"
        elif lapsed:
            n = "Lapsed low-value" if low_val else "Lapsing mid-value"
        elif recent and high_val and high_freq:
            n = "Champions"
        elif seasonal:
            n = "Seasonal gift shopper"
        elif high_freq and not high_val:
            n = "High-frequency low-value"
        elif high_val:
            n = "Big spenders"
        elif recent:
            n = "Recent / new"
        else:
            n = "Occasional shoppers"
        names[int(cid)] = n
    seen: dict[str, int] = {}
    for cid in sorted(names):  # keep names unique
        seen[names[cid]] = seen.get(names[cid], 0) + 1
        if seen[names[cid]] > 1:
            names[cid] = f"{names[cid]} ({seen[names[cid]]})"
    return names


def fit_segmentation(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fit K-Means and GMM, compare them, and return everything the pipeline/notebooks need."""
    seed, scfg = cfg["project"]["seed"], cfg["segmentation"]
    scaler = StandardScaler()
    x = scaler.fit_transform(_design(df))
    k_table = select_k(x, scfg["k_min"], scfg["k_max"], seed)
    k = int(scfg["k_override"] or k_table.loc[k_table["silhouette"].idxmax(), "k"])
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
    gmm = GaussianMixture(n_components=k, random_state=seed, n_init=3).fit(x)
    g_lab = gmm.predict(x)
    compare = pd.DataFrame(
        [
            {
                "algorithm": "K-Means",
                "k": k,
                "silhouette": silhouette_score(x, km.labels_),
                "davies_bouldin": davies_bouldin_score(x, km.labels_),
            },
            {
                "algorithm": "Gaussian Mixture",
                "k": k,
                "silhouette": silhouette_score(x, g_lab),
                "davies_bouldin": davies_bouldin_score(x, g_lab),
            },
        ]
    )
    labels = name_segments(df, km.labels_)
    seg = Segmenter(scaler, km, labels, k)
    assignments = seg.predict(df)
    profile = (
        df.assign(segment=assignments["segment_label"].to_numpy())
        .groupby("segment")
        .agg(
            customers=("customer_id", "size"),
            recency_days=("recency_days", "median"),
            frequency=("frequency", "median"),
            monetary_total=("monetary_total", "median"),
            avg_basket_size=("avg_basket_size", "median"),
            seasonal_concentration=("seasonal_concentration", "median"),
            return_rate=("return_rate", "mean"),
        )
        .assign(share=lambda d: d["customers"] / len(df))
        .round(2)
        .sort_values("monetary_total", ascending=False)
    )
    pca = PCA(n_components=2, random_state=seed).fit(x)
    coords = pca.transform(x)
    log.info(
        "segmentation: k=%d silhouette(KMeans)=%.3f silhouette(GMM)=%.3f", k, compare.iloc[0]["silhouette"], compare.iloc[1]["silhouette"]
    )
    return {
        "segmenter": seg,
        "k_table": k_table,
        "comparison": compare,
        "profile": profile,
        "assignments": assignments,
        "pca_coords": coords,
        "pca_variance": pca.explained_variance_ratio_,
    }
