"""Generate docs/architecture_diagram.png and docs/er_diagram.png.   Run:  python docs/make_diagrams.py"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).parent


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=color, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def arrow(ax, p1, p2):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#333"))


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("Vantara Customer Behaviour Prediction Platform - architecture / data flow", fontsize=13, weight="bold")
    layers = [
        ("DATA LAYER", 0.2, "#dbe9f6"),
        ("PROCESSING LAYER", 3.9, "#e2f0d9"),
        ("MODELING LAYER", 7.6, "#fff2cc"),
        ("SERVING LAYER", 11.3, "#f8d7da"),
    ]
    for name, x, c in layers:
        ax.add_patch(FancyBboxPatch((x, 0.4), 3.5, 6.6, boxstyle="round,pad=0.02", fc=c, ec="none", alpha=0.5))
        ax.text(x + 1.75, 6.7, name, ha="center", weight="bold", fontsize=10)
    box(ax, 0.5, 5.0, 2.9, 1.0, "Online Retail II\n(xlsx / csv, UCI)", "#bcd7ee")
    box(ax, 0.5, 3.4, 2.9, 1.0, "data/raw -> data/interim\n(parquet, cleaned)", "#bcd7ee")
    box(ax, 0.5, 1.0, 2.9, 1.6, "PostgreSQL / SQLite\ncustomers, transactions,\npredictions, segments", "#bcd7ee")
    box(ax, 4.2, 5.0, 2.9, 1.0, "Load + validate\n(fail-loud checks)", "#c5e0b4")
    box(ax, 4.2, 3.4, 2.9, 1.0, "Clean: returns, dupes,\noutliers, admin codes", "#c5e0b4")
    box(ax, 4.2, 1.8, 2.9, 1.2, "Feature engineering\nRFM, trend, affinity, CLV\n(point-in-time cutoff)", "#c5e0b4")
    box(ax, 7.9, 5.0, 2.9, 1.0, "6 classical ML + CLV\n(CV-tuned, XGBoost prod.)", "#ffe699")
    box(ax, 7.9, 3.7, 2.9, 1.0, "ANN / LSTM / Autoencoder\n(TensorFlow-Keras)", "#ffe699")
    box(ax, 7.9, 2.4, 2.9, 1.0, "K-Means + GMM segments", "#ffe699")
    box(ax, 7.9, 1.0, 2.9, 1.0, "SHAP / LIME / PDP\nmodels_artifacts/", "#ffe699")
    box(ax, 11.6, 4.8, 2.9, 1.2, "FastAPI\n/predict /predict/batch\n/model/metadata /health", "#f1b0b7")
    box(ax, 11.6, 2.9, 2.9, 1.2, "Streamlit dashboard\nsegments, leaderboard,\nrevenue, explanations", "#f1b0b7")
    box(ax, 11.6, 1.0, 2.9, 1.0, "Docker Compose\n(db + pipeline + api + ui)", "#f1b0b7")
    for p1, p2 in [
        ((2.0, 5.0), (2.0, 4.4)),
        ((3.4, 5.5), (4.2, 5.5)),
        ((5.65, 5.0), (5.65, 4.4)),
        ((5.65, 3.4), (5.65, 3.0)),
        ((7.1, 2.4), (7.9, 5.4)),
        ((7.1, 2.4), (7.9, 3.9)),
        ((7.1, 2.2), (7.9, 2.9)),
        ((9.35, 3.7), (9.35, 3.4)),
        ((10.8, 5.4), (11.6, 5.2)),
        ((10.8, 1.5), (11.6, 1.5)),
        ((12.9, 2.9), (12.9, 2.0)),
        ((7.9, 1.5), (3.4, 1.5)),
    ]:
        arrow(ax, p1, p2)
    ax.text(
        7.5,
        0.1,
        "Batch scoring writes predictions to the database; the dashboard and API read them (the dashboard never recomputes scores per page load).",
        ha="center",
        fontsize=8.5,
        style="italic",
    )
    fig.savefig(OUT / "architecture_diagram.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def er() -> None:
    from src.serving.db import metadata

    tables = list(metadata.tables.values())
    fig, ax = plt.subplots(figsize=(15, 7))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("Database ER diagram (SQLAlchemy models in src/serving/db.py)", fontsize=13, weight="bold")
    pos = {"customers": (0.5, 2.0), "transactions": (4.5, 0.6), "predictions": (8.6, 0.3), "segments": (12.0, 3.2)}
    centers = {}
    for t in tables:
        x, y = pos[t.name]
        h = 0.42 * (len(t.columns) + 1)
        w = 3.3
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc="#fdfdfd", ec="#333", lw=1.3))
        ax.add_patch(FancyBboxPatch((x, y + h - 0.42), w, 0.42, boxstyle="round,pad=0.02", fc="#bcd7ee", ec="#333", lw=1.3))
        ax.text(x + w / 2, y + h - 0.21, t.name.upper(), ha="center", va="center", weight="bold", fontsize=9)
        for i, c in enumerate(t.columns):
            tag = "PK " if c.primary_key else ("FK " if c.foreign_keys else "   ")
            ax.text(
                x + 0.12,
                y + h - 0.42 - 0.4 * (i + 0.6),
                f"{tag}{c.name}  ({str(c.type).split('(')[0].lower()})",
                fontsize=7.3,
                va="center",
                weight="bold" if c.primary_key else "normal",
            )
        centers[t.name] = (x + w / 2, y + h / 2, x, x + w)
    for child in ("transactions", "predictions", "segments"):
        cx, cy, c0, c1 = centers[child]
        px, py, p0, p1 = centers["customers"]
        start = (p1, py) if cx > px else (p0, py)
        end = (c0, cy) if cx > px else (c1, cy)
        arrow(ax, start, end)
        ax.text(
            (start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.2, "1 : N" if child != "segments" else "1 : 1", fontsize=8, color="#a00"
        )
    fig.savefig(OUT / "er_diagram.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    er()
    print("wrote", OUT / "architecture_diagram.png", "and", OUT / "er_diagram.png")
