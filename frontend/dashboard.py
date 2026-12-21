"""Streamlit dashboard.  Run:  streamlit run frontend/dashboard.py

Reads the scored customers from the database (written by ``python -m src.pipeline``). Batch upload and the per-customer
explanation use the same ``Scorer`` class as the FastAPI service, so both give identical answers.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

from src.features.build import build_features
from src.features.revenue import forecast_revenue, monthly_revenue
from src.serving import db
from src.serving.scorer import ArtifactsMissing, Scorer
from src.utils.config import load_config, path_for

st.set_page_config(page_title="Vantara - Customer Intelligence", layout="wide")
cfg = load_config()


@st.cache_data(show_spinner=False)
def load_scored() -> pd.DataFrame:
    return db.read_scored(db.get_engine(cfg))


@st.cache_data(show_spinner=False)
def load_tx() -> pd.DataFrame | None:
    p = path_for(cfg, "interim") / "transactions_clean.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_features(as_of: str, _engagement_ref: dict) -> pd.DataFrame:
    tx = load_tx()
    return build_features(tx, pd.Timestamp(as_of), _engagement_ref) if tx is not None else pd.DataFrame()


@st.cache_resource(show_spinner=False)
def load_scorer() -> Scorer:
    return Scorer(cfg)


scored = load_scored()
if scored.empty:
    st.title("Vantara - Customer Intelligence Platform")
    st.warning("No scored customers yet. Run the pipeline first:  `python -m src.pipeline`  (add `--fast` for a quick demo).")
    st.stop()

try:
    scorer = load_scorer()
    meta = scorer.meta
    if meta["data_source"] == "synthetic":
        st.warning("Showing SYNTHETIC demo data. Put online_retail_II.xlsx in data/raw/ and re-run the pipeline for real results.")
except ArtifactsMissing:
    scorer, meta = None, {}

st.title("Vantara - Customer Intelligence Platform")
scored["value_tier"] = pd.qcut(scored["predicted_clv"].rank(method="first"), 3, labels=["Low", "Mid", "High"])
scored["revenue_at_risk"] = scored["churn_probability"] * scored["predicted_clv"]

with st.sidebar:
    st.header("Filters")
    segs = st.multiselect("Segment", sorted(scored["segment_label"].dropna().unique()), default=[])
    countries = st.multiselect("Country", sorted(scored["country"].dropna().unique()), default=[])
    tiers = st.multiselect("Value tier", ["High", "Mid", "Low"], default=[])
    st.caption(f"Model: {meta.get('churn_model_name', '?')} | trained {meta.get('trained_at', '?')}")

view = scored
if segs:
    view = view[view["segment_label"].isin(segs)]
if countries:
    view = view[view["country"].isin(countries)]
if tiers:
    view = view[view["value_tier"].isin(tiers)]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(view):,}")
c2.metric("High churn risk", f"{(view['risk_band'] == 'high').sum():,}")
c3.metric("Avg churn probability", f"{view['churn_probability'].mean():.0%}")
c4.metric("Predicted revenue at risk", f"{view['revenue_at_risk'].sum():,.0f}")

tab_seg, tab_risk, tab_rev, tab_cust, tab_batch = st.tabs(
    ["Segments", "Churn leaderboard", "Revenue trend", "Customer explanation", "Batch scoring"]
)

with tab_seg:
    prof = (
        view.groupby("segment_label")
        .agg(
            customers=("customer_id", "size"),
            avg_churn=("churn_probability", "mean"),
            avg_predicted_clv=("predicted_clv", "mean"),
            avg_engagement=("engagement_score", "mean"),
        )
        .round(2)
        .reset_index()
    )
    left, right = st.columns([1, 1])
    left.dataframe(prof, width="stretch", hide_index=True)
    right.plotly_chart(px.pie(prof, names="segment_label", values="customers", hole=0.4, title="Segment share"), width="stretch")
    st.plotly_chart(
        px.scatter(
            view,
            x="engagement_score",
            y="predicted_clv",
            color="segment_label",
            opacity=0.6,
            hover_data=["customer_id", "churn_probability"],
            title="Engagement vs predicted value",
        ),
        width="stretch",
    )

with tab_risk:
    st.caption("Ranked by expected revenue at risk = churn probability x predicted CLV, so high-value, high-risk customers come first.")
    top = view.sort_values("revenue_at_risk", ascending=False).head(50)
    st.dataframe(
        top[
            ["customer_id", "segment_label", "country", "churn_probability", "risk_band", "predicted_clv", "revenue_at_risk", "is_anomaly"]
        ],
        width="stretch",
        hide_index=True,
    )
    st.plotly_chart(
        px.histogram(view, x="churn_probability", color="risk_band", nbins=40, title="Distribution of churn risk"), width="stretch"
    )

with tab_rev:
    tx = load_tx()
    if tx is None:
        st.info("Cleaned transactions not found - run the pipeline.")
    else:
        m = monthly_revenue(tx)
        f = forecast_revenue(m)
        df = pd.concat(
            [m.rename("revenue").to_frame().assign(kind="actual"), f.rename("revenue").to_frame().assign(kind="forecast")]
        ).reset_index(names="month")
        st.plotly_chart(
            px.line(df, x="month", y="revenue", color="kind", markers=True, title="Monthly net revenue and a simple seasonal forecast"),
            width="stretch",
        )
        st.caption("Forecast = same month last year x recent year-on-year growth. It is a baseline, not a statistical forecasting model.")

with tab_cust:
    cid = st.number_input("Customer ID", min_value=0, value=int(view["customer_id"].iloc[0]) if len(view) else 0, step=1)
    row = scored[scored["customer_id"] == cid]
    if row.empty:
        st.info("Customer not found.")
    else:
        r = row.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Churn probability", f"{r['churn_probability']:.0%}", r["risk_band"])
        b.metric("Predicted CLV", f"{r['predicted_clv']:,.0f}")
        c.metric("Segment", r["segment_label"])
        st.info(r["explanation"])
        if scorer is not None:
            feats = load_features(str(r["as_of_date"]), scorer.engagement_ref)
            frow = feats[feats["customer_id"] == cid] if len(feats) else feats
            if not frow.empty:
                ex = scorer.explain_one(frow)
                top = ex["contributions"].head(10)[::-1]
                fig, ax = plt.subplots(figsize=(7, 3.8))
                ax.barh(top.index, top.values, color=["#d62728" if v > 0 else "#1f77b4" for v in top.values])
                ax.set(title="SHAP contribution to churn log-odds (red = raises risk)")
                st.pyplot(fig)

with tab_batch:
    st.write(
        "Upload a CSV/XLSX of raw transactions (columns: Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country)."
    )
    up = st.file_uploader("Transactions file", type=["csv", "xlsx"])
    if up is not None and scorer is not None:
        raw = pd.read_excel(up) if up.name.endswith("xlsx") else pd.read_csv(up)
        try:
            res, _ = scorer.score_transactions(raw, explain=True)
            st.success(f"Scored {len(res):,} customers.")
            st.dataframe(res.sort_values("churn_probability", ascending=False).head(100), width="stretch", hide_index=True)
            st.download_button("Download CSV", res.drop(columns=["explanation"]).to_csv(index=False), "scored_customers.csv", "text/csv")
            from matplotlib.backends.backend_pdf import PdfPages

            buf = io.BytesIO()
            with PdfPages(buf) as pdf:
                fig, ax = plt.subplots(figsize=(8.3, 5))
                ax.hist(res["churn_probability"], bins=30)
                ax.set(
                    title=f"Churn probability - {len(res):,} customers ({(res['risk_band'] == 'high').sum()} high risk)",
                    xlabel="probability",
                )
                pdf.savefig(fig)
            st.download_button("Download PDF summary", buf.getvalue(), "scoring_report.pdf", "application/pdf")
        except ValueError as exc:
            st.error(str(exc))
