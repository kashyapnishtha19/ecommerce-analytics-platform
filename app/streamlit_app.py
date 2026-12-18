"""Optional Interactive Streamlit Dashboard.

Run after installing optional dependencies:
    pip install streamlit plotly
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PROCESSED_DIR  # noqa: E402

st.set_page_config(page_title="E-Commerce Analytics Platform", layout="wide")


@st.cache_data
def load_artifacts() -> dict:
    return {
        "monthly": pd.read_csv(PROCESSED_DIR / "sql_monthly_revenue_trends.csv"),
        "category": pd.read_csv(PROCESSED_DIR / "sql_category_profitability.csv"),
        "regional": pd.read_csv(PROCESSED_DIR / "sql_regional_performance.csv"),
        "channel": pd.read_csv(PROCESSED_DIR / "sql_acquisition_channel_ltv.csv"),
        "rfm": pd.read_csv(PROCESSED_DIR / "rfm_customers.csv"),
        "rfm_summary": pd.read_csv(PROCESSED_DIR / "rfm_summary.csv"),
        "cohort": pd.read_csv(PROCESSED_DIR / "cohort_retention.csv", index_col=0),
        "churn_pred": pd.read_csv(PROCESSED_DIR / "churn_predictions.csv"),
        "churn_coef": pd.read_csv(PROCESSED_DIR / "churn_feature_importance.csv"),
        "churn_metrics": json.loads((PROCESSED_DIR / "churn_metrics.json").read_text(encoding="utf-8")),
        "ab": json.loads((PROCESSED_DIR / "ab_test_results.json").read_text(encoding="utf-8")),
    }


if not (PROCESSED_DIR / "sql_monthly_revenue_trends.csv").exists():
    st.error("Pipeline outputs not found. Run `python run_pipeline.py` first.")
    st.stop()

data = load_artifacts()
cm = data["churn_metrics"]
ab = data["ab"]

st.title("E-Commerce Revenue, Retention & Churn Analytics Platform")
st.caption("SQLite Data Warehouse · RFM K-Means · Cohort Analysis · Churn Modeling · Checkout A/B Testing")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Retention & RFM", "Churn Risk Explorer", "Ops & A/B Test"])

with tab1:
    monthly = data["monthly"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Net Revenue", f"₹{monthly['net_revenue'].sum()/1e7:.2f} Cr")
    c2.metric("Contribution Profit", f"₹{monthly['contribution_profit'].sum()/1e5:.1f} L")
    c3.metric("Delivered Orders", f"{int(monthly['orders'].sum()):,}")
    c4.metric("Churn Model ROC-AUC", f"{cm['test_roc_auc']:.3f}", f"{cm['top_decile_lift']:.2f}x top-decile lift")

    fig_rev = px.bar(monthly, x="year_month", y="net_revenue", title="Monthly Net Revenue", color="profit_margin_pct", color_continuous_scale="Tealgrn")
    st.plotly_chart(fig_rev, use_container_width=True)

    fig_cat = px.bar(data["category"], x="category", y="gross_profit", color="return_rate_pct", title="Gross Profit & Return Rate by Category", color_continuous_scale="RdYlGn_r")
    st.plotly_chart(fig_cat, use_container_width=True)

with tab2:
    st.subheader("RFM + K-Means Segments")
    st.dataframe(data["rfm_summary"], use_container_width=True)
    fig_rfm = px.scatter(data["rfm"], x="recency_days", y="monetary", color="segment", hover_data=["customer_id", "frequency"], title="Customer RFM Space (Recency vs. Monetary)")
    st.plotly_chart(fig_rfm, use_container_width=True)

    st.subheader("Monthly Cohort Retention (%)")
    cohort_vals = data["cohort"].drop(columns=["cohort_size"])
    fig_coh = px.imshow(cohort_vals, text_auto=".0f", color_continuous_scale="YlGnBu", aspect="auto")
    st.plotly_chart(fig_coh, use_container_width=True)

with tab3:
    st.subheader("Interactive Churn Risk Filter")
    min_prob = st.slider("Minimum Churn Probability", 0.0, 1.0, 0.70, 0.05)
    region_filter = st.multiselect("Region", sorted(data["churn_pred"]["region"].unique()), default=sorted(data["churn_pred"]["region"].unique()))
    filtered = data["churn_pred"][(data["churn_pred"]["churn_probability"] >= min_prob) & (data["churn_pred"]["region"].isin(region_filter))]

    k1, k2, k3 = st.columns(3)
    k1.metric("Flagged Customers", f"{len(filtered):,}")
    k2.metric("Expected Revenue at Risk", f"₹{filtered['expected_rev_at_risk'].sum()/1e5:.2f} L")
    k3.metric("Avg Churn Prob.", f"{filtered['churn_probability'].mean()*100:.1f}%" if len(filtered) else "0.0%")

    st.dataframe(filtered.sort_values("expected_rev_at_risk", ascending=False).head(100), use_container_width=True)
    fig_coef = px.bar(data["churn_coef"].head(12).sort_values("coefficient"), x="coefficient", y="feature", orientation="h", color="direction", title="Top Churn Drivers (Standardized Log-Odds)")
    st.plotly_chart(fig_coef, use_container_width=True)

with tab4:
    st.subheader("Regional Delivery SLA & Profitability")
    st.dataframe(data["regional"], use_container_width=True)
    st.subheader(f"1-Click Checkout A/B Test — {ab['recommendation']}")
    st.json(ab)
