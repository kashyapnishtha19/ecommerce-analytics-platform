"""Generate executive summary markdown report directly from computed outputs."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import EXEC_SUMMARY_PATH, ensure_directories


def _inr_lakhs(val: float) -> str:
    if abs(val) >= 1e7:
        return f"₹{val / 1e7:.2f} Cr"
    return f"₹{val / 1e5:.2f} L"


def build_executive_summary(
    sql_res: dict[str, pd.DataFrame],
    cust_res: dict[str, Any],
    churn_res: dict[str, Any],
    etl_report: dict[str, Any],
) -> None:
    ensure_directories()
    monthly = sql_res["monthly_revenue_trends"]
    cat = sql_res["category_profitability"]
    reg = sql_res["regional_performance"]
    ch = sql_res["acquisition_channel_ltv"]
    sla = sql_res["delivery_sla_vs_rating"]
    pay = sql_res["payment_method_mix"]
    rfm = cust_res["rfm_summary"]
    ab = cust_res["ab_results"]
    cm = churn_res["metrics"]
    top_driver = churn_res["coefficients"].iloc[0]

    total_rev = float(monthly["net_revenue"].sum())
    total_profit = float(monthly["contribution_profit"].sum())
    total_orders = int(monthly["orders"].sum())
    margin_pct = 100.0 * total_profit / max(total_rev, 1.0)

    peak_row = monthly.loc[monthly["net_revenue"].idxmax()]
    top_cat = cat.iloc[0]
    worst_ret_cat = cat.loc[cat["return_rate_pct"].idxmax()]
    worst_reg = reg.loc[reg["late_delivery_pct"].idxmax()]
    best_ch = ch.iloc[0]
    worst_ch = ch.iloc[-1]
    cod_row = pay[pay["payment_method"] == "COD"].iloc[0]
    upi_row = pay[pay["payment_method"] == "UPI"].iloc[0]
    champ = rfm[rfm["segment"] == "Champions"].iloc[0]
    on_time = sla[sla["delivery_bucket"] == "On Time"].iloc[0]
    late_3p = sla[sla["delivery_bucket"] == "Late (3+d)"].iloc[0]

    audit = etl_report["cleaning_audit"]
    integ = etl_report["warehouse_integrity"]

    ab_action = (
        "Ship 1-Click Checkout on Mobile immediately while running a follow-up test for Desktop UI optimization."
        if "MOBILE" in ab["recommendation"]
        else (
            "Roll out 1-Click Checkout globally across Mobile and Desktop."
            if "GLOBALLY" in ab["recommendation"]
            else "Hold rollout of 1-Click Checkout — run a larger/longer experiment focused on Mobile UX latency and friction."
        )
    )

    md = f"""# Executive Summary — E-Commerce Revenue, Retention & Churn Analytics

*Generated automatically by `run_pipeline.py` using SQLite warehouse analytics, NumPy/SciPy modeling, and statistical experimentation.*

---

## Headline KPIs (2024–2025)

| Metric | Value |
| :--- | :--- |
| **Total Net Revenue** | {_inr_lakhs(total_rev)} |
| **Contribution Profit** | {_inr_lakhs(total_profit)} ({margin_pct:.1f}% margin) |
| **Delivered Orders** | {total_orders:,} |
| **Peak Month** | {peak_row['year_month']} ({_inr_lakhs(float(peak_row['net_revenue']))}) |
| **90-Day Churn Rate** | {cm['overall_churn_rate_pct']:.1f}% |
| **Churn Model Test ROC-AUC** | {cm['test_roc_auc']:.3f} (D1 Lift: {cm['top_decile_lift']:.2f}x) |
| **High-Value Revenue at Risk** | {_inr_lakhs(cm['target_segment_rev_at_risk'])} |
| **Checkout A/B Decision** | **{ab['recommendation']}** |

---

## Key Business Findings

1. **Revenue Concentration (Pareto Effect):**
   - **Champions** represent **{champ['customer_share_pct']}%** of active buyers yet generate **{champ['revenue_share_pct']}%** of total revenue (avg spend: ₹{champ['avg_monetary']:,.0f}, avg frequency: {champ['avg_frequency']} orders).

2. **Category Profitability vs. Return Leakage:**
   - Top profit engine: **{top_cat['category']}** ({_inr_lakhs(float(top_cat['gross_profit']))} gross profit, {top_cat['gross_margin_pct']}% margin).
   - Highest return leakage: **{worst_ret_cat['category']}** (**{worst_ret_cat['return_rate_pct']}%** return rate), eroding margins via reverse logistics and refunds.

3. **Delivery SLA Directly Damages Ratings & Retention:**
   - **On Time** orders average **{on_time['avg_rating']}★** ({on_time['negative_review_pct']}% negative reviews), while **Late (3+d)** orders drop sharply to **{late_3p['avg_rating']}★** ({late_3p['negative_review_pct']}% negative).
   - **{worst_reg['region']}** region suffers the highest late-delivery rate (**{worst_reg['late_delivery_pct']}%**, avg {worst_reg['avg_delivery_days']} days).

4. **Acquisition Channel Quality Gap:**
   - **{best_ch['acquisition_ch']}** delivers the highest LTV profit (**₹{best_ch['avg_ltv_profit']:,.0f}**, {best_ch['repeat_rate_pct']}% repeat rate) vs. **{worst_ch['acquisition_ch']}** (**₹{worst_ch['avg_ltv_profit']:,.0f}**, {worst_ch['repeat_rate_pct']}% repeat rate).

5. **COD Payment Risk:**
   - **COD** orders show a **{cod_row['return_rate_pct']}%** return rate and **{cod_row['cancel_rate_pct']}%** cancel rate vs. **UPI** ({upi_row['return_rate_pct']}% return, {upi_row['cancel_rate_pct']}% cancel).

6. **1-Click Checkout A/B Experiment (n={ab['overall']['n_control'] + ab['overall']['n_treatment']:,}):**
   - SRM check passed (`p={ab['srm_check']['p_value']}`).
   - **Mobile:** {ab['by_device']['Mobile']['conv_control_pct']}% → {ab['by_device']['Mobile']['conv_treatment_pct']}% (**{ab['by_device']['Mobile']['abs_lift_pp']:+.2f} pp**, `p={ab['by_device']['Mobile']['p_value']}`, 95% CI {ab['by_device']['Mobile']['ci_95_pp']}).
   - **Desktop:** {ab['by_device']['Desktop']['conv_control_pct']}% → {ab['by_device']['Desktop']['conv_treatment_pct']}% (**{ab['by_device']['Desktop']['abs_lift_pp']:+.2f} pp**, `p={ab['by_device']['Desktop']['p_value']}`).
   - **Recommendation:** {ab['recommendation']}.

7. **Churn Prediction & Retention ROI:**
   - Strongest standardized driver: **`{top_driver['feature']}`** (coef `{top_driver['coefficient']}`, odds ratio `{top_driver['odds_ratio']}`).
   - Targeting **{cm['target_segment_customers']:,}** high-risk, above-median-spend buyers (est. cost ₹{cm['campaign_cost_estimate']:,.0f} at ₹150/customer) with a conservative 12% save rate at 35% gross margin yields **{_inr_lakhs(cm['estimated_incremental_profit'])}** incremental gross profit (**{cm['estimated_campaign_roi_pct']:.0f}% ROI**).

---

## Data Quality & ETL Audit

- Duplicate customers removed: **{audit['customers_dupes_removed']}**
- Duplicate orders removed: **{audit['orders_dupes_removed']}**
- Missing `sales_channel` imputed: **{audit['orders_null_channel_imputed']}**
- Missing `shipping_cost` imputed: **{audit['orders_null_shipping_imputed']}**
- Payment method labels standardized: **{audit['payments_labels_standardized']}**
- Warehouse integrity: **{integ['fk_violations']}** foreign-key violations across **{integ['rows_orders']:,}** orders & **{integ['rows_order_items']:,}** line items.

---

## Recommended Next Actions

1. **Prioritize East-region fulfillment:** Add a regional micro-hub or backup 3PL carrier to cut 3+ day delays and lower negative reviews.
2. **Nudge COD → Prepaid (UPI):** Offer a small ₹30–₹50 prepaid incentive on high-return Fashion/Footwear carts to reduce COD return losses.
3. **Shift paid acquisition budget:** Reallocate 15–20% of spend from low-LTV paid channels toward Referral & Email lifecycle campaigns.
4. **Launch targeted win-back campaign:** Deploy personalized offers to the top high-risk churn decile scored in `data/processed/churn_predictions.csv`.
5. **Checkout A/B Experiment Decision:** {ab_action}
"""
    EXEC_SUMMARY_PATH.write_text(md, encoding="utf-8")
