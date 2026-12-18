# Executive Summary — E-Commerce Revenue, Retention & Churn Analytics

*Generated automatically by `run_pipeline.py` using SQLite warehouse analytics, NumPy/SciPy modeling, and statistical experimentation.*

---

## Headline KPIs (2024–2025)

| Metric | Value |
| :--- | :--- |
| **Total Net Revenue** | ₹4.46 Cr |
| **Contribution Profit** | ₹1.73 Cr (38.7% margin) |
| **Delivered Orders** | 8,245 |
| **Peak Month** | 2025-07 (₹27.96 L) |
| **90-Day Churn Rate** | 66.0% |
| **Churn Model Test ROC-AUC** | 0.788 (D1 Lift: 1.52x) |
| **High-Value Revenue at Risk** | ₹69.61 L |
| **Checkout A/B Decision** | **ITERATE — INCONCLUSIVE** |

---

## Key Business Findings

1. **Revenue Concentration (Pareto Effect):**
   - **Champions** represent **31.41%** of active buyers yet generate **52.96%** of total revenue (avg spend: ₹24,590, avg frequency: 4.36 orders).

2. **Category Profitability vs. Return Leakage:**
   - Top profit engine: **Electronics** (₹46.51 L gross profit, 30.01% margin).
   - Highest return leakage: **Fashion** (**16.69%** return rate), eroding margins via reverse logistics and refunds.

3. **Delivery SLA Directly Damages Ratings & Retention:**
   - **On Time** orders average **4.23★** (5.96% negative reviews), while **Late (3+d)** orders drop sharply to **2.48★** (53.22% negative).
   - **East** region suffers the highest late-delivery rate (**77.57%**, avg 6.6 days).

4. **Acquisition Channel Quality Gap:**
   - **Referral** delivers the highest LTV profit (**₹8,637**, 79.62% repeat rate) vs. **Paid Social** (**₹5,140**, 59.52% repeat rate).

5. **COD Payment Risk:**
   - **COD** orders show a **15.66%** return rate and **9.46%** cancel rate vs. **UPI** (9.93% return, 4.53% cancel).

6. **1-Click Checkout A/B Experiment (n=12,000):**
   - SRM check passed (`p=0.5468`).
   - **Mobile:** 12.39% → 13.49% (**+1.10 pp**, `p=0.14757`, 95% CI [-0.39, 2.58]).
   - **Desktop:** 16.97% → 16.52% (**-0.45 pp**, `p=0.69772`).
   - **Recommendation:** ITERATE — INCONCLUSIVE.

7. **Churn Prediction & Retention ROI:**
   - Strongest standardized driver: **`recency_days`** (coef `1.2652`, odds ratio `3.5437`).
   - Targeting **249** high-risk, above-median-spend buyers (est. cost ₹37,350 at ₹150/customer) with a conservative 12% save rate at 35% gross margin yields **₹2.92 L** incremental gross profit (**683% ROI**).

---

## Data Quality & ETL Audit

- Duplicate customers removed: **35**
- Duplicate orders removed: **60**
- Missing `sales_channel` imputed: **14**
- Missing `shipping_cost` imputed: **14**
- Payment method labels standardized: **90**
- Warehouse integrity: **0** foreign-key violations across **9,827** orders & **17,394** line items.

---

## Recommended Next Actions

1. **Prioritize East-region fulfillment:** Add a regional micro-hub or backup 3PL carrier to cut 3+ day delays and lower negative reviews.
2. **Nudge COD → Prepaid (UPI):** Offer a small ₹30–₹50 prepaid incentive on high-return Fashion/Footwear carts to reduce COD return losses.
3. **Shift paid acquisition budget:** Reallocate 15–20% of spend from low-LTV paid channels toward Referral & Email lifecycle campaigns.
4. **Launch targeted win-back campaign:** Deploy personalized offers to the top high-risk churn decile scored in `data/processed/churn_predictions.csv`.
5. **Checkout A/B Experiment Decision:** Hold rollout of 1-Click Checkout — run a larger/longer experiment focused on Mobile UX latency and friction.
