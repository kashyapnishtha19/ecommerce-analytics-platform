# E-Commerce Revenue, Retention & Churn Analytics Platform

An end-to-end **Data Analytics & Decision Science** project simulating a multi-region D2C e-commerce platform (2024–2025). It covers the complete analytics lifecycle: **raw messy data → ETL cleaning & SQLite relational warehouse → analytical SQL (CTEs & window functions) → RFM K-Means segmentation → cohort retention → leak-free churn prediction → A/B experimentation → interactive executive dashboard.**

> **Zero fragile dependencies:** The full pipeline runs out of the box with just `numpy`, `pandas`, `scipy`, `matplotlib`, and Python's built-in `sqlite3` / `unittest`.

---

## Architecture

```mermaid
flowchart LR
    A["Raw Messy CSVs<br/>(7 tables, defects injected)"] --> B["ETL Pipeline<br/>(Audit, Dedupe, Impute)"]
    B --> C["SQLite Warehouse<br/>(FKs, Checks, Indexes)"]
    C --> D["SQL Analytics Suite<br/>(7 CTE & Window Queries)"]
    C --> E["Customer Analytics<br/>(RFM K-Means, Cohorts, A/B)"]
    C --> F["Churn Model<br/>(L2 Logistic Regression)"]
    D --> G["Executive Dashboard<br/>(HTML + 6 PNGs + Summary)"]
    E --> G
    F --> G
```

---

## Key Capabilities & Highlights

| Layer | What It Does |
| :--- | :--- |
| **Data Engineering (`src/etl_pipeline.py`)** | Detects & removes duplicate customers/orders, imputes missing shipping & channel values, standardizes casing/whitespace (`VIP`, `UPI`, `COD`, `Delhi NCR`), enforces foreign keys & positive price/qty checks in SQLite. |
| **SQL Analytics (`sql/analytics_queries.sql`)** | 7 production-style queries using CTEs, `LAG`, `SUM() OVER`, `RANK()`, `julianday`, and `strftime` for MoM growth, cumulative revenue, category margins, return leakage, regional SLA latency, channel LTV, payment risk, and top products. |
| **RFM + K-Means (`src/customer_analytics.py`)** | Log-transforms & standardizes Recency/Frequency/Monetary metrics, fits pure NumPy K-Means (with k-means++ init), labels segments (*Champions, Loyal Customers, At-Risk, Dormant*), and calculates revenue concentration. |
| **Cohort Retention** | Builds monthly acquisition retention matrices (M0–M11) and renders heatmap visualizations. |
| **A/B Testing Suite** | Runs Sample Ratio Mismatch (SRM) chi-square check, overall & device-stratified two-proportion z-tests with 95% confidence intervals, and Welch's t-test on revenue per session. |
| **Churn Prediction (`src/churn_model.py`)** | Leak-free observation cutoff (`2025-10-01`) over recently active buyers (last 180 days) predicting 90-day churn via L2-regularized Logistic Regression (`scipy.optimize.minimize`), reporting ROC-AUC, decile lift, standardized odds ratios, revenue-at-risk, and win-back campaign ROI. |
| **Dashboards & CI** | Auto-generates 6 executive PNG charts, a zero-CDN interactive `reports/dashboard.html`, a markdown executive memo (`reports/executive_summary.md`), an optional `app/streamlit_app.py`, and GitHub Actions CI (`.github/workflows/pipeline.yml`). |

---

## Sample Visuals

![Monthly Net Revenue & Contribution Margin](reports/figures/01_monthly_revenue_margin.png)

![Cohort Retention Heatmap](reports/figures/03_cohort_retention.png)

![Churn Model Diagnostics](reports/figures/05_churn_diagnostics.png)

---

## Project Structure

```text
ecommerce-analytics-platform/
├── .github/workflows/pipeline.yml   # Automated CI: pipeline + unit tests
├── app/streamlit_app.py             # Optional Streamlit + Plotly interactive app
├── data/
│   ├── raw/                         # Reproducible messy CSVs
│   └── processed/                   # SQLite warehouse + exported CSV/JSON outputs
├── reports/
│   ├── figures/                     # 6 publication-quality PNG charts
│   ├── dashboard.html               # Standalone interactive Executive Dashboard
│   └── executive_summary.md         # Auto-generated business recommendations memo
├── sql/
│   ├── schema.sql                   # Normalized relational schema + indexes
│   └── analytics_queries.sql        # 7 named analytical SQL queries
├── src/
│   ├── config.py
│   ├── generate_data.py
│   ├── etl_pipeline.py
│   ├── sql_analytics.py
│   ├── customer_analytics.py
│   ├── churn_model.py
│   ├── visualization.py
│   └── report_builder.py
├── tests/test_pipeline.py           # 8 unit & integration checks
├── requirements.txt
└── run_pipeline.py
```

---

## Quickstart

```bash
# 1. Install core dependencies
pip install -r requirements.txt

# 2. Run the full end-to-end pipeline (~20s)
python run_pipeline.py

# 3. Run unit & integration tests
python -m unittest discover -s tests -v

# 4. Open reports/dashboard.html in your browser!
```

*(Optional) Launch the interactive Streamlit web app:*

```bash
streamlit run app/streamlit_app.py
```

---

## Results Snapshot

See the auto-generated [reports/executive_summary.md](reports/executive_summary.md) for the exact headline KPIs, data cleaning audit, statistical test results, churn ROI calculation, and business recommendations.

## License

MIT — feel free to fork, extend with real Kaggle datasets (e.g., Olist, Online Retail II), and showcase in your portfolio.
