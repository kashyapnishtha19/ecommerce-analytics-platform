"""Single-command runner for the E-Commerce Revenue, Retention & Churn Analytics Platform."""

from __future__ import annotations

import time

from src.churn_model import run_churn_model
from src.customer_analytics import run_customer_analytics
from src.etl_pipeline import run_etl
from src.generate_data import generate_raw_datasets
from src.report_builder import build_executive_summary
from src.sql_analytics import run_sql_analytics
from src.visualization import generate_all_visuals


def main() -> None:
    t0 = time.perf_counter()
    print("[1/6] Generating realistic raw e-commerce CSV datasets...")
    raw_counts = generate_raw_datasets()
    print("      Rows generated:", raw_counts)

    print("[2/6] Running ETL pipeline (data cleaning, deduplication & SQLite warehouse load)...")
    etl_report = run_etl()
    print("      Cleaning audit:", etl_report["cleaning_audit"])

    print("[3/6] Executing SQL analytics suite (CTEs, window functions, SLA & margins)...")
    sql_res = run_sql_analytics()
    print(f"      Executed {len(sql_res)} analytical SQL queries.")

    print("[4/6] Running RFM K-Means segmentation, cohort retention & A/B test analysis...")
    cust_res = run_customer_analytics()
    print(f"      A/B test recommendation: {cust_res['ab_results']['recommendation']}")

    print("[5/6] Training L2 Logistic Regression churn model & sizing Revenue-at-Risk...")
    churn_res = run_churn_model()
    cm = churn_res["metrics"]
    print(
        f"      Test ROC-AUC: {cm['test_roc_auc']:.4f} | Top-decile lift: {cm['top_decile_lift']:.2f}x | "
        f"Est. ROI: {cm['estimated_campaign_roi_pct']:.1f}%"
    )

    print("[6/6] Rendering executive PNG charts, interactive HTML dashboard & markdown summary...")
    visual_paths = generate_all_visuals(sql_res, cust_res, churn_res, etl_report)
    build_executive_summary(sql_res, cust_res, churn_res, etl_report)
    print(f"      Generated {len(visual_paths)} visual artifacts.")

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.2f}s! Open reports/dashboard.html or reports/executive_summary.md.")


if __name__ == "__main__":
    main()
