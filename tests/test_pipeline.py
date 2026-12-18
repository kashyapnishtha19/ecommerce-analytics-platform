"""Unit & integration tests verifying ETL integrity, analytics & model quality."""

from __future__ import annotations

import json
import sqlite3
import unittest

import pandas as pd

from src.config import DASHBOARD_HTML_PATH, DB_PATH, EXEC_SUMMARY_PATH, FIGURES_DIR, PROCESSED_DIR


class TestEcommerceAnalyticsPlatform(unittest.TestCase):
    def test_warehouse_exists_and_fk_clean(self) -> None:
        self.assertTrue(DB_PATH.exists(), "SQLite warehouse missing.")
        with sqlite3.connect(DB_PATH) as conn:
            violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
            self.assertEqual(violations, [], f"Foreign key violations found: {violations}")
            n_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
            self.assertGreater(n_orders, 5000)

    def test_etl_audit_remediated_defects(self) -> None:
        audit = json.loads((PROCESSED_DIR / "etl_audit.json").read_text(encoding="utf-8"))
        c = audit["cleaning_audit"]
        self.assertGreater(c["customers_dupes_removed"], 0)
        self.assertGreater(c["orders_dupes_removed"], 0)
        self.assertGreater(c["orders_null_channel_imputed"], 0)
        self.assertGreater(c["payments_labels_standardized"], 0)

    def test_sql_outputs_non_empty(self) -> None:
        expected = [
            "sql_monthly_revenue_trends.csv",
            "sql_category_profitability.csv",
            "sql_regional_performance.csv",
            "sql_acquisition_channel_ltv.csv",
            "sql_delivery_sla_vs_rating.csv",
            "sql_payment_method_mix.csv",
            "sql_top_products_by_profit.csv",
        ]
        for fname in expected:
            path = PROCESSED_DIR / fname
            self.assertTrue(path.exists(), f"Missing {fname}")
            df = pd.read_csv(path)
            self.assertGreater(len(df), 0, f"Empty {fname}")

    def test_rfm_shares_sum_to_100(self) -> None:
        rfm_sum = pd.read_csv(PROCESSED_DIR / "rfm_summary.csv")
        self.assertEqual(len(rfm_sum), 4)
        self.assertAlmostEqual(rfm_sum["customer_share_pct"].sum(), 100.0, delta=0.2)
        self.assertAlmostEqual(rfm_sum["revenue_share_pct"].sum(), 100.0, delta=0.2)

    def test_cohort_m0_is_100_pct(self) -> None:
        cohort = pd.read_csv(PROCESSED_DIR / "cohort_retention.csv", index_col=0)
        self.assertTrue((cohort["M0"] == 100.0).all())

    def test_ab_test_srm_and_structure(self) -> None:
        ab = json.loads((PROCESSED_DIR / "ab_test_results.json").read_text(encoding="utf-8"))
        self.assertTrue(ab["srm_check"]["passed"], "SRM check unexpectedly failed.")
        self.assertIn("Mobile", ab["by_device"])
        self.assertIn("Desktop", ab["by_device"])

    def test_churn_model_discriminates_above_random(self) -> None:
        cm = json.loads((PROCESSED_DIR / "churn_metrics.json").read_text(encoding="utf-8"))
        self.assertGreater(cm["test_roc_auc"], 0.62, "Churn model AUC too low.")
        self.assertGreater(cm["top_decile_lift"], 1.15, "Top decile lift too low.")
        preds = pd.read_csv(PROCESSED_DIR / "churn_predictions.csv")
        self.assertTrue(((preds["churn_probability"] >= 0) & (preds["churn_probability"] <= 1)).all())

    def test_reports_and_figures_generated(self) -> None:
        self.assertTrue(EXEC_SUMMARY_PATH.exists())
        self.assertTrue(DASHBOARD_HTML_PATH.exists())
        pngs = list(FIGURES_DIR.glob("*.png"))
        self.assertEqual(len(pngs), 6, f"Expected 6 figures, found {len(pngs)}")


if __name__ == "__main__":
    unittest.main()
