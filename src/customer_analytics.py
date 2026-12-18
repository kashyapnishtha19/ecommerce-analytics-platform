"""Customer Analytics: RFM + K-Means Segmentation, Cohort Retention & A/B Test Analysis."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import ANALYSIS_CUTOFF, DB_PATH, PROCESSED_DIR, RANDOM_SEED, ensure_directories


def _kmeans_numpy(X: np.ndarray, k: int = 4, n_init: int = 12, max_iter: int = 100, seed: int = RANDOM_SEED) -> tuple[np.ndarray, float]:
    """Pure NumPy K-Means with k-means++ initialization and inertia selection."""
    rng = np.random.default_rng(seed)
    n_samples = X.shape[0]
    best_labels = np.zeros(n_samples, dtype=int)
    best_inertia = np.inf

    for _ in range(n_init):
        # k-means++ init
        centers = np.empty((k, X.shape[1]), dtype=float)
        centers[0] = X[rng.integers(0, n_samples)]
        for c in range(1, k):
            dists = np.min(np.linalg.norm(X[:, None, :] - centers[None, :c, :], axis=2) ** 2, axis=1)
            probs = dists / np.maximum(dists.sum(), 1e-12)
            centers[c] = X[rng.choice(n_samples, p=probs)]

        labels = np.zeros(n_samples, dtype=int)
        for _ in range(max_iter):
            dist_matrix = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
            new_labels = np.argmin(dist_matrix, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    centers[c] = X[mask].mean(axis=0)

        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()

    return best_labels, best_inertia


def compute_rfm_segmentation(conn: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute customer-level RFM metrics and assign business-labeled K-Means segments."""
    query = f"""
    WITH order_vals AS (
        SELECT
            o.order_id,
            o.customer_id,
            o.order_date,
            SUM(oi.quantity * oi.unit_price) - o.discount_amount AS net_rev
        FROM orders o
        JOIN order_items oi ON o.order_id = oi.order_id
        WHERE o.status = 'Delivered'
        GROUP BY o.order_id
    )
    SELECT
        customer_id,
        CAST(julianday('{ANALYSIS_CUTOFF}') - julianday(MAX(order_date)) AS INTEGER) AS recency_days,
        COUNT(DISTINCT order_id) AS frequency,
        ROUND(SUM(net_rev), 2) AS monetary
    FROM order_vals
    GROUP BY customer_id;
    """
    rfm = pd.read_sql_query(query, conn)

    # Log-transform skewed F and M, standardize all three features
    feats = np.column_stack(
        [
            rfm["recency_days"].to_numpy(dtype=float),
            np.log1p(rfm["frequency"].to_numpy(dtype=float)),
            np.log1p(rfm["monetary"].to_numpy(dtype=float)),
        ]
    )
    feats_std = (feats - feats.mean(axis=0)) / np.maximum(feats.std(axis=0), 1e-8)

    labels, _ = _kmeans_numpy(feats_std, k=4, seed=RANDOM_SEED)
    rfm["cluster"] = labels

    # Assign intuitive business names sorted by composite value score (high M & F, low R)
    cluster_stats = rfm.groupby("cluster").agg(
        avg_r=("recency_days", "mean"),
        avg_f=("frequency", "mean"),
        avg_m=("monetary", "mean"),
    )
    # Rank each metric: lower recency is better, higher freq/monetary is better
    score = (
        (-cluster_stats["avg_r"]).rank(pct=True) * 0.35
        + cluster_stats["avg_f"].rank(pct=True) * 0.30
        + cluster_stats["avg_m"].rank(pct=True) * 0.35
    )
    ordered_clusters = score.sort_values(ascending=False).index.tolist()
    name_map = {
        ordered_clusters[0]: "Champions",
        ordered_clusters[1]: "Loyal Customers",
        ordered_clusters[2]: "At-Risk / Slipping",
        ordered_clusters[3]: "Dormant / Hibernating",
    }
    rfm["segment"] = rfm["cluster"].map(name_map)

    summary = (
        rfm.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
        .reset_index()
    )
    summary["customer_share_pct"] = (100 * summary["customers"] / summary["customers"].sum()).round(2)
    summary["revenue_share_pct"] = (100 * summary["total_revenue"] / summary["total_revenue"].sum()).round(2)
    summary[["avg_recency_days", "avg_frequency", "avg_monetary", "total_revenue"]] = summary[
        ["avg_recency_days", "avg_frequency", "avg_monetary", "total_revenue"]
    ].round(2)

    order_rank = ["Champions", "Loyal Customers", "At-Risk / Slipping", "Dormant / Hibernating"]
    summary["sort_key"] = summary["segment"].map({s: i for i, s in enumerate(order_rank)})
    summary = summary.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)

    return rfm, summary


def compute_cohort_retention(conn: sqlite3.Connection) -> pd.DataFrame:
    """Monthly acquisition cohort retention matrix (% of cohort still buying at month M+k)."""
    orders = pd.read_sql_query(
        "SELECT customer_id, order_date FROM orders WHERE status = 'Delivered'",
        conn,
    )
    orders["order_month"] = pd.to_datetime(orders["order_date"]).dt.to_period("M")
    orders["cohort_month"] = orders.groupby("customer_id")["order_month"].transform("min")
    orders["cohort_index"] = (orders["order_month"] - orders["cohort_month"]).apply(lambda x: x.n)

    cohort_counts = (
        orders.groupby(["cohort_month", "cohort_index"])["customer_id"]
        .nunique()
        .reset_index(name="active_users")
    )
    matrix = cohort_counts.pivot(index="cohort_month", columns="cohort_index", values="active_users")
    # Keep first 12 months offset (M0..M11) and latest 12 cohorts with meaningful maturity
    cols = [c for c in range(12) if c in matrix.columns]
    matrix = matrix[cols]
    cohort_sizes = matrix[0]
    retention = matrix.divide(cohort_sizes, axis=0) * 100.0
    retention.index = retention.index.astype(str)
    retention.columns = [f"M{c}" for c in retention.columns]
    retention.insert(0, "cohort_size", cohort_sizes.astype(int).values)
    # Focus on 2024-01 to 2025-06 so cohorts have follow-up history
    if len(retention) > 18:
        retention = retention.iloc[:18]
    return retention.round(1)


def analyze_ab_experiment(conn: sqlite3.Connection) -> dict[str, Any]:
    """Perform SRM check, overall & device-stratified z-test + Revenue/Session lift."""
    df = pd.read_sql_query("SELECT * FROM ab_experiments", conn)

    def _two_prop_test(sub: pd.DataFrame) -> dict[str, Any]:
        c = sub[sub["variant"] == "Control"]
        t = sub[sub["variant"] == "Treatment"]
        n_c, x_c = len(c), int(c["converted"].sum())
        n_t, x_t = len(t), int(t["converted"].sum())
        p_c, p_t = x_c / n_c, x_t / n_t
        p_pool = (x_c + x_t) / (n_c + n_t)
        se = float(np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t)))
        z = (p_t - p_c) / max(se, 1e-12)
        p_val = float(2 * (1 - stats.norm.cdf(abs(z))))
        se_diff = float(np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t))
        ci_low = (p_t - p_c) - 1.96 * se_diff
        ci_high = (p_t - p_c) + 1.96 * se_diff

        # Welch's t-test on revenue per session
        _, rps_p = stats.ttest_ind(t["order_value"], c["order_value"], equal_var=False)
        return {
            "n_control": n_c,
            "n_treatment": n_t,
            "conv_control_pct": round(100 * p_c, 2),
            "conv_treatment_pct": round(100 * p_t, 2),
            "abs_lift_pp": round(100 * (p_t - p_c), 2),
            "rel_lift_pct": round(100 * (p_t - p_c) / max(p_c, 1e-12), 2),
            "ci_95_pp": [round(100 * ci_low, 2), round(100 * ci_high, 2)],
            "z_stat": round(float(z), 3),
            "p_value": round(p_val, 5),
            "significant_at_5pct": bool(p_val < 0.05),
            "rps_control": round(float(c["order_value"].mean()), 2),
            "rps_treatment": round(float(t["order_value"].mean()), 2),
            "rps_p_value": round(float(rps_p), 5),
        }

    overall = _two_prop_test(df)
    # Sample Ratio Mismatch (SRM) chi-square test (expect 50/50)
    obs = [overall["n_control"], overall["n_treatment"]]
    srm_chi2, srm_p = stats.chisquare(f_obs=obs, f_exp=[len(df) / 2, len(df) / 2])

    segments = {}
    for dev in ("Mobile", "Desktop"):
        segments[dev] = _two_prop_test(df[df["device_type"] == dev])

    recommendation = (
        "SHIP TO MOBILE FIRST (and monitor Desktop)"
        if (segments["Mobile"]["significant_at_5pct"] and not segments["Desktop"]["significant_at_5pct"])
        else ("SHIP GLOBALLY" if overall["significant_at_5pct"] else "ITERATE — INCONCLUSIVE")
    )

    return {
        "srm_check": {
            "chi2": round(float(srm_chi2), 4),
            "p_value": round(float(srm_p), 4),
            "passed": bool(srm_p >= 0.01),
        },
        "overall": overall,
        "by_device": segments,
        "recommendation": recommendation,
    }


def run_customer_analytics() -> dict[str, Any]:
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        rfm, rfm_summary = compute_rfm_segmentation(conn)
        cohort_matrix = compute_cohort_retention(conn)
        ab_results = analyze_ab_experiment(conn)

    rfm.to_csv(PROCESSED_DIR / "rfm_customers.csv", index=False)
    rfm_summary.to_csv(PROCESSED_DIR / "rfm_summary.csv", index=False)
    cohort_matrix.to_csv(PROCESSED_DIR / "cohort_retention.csv")
    (PROCESSED_DIR / "ab_test_results.json").write_text(json.dumps(ab_results, indent=2), encoding="utf-8")

    return {
        "rfm": rfm,
        "rfm_summary": rfm_summary,
        "cohort_matrix": cohort_matrix,
        "ab_results": ab_results,
    }


if __name__ == "__main__":
    out = run_customer_analytics()
    print("\n=== RFM Summary ===")
    print(out["rfm_summary"].to_string(index=False))
    print("\n=== A/B Test Results ===")
    print(json.dumps(out["ab_results"], indent=2))
