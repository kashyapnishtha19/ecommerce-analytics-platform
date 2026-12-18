"""Churn Prediction & Revenue-at-Risk Engine (pure NumPy + SciPy).

Implements a proper L2-regularized Logistic Regression using L-BFGS-B optimization,
stratified train/test split, ROC-AUC, precision/recall/F1, decile lift analysis,
and quantified retention ROI sizing.

Feature design avoids target leakage by using an observation window (up to
2025-10-01) and predicting whether a customer places zero delivered orders in
the subsequent 90-day churn horizon (2025-10-01 to 2025-12-31).
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import DB_PATH, PROCESSED_DIR, RANDOM_SEED, ensure_directories

OBS_CUTOFF = "2025-10-01"
HORIZON_END = "2025-12-31"
ACTIVE_LOOKBACK_DAYS = 180


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Fit L2-regularized logistic regression (intercept unpenalized)."""
    n, d = X.shape
    Xb = np.column_stack([np.ones(n), X])

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = Xb @ w
        p = _sigmoid(z)
        eps = 1e-12
        bce = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        reg = 0.5 * (lam / n) * np.sum(w[1:] ** 2)
        grad = (Xb.T @ (p - y)) / n
        grad[1:] += (lam / n) * w[1:]
        return float(bce + reg), grad

    res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x


def _predict_proba(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    Xb = np.column_stack([np.ones(len(X)), X])
    return _sigmoid(Xb @ w)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC via Mann-Whitney rank statistic."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _stratified_split(y: np.ndarray, test_ratio: float = 0.25, seed: int = RANDOM_SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)
    n_pos_t = max(1, int(len(idx_pos) * test_ratio))
    n_neg_t = max(1, int(len(idx_neg) * test_ratio))
    test_idx = np.concatenate([idx_pos[:n_pos_t], idx_neg[:n_neg_t]])
    train_idx = np.concatenate([idx_pos[n_pos_t:], idx_neg[n_neg_t:]])
    rng.shuffle(test_idx)
    rng.shuffle(train_idx)
    return train_idx, test_idx


def _build_feature_table(conn: sqlite3.Connection) -> pd.DataFrame:
    """Build leak-free customer feature matrix as of OBS_CUTOFF + 90-day churn target."""
    query = f"""
    WITH obs_orders AS (
        SELECT
            o.order_id,
            o.customer_id,
            o.order_date,
            o.status,
            o.discount_amount,
            CASE WHEN o.delivered_date IS NOT NULL AND o.delivered_date > o.promised_date THEN 1 ELSE 0 END AS is_late,
            SUM(oi.quantity * oi.unit_price) AS gross_rev
        FROM orders o
        JOIN order_items oi ON o.order_id = oi.order_id
        WHERE o.order_date < '{OBS_CUTOFF}'
        GROUP BY o.order_id
    ),
    obs_reviews AS (
        SELECT o.customer_id, AVG(r.rating) AS avg_rating
        FROM reviews r
        JOIN orders o ON r.order_id = o.order_id
        WHERE o.order_date < '{OBS_CUTOFF}'
        GROUP BY o.customer_id
    ),
    obs_pay AS (
        SELECT
            o.customer_id,
            AVG(CASE WHEN p.payment_method = 'COD' THEN 1.0 ELSE 0.0 END) AS cod_share
        FROM payments p
        JOIN orders o ON p.order_id = o.order_id
        WHERE o.order_date < '{OBS_CUTOFF}'
        GROUP BY o.customer_id
    ),
    future_active AS (
        SELECT DISTINCT customer_id
        FROM orders
        WHERE status = 'Delivered'
          AND order_date >= '{OBS_CUTOFF}'
          AND order_date <= '{HORIZON_END}'
    )
    SELECT
        c.customer_id,
        c.region,
        c.acquisition_ch,
        c.customer_tier,
        CAST(julianday('{OBS_CUTOFF}') - julianday(MAX(CASE WHEN oo.status = 'Delivered' THEN oo.order_date END)) AS REAL) AS recency_days,
        CAST(julianday('{OBS_CUTOFF}') - julianday(c.signup_date) AS REAL) AS tenure_days,
        COUNT(DISTINCT CASE WHEN oo.status = 'Delivered' THEN oo.order_id END) AS delivered_orders,
        COALESCE(SUM(CASE WHEN oo.status = 'Delivered' THEN oo.gross_rev - oo.discount_amount ELSE 0 END), 0) AS total_spend,
        COALESCE(AVG(CASE WHEN oo.status = 'Delivered' THEN oo.gross_rev - oo.discount_amount END), 0) AS avg_order_value,
        COALESCE(SUM(CASE WHEN oo.status = 'Returned' THEN 1.0 ELSE 0.0 END) / NULLIF(COUNT(DISTINCT oo.order_id), 0), 0) AS return_rate,
        COALESCE(AVG(CASE WHEN oo.status = 'Delivered' THEN oo.is_late END), 0) AS late_delivery_rate,
        COALESCE(SUM(oo.discount_amount) / NULLIF(SUM(oo.gross_rev), 0), 0) AS avg_discount_rate,
        COALESCE(rv.avg_rating, 3.8) AS avg_rating,
        COALESCE(op.cod_share, 0.0) AS cod_share,
        CASE WHEN fa.customer_id IS NULL THEN 1 ELSE 0 END AS churned_90d
    FROM customers c
    JOIN obs_orders oo      ON c.customer_id = oo.customer_id
    LEFT JOIN obs_reviews rv ON c.customer_id = rv.customer_id
    LEFT JOIN obs_pay op     ON c.customer_id = op.customer_id
    LEFT JOIN future_active fa ON c.customer_id = fa.customer_id
    GROUP BY c.customer_id
    HAVING delivered_orders >= 1 AND recency_days <= {ACTIVE_LOOKBACK_DAYS};
    """
    df = pd.read_sql_query(query, conn)
    df["order_freq_per_qtr"] = df["delivered_orders"] / np.maximum(df["tenure_days"] / 90.0, 0.25)
    df["is_paid_acq"] = df["acquisition_ch"].isin(["Paid Social", "Marketplace Ads"]).astype(float)
    df["is_east_region"] = (df["region"] == "East").astype(float)
    df["is_vip"] = (df["customer_tier"] == "VIP").astype(float)
    df["is_plus"] = (df["customer_tier"] == "Plus").astype(float)
    df["log_total_spend"] = np.log1p(df["total_spend"])
    return df


def run_churn_model() -> dict[str, Any]:
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        df = _build_feature_table(conn)

    feature_cols = [
        "recency_days",
        "tenure_days",
        "delivered_orders",
        "order_freq_per_qtr",
        "log_total_spend",
        "avg_order_value",
        "return_rate",
        "late_delivery_rate",
        "avg_discount_rate",
        "avg_rating",
        "cod_share",
        "is_paid_acq",
        "is_east_region",
        "is_vip",
        "is_plus",
    ]

    X_raw = df[feature_cols].to_numpy(dtype=float)
    y = df["churned_90d"].to_numpy(dtype=int)

    train_idx, test_idx = _stratified_split(y, test_ratio=0.25, seed=RANDOM_SEED)
    mu = X_raw[train_idx].mean(axis=0)
    sigma = np.maximum(X_raw[train_idx].std(axis=0), 1e-8)
    X_std = (X_raw - mu) / sigma

    weights = _fit_logistic_l2(X_std[train_idx], y[train_idx], lam=5.0)
    p_train = _predict_proba(X_std[train_idx], weights)
    p_test = _predict_proba(X_std[test_idx], weights)
    p_all = _predict_proba(X_std, weights)

    train_auc = _roc_auc(y[train_idx], p_train)
    test_auc = _roc_auc(y[test_idx], p_test)

    # Optimal threshold metrics at 0.50 (plus top-30% targeting evaluation)
    pred_bin = (p_test >= 0.5).astype(int)
    tp = int(np.sum((pred_bin == 1) & (y[test_idx] == 1)))
    fp = int(np.sum((pred_bin == 1) & (y[test_idx] == 0)))
    fn = int(np.sum((pred_bin == 0) & (y[test_idx] == 1)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    # Feature importance (standardized log-odds coefficients)
    coef_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "coefficient": np.round(weights[1:], 4),
            "odds_ratio": np.round(np.exp(weights[1:]), 4),
            "direction": np.where(weights[1:] > 0, "Increases Churn", "Reduces Churn"),
        }
    )
    coef_df["abs_coef"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False).drop(columns=["abs_coef"]).reset_index(drop=True)

    # Test decile lift table
    test_df = pd.DataFrame({"y_true": y[test_idx], "churn_prob": p_test})
    test_df["decile"] = pd.qcut(test_df["churn_prob"].rank(method="first", ascending=False), 10, labels=False) + 1
    base_rate = float(test_df["y_true"].mean())
    decile_df = (
        test_df.groupby("decile")
        .agg(
            customers=("y_true", "count"),
            churners=("y_true", "sum"),
            avg_pred_prob=("churn_prob", "mean"),
            actual_churn_rate=("y_true", "mean"),
        )
        .reset_index()
    )
    decile_df["lift"] = (decile_df["actual_churn_rate"] / max(base_rate, 1e-8)).round(2)
    decile_df["avg_pred_prob"] = (decile_df["avg_pred_prob"] * 100).round(2)
    decile_df["actual_churn_rate"] = (decile_df["actual_churn_rate"] * 100).round(2)

    # Score full customer base & quantify Revenue-at-Risk + targeted campaign ROI
    df["churn_probability"] = np.round(p_all, 4)
    df["risk_tier"] = pd.cut(
        df["churn_probability"],
        bins=[-0.01, 0.45, 0.70, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )
    # Estimate annual expected revenue at risk among active high-risk, high-value customers
    annualized_rev = df["total_spend"] / np.maximum(df["tenure_days"] / 365.0, 0.5)
    df["annualized_value"] = np.round(annualized_rev, 2)
    df["expected_rev_at_risk"] = np.round(df["churn_probability"] * df["annualized_value"], 2)

    risk_cutoff = float(df["churn_probability"].quantile(0.70))
    high_value_target = df[(df["churn_probability"] >= risk_cutoff) & (df["total_spend"] >= df["total_spend"].median())]
    target_rev_at_risk = float(high_value_target["expected_rev_at_risk"].sum())
    # Conservative retention campaign: ₹150 incentive/contact, 12% save rate, 35% gross margin
    incentive_cost = len(high_value_target) * 150.0
    saved_revenue = target_rev_at_risk * 0.12
    incremental_gross_profit = saved_revenue * 0.35
    net_roi_pct = ((incremental_gross_profit - incentive_cost) / max(incentive_cost, 1.0)) * 100.0

    metrics = {
        "n_customers_modeled": int(len(df)),
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "overall_churn_rate_pct": round(100 * float(y.mean()), 2),
        "train_roc_auc": round(train_auc, 4),
        "test_roc_auc": round(test_auc, 4),
        "precision_at_0_5": round(precision, 4),
        "recall_at_0_5": round(recall, 4),
        "f1_at_0_5": round(f1, 4),
        "top_decile_lift": float(decile_df.loc[decile_df["decile"] == 1, "lift"].iloc[0]),
        "total_expected_rev_at_risk": round(float(df["expected_rev_at_risk"].sum()), 2),
        "target_segment_customers": int(len(high_value_target)),
        "target_segment_rev_at_risk": round(target_rev_at_risk, 2),
        "campaign_cost_estimate": round(incentive_cost, 2),
        "estimated_saved_revenue_12pct": round(saved_revenue, 2),
        "estimated_incremental_profit": round(incremental_gross_profit, 2),
        "estimated_campaign_roi_pct": round(net_roi_pct, 1),
    }

    df.to_csv(PROCESSED_DIR / "churn_predictions.csv", index=False)
    coef_df.to_csv(PROCESSED_DIR / "churn_feature_importance.csv", index=False)
    decile_df.to_csv(PROCESSED_DIR / "churn_decile_lift.csv", index=False)
    (PROCESSED_DIR / "churn_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {
        "predictions": df,
        "coefficients": coef_df,
        "decile_lift": decile_df,
        "metrics": metrics,
    }


if __name__ == "__main__":
    out = run_churn_model()
    print("\n=== Churn Model Metrics ===")
    print(json.dumps(out["metrics"], indent=2))
    print("\n=== Top Feature Drivers ===")
    print(out["coefficients"].head(8).to_string(index=False))
