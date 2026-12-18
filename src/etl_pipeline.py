"""ETL Pipeline: Raw CSV ingestion, quality auditing, cleaning & SQLite loading."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RAW_DIR, SCHEMA_SQL, ensure_directories

PAYMENT_METHOD_MAP = {
    "upi": "UPI",
    "cod": "COD",
    "credit card": "Credit Card",
    "debit card": "Debit Card",
    "wallet": "Wallet",
}

CHANNEL_MAP = {
    "organic search": "Organic Search",
    "referral": "Referral",
    "paid social": "Paid Social",
    "email": "Email",
    "marketplace ads": "Marketplace Ads",
}


def _standardize_city(val: str) -> str:
    cleaned = " ".join(str(val).strip().split()).title()
    return cleaned.replace("Ncr", "NCR")


def clean_customers(df: pd.DataFrame, audit: dict[str, Any]) -> pd.DataFrame:
    raw_len = len(df)
    df = df.drop_duplicates(subset=["customer_id"], keep="first").copy()
    audit["customers_dupes_removed"] = raw_len - len(df)

    df["city"] = df["city"].map(_standardize_city)
    df["region"] = df["region"].astype(str).str.strip().str.title()
    df["acquisition_ch"] = (
        df["acquisition_ch"].astype(str).str.strip().str.lower().map(CHANNEL_MAP).fillna("Organic Search")
    )
    df["customer_tier"] = df["customer_tier"].astype(str).str.strip().str.title().replace({"Vip": "VIP"})
    df["signup_date"] = pd.to_datetime(df["signup_date"]).dt.strftime("%Y-%m-%d")
    return df


def clean_orders(df: pd.DataFrame, audit: dict[str, Any]) -> pd.DataFrame:
    raw_len = len(df)
    df = df.drop_duplicates(subset=["order_id"], keep="first").copy()
    audit["orders_dupes_removed"] = raw_len - len(df)

    null_channels = int(df["sales_channel"].isna().sum())
    null_shipping = int(df["shipping_cost"].isna().sum())
    audit["orders_null_channel_imputed"] = null_channels
    audit["orders_null_shipping_imputed"] = null_shipping

    mode_channel = df["sales_channel"].mode().iloc[0]
    df["sales_channel"] = df["sales_channel"].fillna(mode_channel).astype(str).str.strip()
    median_ship = float(df["shipping_cost"].median())
    df["shipping_cost"] = df["shipping_cost"].fillna(median_ship).clip(lower=0.0).round(2)
    df["discount_amount"] = df["discount_amount"].fillna(0.0).clip(lower=0.0).round(2)

    df["order_date"] = pd.to_datetime(df["order_date"]).dt.strftime("%Y-%m-%d")
    df["promised_date"] = pd.to_datetime(df["promised_date"]).dt.strftime("%Y-%m-%d")
    delivered = pd.to_datetime(df["delivered_date"], errors="coerce")
    df["delivered_date"] = delivered.dt.strftime("%Y-%m-%d").where(delivered.notna(), None)
    return df


def clean_payments(df: pd.DataFrame, audit: dict[str, Any]) -> pd.DataFrame:
    df = df.drop_duplicates(subset=["payment_id"], keep="first").copy()
    raw_methods = df["payment_method"].astype(str)
    normalized = raw_methods.str.strip().str.lower().map(PAYMENT_METHOD_MAP).fillna("UPI")
    audit["payments_labels_standardized"] = int((raw_methods != normalized).sum())
    df["payment_method"] = normalized
    df["payment_amount"] = df["payment_amount"].fillna(0.0).clip(lower=0.0).round(2)
    df["payment_status"] = df["payment_status"].astype(str).str.strip().str.title()
    return df


def _validate_integrity(conn: sqlite3.Connection) -> dict[str, int]:
    """Verify foreign key and business rule invariants in SQLite."""
    checks = {}
    fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
    if fk_violations:
        raise ValueError(f"Foreign key violations detected: {fk_violations[:5]}")
    checks["fk_violations"] = 0

    for tbl in ("customers", "products", "orders", "order_items", "payments", "reviews", "ab_experiments"):
        checks[f"rows_{tbl}"] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])

    invalid_prices = conn.execute("SELECT COUNT(*) FROM order_items WHERE unit_price <= 0 OR quantity <= 0").fetchone()[0]
    if invalid_prices:
        raise ValueError(f"Found {invalid_prices} invalid order_items rows.")
    checks["invalid_order_items"] = 0
    return checks


def run_etl() -> dict[str, Any]:
    """Load raw CSVs, audit/clean defects, build SQLite warehouse & validate."""
    ensure_directories()
    audit: dict[str, Any] = {}

    customers = clean_customers(pd.read_csv(RAW_DIR / "customers.csv"), audit)
    products = pd.read_csv(RAW_DIR / "products.csv").drop_duplicates(subset=["product_id"])
    orders = clean_orders(pd.read_csv(RAW_DIR / "orders.csv"), audit)
    order_items = pd.read_csv(RAW_DIR / "order_items.csv")
    payments = clean_payments(pd.read_csv(RAW_DIR / "payments.csv"), audit)
    reviews = pd.read_csv(RAW_DIR / "reviews.csv").drop_duplicates(subset=["review_id"])
    ab_exp = pd.read_csv(RAW_DIR / "ab_experiments.csv").drop_duplicates(subset=["session_id"])

    # Filter orphan references just in case
    valid_cust = set(customers["customer_id"])
    orders = orders[orders["customer_id"].isin(valid_cust)]
    valid_orders = set(orders["order_id"])
    order_items = order_items[order_items["order_id"].isin(valid_orders)]
    payments = payments[payments["order_id"].isin(valid_orders)]
    reviews = reviews[reviews["order_id"].isin(valid_orders)]

    # Rebuild SQLite warehouse cleanly
    if DB_PATH.exists():
        DB_PATH.unlink()

    schema_sql = SCHEMA_SQL.read_text(encoding="utf-8")
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(schema_sql)
        conn.execute("PRAGMA foreign_keys = ON;")

        customers.to_sql("customers", conn, if_exists="append", index=False)
        products.to_sql("products", conn, if_exists="append", index=False)
        orders.to_sql("orders", conn, if_exists="append", index=False)
        order_items.to_sql("order_items", conn, if_exists="append", index=False)
        payments.to_sql("payments", conn, if_exists="append", index=False)
        reviews.to_sql("reviews", conn, if_exists="append", index=False)
        ab_exp.to_sql("ab_experiments", conn, if_exists="append", index=False)

        conn.commit()
        integrity = _validate_integrity(conn)

    report = {"cleaning_audit": audit, "warehouse_integrity": integrity}
    (PROCESSED_DIR / "etl_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_etl(), indent=2))
