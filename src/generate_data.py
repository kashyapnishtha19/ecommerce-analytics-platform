"""Generate realistic, intentionally messy e-commerce CSV datasets.

Includes realistic business dynamics:
- Seasonality (festive Q4 spike) and organic growth trend (2024–2025)
- Regional shipping latency & SLA impact on customer reviews and churn
- Channel differences in repeat purchase behavior and LTV
- Higher return rates for COD orders and Fashion/Footwear categories
- Intentional data quality defects (duplicates, casing drift, whitespace, nulls)
  so the ETL cleaning pipeline performs genuine remediation.
- Randomized checkout A/B experiment logs (Control vs. Treatment) with
  device-level heterogeneity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    END_DATE,
    N_CUSTOMERS,
    N_PRODUCTS,
    RANDOM_SEED,
    RAW_DIR,
    START_DATE,
    ensure_directories,
)


def _generate_products(rng: np.random.Generator) -> pd.DataFrame:
    categories = {
        "Electronics": (["Audio", "Wearables", "Accessories", "Smart Home"], (800, 9500), (0.62, 0.78)),
        "Fashion": (["Men Apparel", "Women Apparel", "Ethnic", "Outerwear"], (450, 3200), (0.38, 0.56)),
        "Footwear": (["Sneakers", "Formal", "Sports", "Sandals"], (600, 4200), (0.42, 0.58)),
        "Beauty & Care": (["Skincare", "Haircare", "Fragrance", "Grooming"], (250, 2200), (0.30, 0.48)),
        "Home & Kitchen": (["Cookware", "Decor", "Storage", "Appliances"], (400, 5500), (0.45, 0.65)),
        "Sports & Fitness": (["Equipment", "Activewear", "Supplements"], (350, 4800), (0.40, 0.60)),
    }
    adjectives = ["Pro", "Edge", "Classic", "Lite", "Prime", "Aura", "Flex", "Core", "Nova", "Eco"]

    rows = []
    cat_names = list(categories.keys())
    for i in range(1, N_PRODUCTS + 1):
        cat = cat_names[(i - 1) % len(cat_names)]
        subcats, price_rng, cost_ratio_rng = categories[cat]
        subcat = str(rng.choice(subcats))
        list_price = round(float(rng.uniform(*price_rng)) / 10) * 10 - 1
        list_price = max(list_price, 199.0)
        cost_ratio = float(rng.uniform(*cost_ratio_rng))
        unit_cost = round(list_price * cost_ratio, 2)
        rows.append(
            {
                "product_id": f"PRD-{i:04d}",
                "product_name": f"{rng.choice(adjectives)} {subcat} {i:03d}",
                "category": cat,
                "subcategory": subcat,
                "unit_cost": unit_cost,
                "list_price": round(list_price, 2),
            }
        )
    return pd.DataFrame(rows)


def _generate_customers(rng: np.random.Generator) -> pd.DataFrame:
    region_cities = {
        "West": ["Mumbai", "Pune", "Ahmedabad", "Surat"],
        "North": ["Delhi NCR", "Jaipur", "Lucknow", "Chandigarh"],
        "South": ["Bengaluru", "Hyderabad", "Chennai", "Kochi"],
        "East": ["Kolkata", "Bhubaneswar", "Patna", "Guwahati"],
    }
    regions = ["West", "North", "South", "East"]
    region_probs = [0.30, 0.27, 0.28, 0.15]

    channels = ["Organic Search", "Referral", "Paid Social", "Email", "Marketplace Ads"]
    channel_probs = [0.28, 0.14, 0.30, 0.12, 0.16]

    tiers = ["Standard", "Plus", "VIP"]
    tier_probs = [0.68, 0.22, 0.10]

    start_ts = pd.Timestamp(START_DATE)
    end_ts = pd.Timestamp("2025-10-15")
    span_days = (end_ts - start_ts).days

    # Slightly higher signup rate over time (business growth)
    u = rng.beta(1.25, 1.0, size=N_CUSTOMERS)
    signup_offsets = (u * span_days).astype(int)
    signup_dates = start_ts + pd.to_timedelta(signup_offsets, unit="D")

    chosen_regions = rng.choice(regions, size=N_CUSTOMERS, p=region_probs)
    cities = [str(rng.choice(region_cities[r])) for r in chosen_regions]

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, N_CUSTOMERS + 1)],
            "signup_date": signup_dates.strftime("%Y-%m-%d"),
            "city": cities,
            "region": chosen_regions,
            "acquisition_ch": rng.choice(channels, size=N_CUSTOMERS, p=channel_probs),
            "customer_tier": rng.choice(tiers, size=N_CUSTOMERS, p=tier_probs),
        }
    )


def _generate_orders_and_related(
    rng: np.random.Generator,
    customers: pd.DataFrame,
    products: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    end_ts = pd.Timestamp(END_DATE)

    # Channel & tier driven churn propensity + repeat engagement
    ch_repeat_mult = {
        "Referral": 1.38,
        "Email": 1.28,
        "Organic Search": 1.05,
        "Paid Social": 0.72,
        "Marketplace Ads": 0.80,
    }
    tier_repeat_mult = {"VIP": 1.55, "Plus": 1.20, "Standard": 0.88}
    region_delay_mean = {"West": 0.0, "South": 0.15, "North": 0.65, "East": 1.55}
    cat_return_prob = {
        "Fashion": 0.15,
        "Footwear": 0.13,
        "Electronics": 0.05,
        "Beauty & Care": 0.04,
        "Home & Kitchen": 0.06,
        "Sports & Fitness": 0.07,
    }

    prod_ids = products["product_id"].to_numpy()
    prod_prices = products["list_price"].to_numpy()
    prod_costs = products["unit_cost"].to_numpy()
    prod_cats = products["category"].to_numpy()
    n_prod = len(products)

    orders_rows = []
    items_rows = []
    pay_rows = []
    rev_rows = []

    order_counter = 1
    review_counter = 1

    # Probability of customer "churning" silently after any purchase
    for row in customers.itertuples(index=False):
        signup_dt = pd.Timestamp(row.signup_date)
        max_days = (end_ts - signup_dt).days
        if max_days < 3:
            continue

        base_lambda = 2.6 * ch_repeat_mult[row.acquisition_ch] * tier_repeat_mult[row.customer_tier]
        # Some customers never convert? Keep ~92% active buyers for rich analytics
        if rng.random() < 0.07:
            continue

        # Generate sequential inter-order gaps until end_ts or silent churn
        current_dt = signup_dt + pd.Timedelta(days=int(rng.integers(0, min(14, max_days))))
        # Latent churn sensitivity: paid social + standard + east region higher churn
        churn_prob_per_order = (
            0.12
            + (0.10 if row.acquisition_ch in ("Paid Social", "Marketplace Ads") else -0.03)
            + (0.07 if row.region == "East" else 0.0)
            + (-0.06 if row.customer_tier == "VIP" else (-0.02 if row.customer_tier == "Plus" else 0.03))
        )
        churn_prob_per_order = float(np.clip(churn_prob_per_order, 0.04, 0.42))

        max_orders = max(1, int(rng.poisson(base_lambda * 1.45)) + 1)
        for idx in range(max_orders):
            if current_dt > end_ts:
                break

            # Festive Q4 boost: slight higher basket size & discount
            is_festive = current_dt.month in (10, 11)
            sales_channel = str(rng.choice(["Mobile App", "Web", "Mobile Web"], p=[0.56, 0.30, 0.14]))
            pay_method = str(rng.choice(["UPI", "Credit Card", "Debit Card", "COD", "Wallet"], p=[0.42, 0.22, 0.12, 0.17, 0.07]))

            n_items = int(rng.choice([1, 2, 3, 4], p=[0.52, 0.29, 0.13, 0.06]))
            if is_festive and rng.random() < 0.25:
                n_items = min(n_items + 1, 4)

            chosen_idx = rng.choice(n_prod, size=n_items, replace=False)
            gross_total = 0.0
            max_ret_prob = 0.0
            order_id = f"ORD-{order_counter:06d}"

            for p_idx in chosen_idx:
                qty = int(rng.choice([1, 2, 3], p=[0.78, 0.17, 0.05]))
                price_noise = float(rng.uniform(0.95, 1.03))
                unit_price = round(float(prod_prices[p_idx]) * price_noise, 2)
                unit_cost = float(prod_costs[p_idx])
                gross_total += qty * unit_price
                max_ret_prob = max(max_ret_prob, cat_return_prob[prod_cats[p_idx]])
                items_rows.append(
                    {
                        "order_id": order_id,
                        "product_id": str(prod_ids[p_idx]),
                        "quantity": qty,
                        "unit_price": unit_price,
                        "unit_cost": unit_cost,
                    }
                )

            discount_rate = float(rng.uniform(0.05, 0.18)) if is_festive else float(rng.choice([0.0, 0.05, 0.10, 0.15], p=[0.42, 0.25, 0.21, 0.12]))
            discount_amount = round(gross_total * discount_rate, 2)
            shipping_cost = round(float(rng.choice([0, 49, 79, 99], p=[0.35, 0.30, 0.22, 0.13])) + (25 if row.region == "East" else 0), 2)

            promised_days = int(rng.integers(4, 7))
            promised_dt = current_dt + pd.Timedelta(days=promised_days)

            delay = int(np.round(rng.normal(region_delay_mean[row.region], 1.4)))
            if is_festive:
                delay += int(rng.choice([0, 1, 2], p=[0.45, 0.35, 0.20]))
            actual_days = max(2, promised_days + delay)
            delivered_dt = current_dt + pd.Timedelta(days=actual_days)
            late_days = (delivered_dt - promised_dt).days

            # Status determination
            cancel_prob = 0.045 + (0.04 if pay_method == "COD" else 0.0)
            ret_prob = max_ret_prob + (0.06 if pay_method == "COD" else 0.0) + (0.05 if late_days >= 3 else 0.0)
            roll = rng.random()
            if roll < cancel_prob:
                status = "Cancelled"
                deliv_str = None
                pay_status = "Refunded" if pay_method != "COD" else "Voided"
            elif roll < cancel_prob + ret_prob:
                status = "Returned"
                deliv_str = delivered_dt.strftime("%Y-%m-%d")
                pay_status = "Refunded"
            else:
                status = "Delivered"
                deliv_str = delivered_dt.strftime("%Y-%m-%d")
                pay_status = "Completed"

            orders_rows.append(
                {
                    "order_id": order_id,
                    "customer_id": row.customer_id,
                    "order_date": current_dt.strftime("%Y-%m-%d"),
                    "status": status,
                    "promised_date": promised_dt.strftime("%Y-%m-%d"),
                    "delivered_date": deliv_str,
                    "shipping_cost": shipping_cost,
                    "discount_amount": discount_amount,
                    "sales_channel": sales_channel,
                }
            )

            pay_amount = round(max(0.0, gross_total - discount_amount + (0.0 if shipping_cost == 0 else shipping_cost * 0.4)), 2)
            pay_rows.append(
                {
                    "payment_id": f"PAY-{order_counter:06d}",
                    "order_id": order_id,
                    "payment_method": pay_method,
                    "payment_amount": pay_amount,
                    "payment_status": pay_status,
                }
            )

            # ~62% of delivered/returned orders leave a review
            if status in ("Delivered", "Returned") and rng.random() < 0.62:
                if status == "Returned":
                    probs = [0.32, 0.30, 0.22, 0.11, 0.05]
                elif late_days >= 3:
                    probs = [0.28, 0.26, 0.22, 0.16, 0.08]
                elif late_days >= 1:
                    probs = [0.08, 0.14, 0.24, 0.32, 0.22]
                else:
                    probs = [0.02, 0.04, 0.12, 0.36, 0.46]
                rating = int(rng.choice([1, 2, 3, 4, 5], p=probs))
                sentiment = "Negative" if rating <= 2 else ("Neutral" if rating == 3 else "Positive")
                rev_dt = delivered_dt + pd.Timedelta(days=int(rng.integers(1, 10)))
                rev_rows.append(
                    {
                        "review_id": f"REV-{review_counter:06d}",
                        "order_id": order_id,
                        "rating": rating,
                        "review_date": rev_dt.strftime("%Y-%m-%d"),
                        "sentiment": sentiment,
                    }
                )
                review_counter += 1

            order_counter += 1

            # Late delivery or return increases chance customer churns
            effective_churn = churn_prob_per_order + (0.14 if status == "Returned" else 0.0) + (0.12 if late_days >= 3 else 0.0)
            if rng.random() < min(effective_churn, 0.80):
                break

            gap_days = int(rng.gamma(shape=2.0, scale=20.0)) + 7
            current_dt = current_dt + pd.Timedelta(days=gap_days)

    return (
        pd.DataFrame(orders_rows),
        pd.DataFrame(items_rows),
        pd.DataFrame(pay_rows),
        pd.DataFrame(rev_rows),
    )


def _generate_ab_experiment(rng: np.random.Generator, customers: pd.DataFrame) -> pd.DataFrame:
    """Simulate a 1-click checkout A/B experiment (n=12,000 sessions)."""
    n_sessions = 12000
    variants = rng.choice(["Control", "Treatment"], size=n_sessions, p=[0.50, 0.50])
    devices = rng.choice(["Mobile", "Desktop"], size=n_sessions, p=[0.66, 0.34])
    cust_ids = rng.choice(customers["customer_id"].to_numpy(), size=n_sessions, replace=True)
    exp_dates = pd.Timestamp("2025-11-01") + pd.to_timedelta(rng.integers(0, 45, size=n_sessions), unit="D")

    # Mobile sees a meaningful lift (+2.1 pp); desktop sees modest lift (+0.7 pp)
    conv_prob = np.where(
        (variants == "Treatment") & (devices == "Mobile"),
        0.139,
        np.where(
            (variants == "Control") & (devices == "Mobile"),
            0.118,
            np.where(variants == "Treatment", 0.162, 0.155),
        ),
    )
    converted = (rng.random(n_sessions) < conv_prob).astype(int)
    aov = np.where(converted == 1, np.round(rng.lognormal(mean=7.48, sigma=0.52, size=n_sessions), 2), 0.0)

    return pd.DataFrame(
        {
            "session_id": [f"SES-{i:06d}" for i in range(1, n_sessions + 1)],
            "customer_id": cust_ids,
            "experiment_date": exp_dates.strftime("%Y-%m-%d"),
            "variant": variants,
            "device_type": devices,
            "converted": converted,
            "order_value": aov,
        }
    )


def _inject_data_quality_defects(
    rng: np.random.Generator,
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    payments: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Inject realistic raw data defects for the ETL pipeline to detect and clean."""
    c = customers.copy()
    o = orders.copy()
    p = payments.copy()

    # 1. Duplicate rows (customers & orders)
    c = pd.concat([c, c.sample(35, random_state=RANDOM_SEED)], ignore_index=True)
    o = pd.concat([o, o.sample(60, random_state=RANDOM_SEED)], ignore_index=True)

    # 2. Whitespace and inconsistent casing in city/region/channel
    dirty_idx = rng.choice(len(c), size=120, replace=False)
    c.loc[dirty_idx[:40], "city"] = "  " + c.loc[dirty_idx[:40], "city"].str.lower() + " "
    c.loc[dirty_idx[40:80], "region"] = c.loc[dirty_idx[40:80], "region"].str.upper()
    c.loc[dirty_idx[80:], "acquisition_ch"] = c.loc[dirty_idx[80:], "acquisition_ch"].str.strip().str.lower()

    # 3. Missing values in non-critical columns & negative/dirty shipping noise
    null_idx = rng.choice(len(o), size=28, replace=False)
    o.loc[null_idx[:14], "sales_channel"] = np.nan
    o.loc[null_idx[14:], "shipping_cost"] = np.nan

    # 4. Inconsistent payment method labels
    pay_dirty = rng.choice(len(p), size=90, replace=False)
    p.loc[pay_dirty[:45], "payment_method"] = p.loc[pay_dirty[:45], "payment_method"].str.lower()
    p.loc[pay_dirty[45:], "payment_method"] = " " + p.loc[pay_dirty[45:], "payment_method"] + " "

    return c, o, p


def generate_raw_datasets() -> dict[str, int]:
    """Generate all raw CSV datasets into data/raw/ and return row counts."""
    ensure_directories()
    rng = np.random.default_rng(RANDOM_SEED)

    products = _generate_products(rng)
    customers = _generate_customers(rng)
    orders, order_items, payments, reviews = _generate_orders_and_related(rng, customers, products)
    ab_exp = _generate_ab_experiment(rng, customers)

    customers_raw, orders_raw, payments_raw = _inject_data_quality_defects(rng, customers, orders, payments)

    datasets = {
        "customers": customers_raw,
        "products": products,
        "orders": orders_raw,
        "order_items": order_items,
        "payments": payments_raw,
        "reviews": reviews,
        "ab_experiments": ab_exp,
    }

    counts = {}
    for name, df in datasets.items():
        path = RAW_DIR / f"{name}.csv"
        df.to_csv(path, index=False)
        counts[name] = len(df)
    return counts


if __name__ == "__main__":
    summary = generate_raw_datasets()
    print("Generated raw datasets:", summary)
