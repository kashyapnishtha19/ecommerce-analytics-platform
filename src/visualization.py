"""Executive visualization suite & standalone interactive HTML dashboard."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from src.config import DASHBOARD_HTML_PATH, FIGURES_DIR, PALETTE, PROCESSED_DIR, ensure_directories

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _format_inr_short(val: float) -> str:
    if abs(val) >= 1e7:
        return f"₹{val / 1e7:.2f}Cr"
    if abs(val) >= 1e5:
        return f"₹{val / 1e5:.1f}L"
    if abs(val) >= 1e3:
        return f"₹{val / 1e3:.0f}K"
    return f"₹{val:.0f}"


def plot_monthly_revenue(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(df))
    labels = df["year_month"].tolist()

    bars = ax1.bar(x, df["net_revenue"] / 1e5, color=PALETTE["secondary"], alpha=0.88, width=0.66, label="Net Revenue (₹ Lakhs)")
    ax1.set_ylabel("Net Revenue (₹ Lakhs)", color=PALETTE["primary"], fontweight="bold")
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels(labels[::2], rotation=35, ha="right")
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)

    ax2 = ax1.twinx()
    ax2.plot(x, df["profit_margin_pct"], color=PALETTE["accent"], marker="o", markersize=4.5, linewidth=2.2, label="Contribution Margin (%)")
    ax2.set_ylabel("Contribution Margin (%)", color=PALETTE["accent"], fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylim(0, max(df["profit_margin_pct"].max() * 1.35, 35))

    # Highlight peak month with generous headroom above bar
    ax1.set_ylim(0, df["net_revenue"].max() / 1e5 * 1.22)
    peak_i = int(df["net_revenue"].idxmax())
    bars[peak_i].set_color(PALETTE["primary"])
    ax1.annotate(
        f"Peak: ₹{df.loc[peak_i, 'net_revenue']/1e5:.1f}L",
        xy=(peak_i, df.loc[peak_i, "net_revenue"] / 1e5),
        xytext=(peak_i, df.loc[peak_i, "net_revenue"] / 1e5 * 1.045),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["primary"],
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax1.set_title("Monthly Net Revenue & Contribution Margin (2024–2025)", pad=18, color=PALETTE["primary"])
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_category_profitability(df: pd.DataFrame, out_path: Path) -> None:
    df_s = df.sort_values("gross_profit", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)

    y = np.arange(len(df_s))
    ax1.barh(y - 0.18, df_s["gross_revenue"] / 1e5, height=0.35, color="#93C5FD", label="Gross Revenue")
    ax1.barh(y + 0.18, df_s["gross_profit"] / 1e5, height=0.35, color=PALETTE["primary"], label="Gross Profit")
    ax1.set_yticks(y)
    ax1.set_yticklabels(df_s["category"], fontweight="bold")
    ax1.set_xlabel("₹ Lakhs")
    ax1.set_title("Revenue vs. Gross Profit by Category")
    ax1.legend(loc="lower right", frameon=True, facecolor="white")
    ax1.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    colors = [PALETTE["danger"] if r >= 12 else PALETTE["accent"] if r >= 8 else PALETTE["success"] for r in df_s["return_rate_pct"]]
    bars = ax2.barh(y, df_s["return_rate_pct"], height=0.52, color=colors)
    ax2.set_xlabel("Return Rate (%)")
    ax2.set_title("Return Rate Leakage by Category")
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars, df_s["return_rate_pct"]):
        ax2.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9, fontweight="bold")

    fig.suptitle("Category Profitability & Return Rate Audit", fontsize=14, fontweight="bold", color=PALETTE["primary"], y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_cohort_heatmap(cohort_df: pd.DataFrame, out_path: Path) -> None:
    heat = cohort_df.drop(columns=["cohort_size"]).to_numpy(dtype=float)
    row_labels = [f"{idx} (n={int(sz)})" for idx, sz in zip(cohort_df.index, cohort_df["cohort_size"])]
    col_labels = [c for c in cohort_df.columns if c != "cohort_size"]

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#F1F5F9")
    masked = np.ma.masked_invalid(heat)

    # Cap color range at 55% after M0 so retention differences pop visually
    display = np.where(np.arange(heat.shape[1])[None, :] == 0, 55.0, np.clip(heat, 0, 55))
    display_masked = np.ma.masked_where(np.isnan(heat), display)

    im = ax.imshow(display_masked, aspect="auto", cmap=cmap, vmin=0, vmax=55)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.5)
    ax.set_xlabel("Months Since First Purchase")
    ax.set_title("Monthly Cohort Retention Matrix (% Active Buyers)", pad=14, color=PALETTE["primary"])

    for r in range(heat.shape[0]):
        for c in range(heat.shape[1]):
            val = heat[r, c]
            if not np.isnan(val):
                txt_color = "white" if (c == 0 or val >= 28) else "#1E293B"
                ax.text(c, r, f"{val:.0f}%", ha="center", va="center", fontsize=7.5, color=txt_color, fontweight="bold" if c == 0 else "normal")

    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("Retention % (visual scale capped at 55%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_rfm_segments(rfm_summary: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    segs = rfm_summary["segment"].tolist()
    x = np.arange(len(segs))
    w = 0.36

    b1 = ax.bar(x - w / 2, rfm_summary["customer_share_pct"], width=w, color=PALETTE["secondary"], label="% of Customers")
    b2 = ax.bar(x + w / 2, rfm_summary["revenue_share_pct"], width=w, color=PALETTE["primary"], label="% of Total Revenue")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(segs, fontweight="bold")
    ax.set_ylabel("Share (%)")
    ax.set_ylim(0, max(rfm_summary["revenue_share_pct"].max(), rfm_summary["customer_share_pct"].max()) * 1.24)
    ax.set_title("RFM + K-Means Segmentation: Customer Base vs. Revenue Concentration", pad=12, color=PALETTE["primary"])
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_churn_insights(coef_df: pd.DataFrame, decile_df: pd.DataFrame, metrics: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))

    top_c = coef_df.head(10).sort_values("coefficient")
    colors = [PALETTE["danger"] if v > 0 else PALETTE["success"] for v in top_c["coefficient"]]
    ax1.barh(top_c["feature"], top_c["coefficient"], color=colors, height=0.62)
    ax1.axvline(0, color="#334155", linewidth=0.9)
    ax1.set_title("Top Churn Drivers (Standardized Log-Odds)")
    ax1.set_xlabel("← Reduces Churn   |   Increases Churn →")
    ax1.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    x = decile_df["decile"].to_numpy()
    bars = ax2.bar(x, decile_df["actual_churn_rate"], color=PALETTE["primary"], alpha=0.88, width=0.68)
    bars[0].set_color(PALETTE["danger"])
    ax2.axhline(metrics["overall_churn_rate_pct"], color=PALETTE["accent"], linestyle="--", linewidth=1.8, label=f"Avg Churn ({metrics['overall_churn_rate_pct']}%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"D{i}" for i in x])
    ax2.set_ylabel("Actual 90-Day Churn Rate (%)")
    ax2.set_xlabel("Predicted Risk Decile (D1 = Highest Risk)")
    ax2.set_title(f"Decile Lift Chart (Test AUC = {metrics['test_roc_auc']:.3f}, D1 Lift = {metrics['top_decile_lift']:.2f}x)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Churn Model Performance & Revenue-at-Risk Diagnostics", fontsize=14, fontweight="bold", color=PALETTE["primary"], y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_regional_sla_and_ab(regional_df: pd.DataFrame, sla_df: pd.DataFrame, ab_results: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Left: SLA Bucket vs Rating
    order = ["On Time", "Late (1-2d)", "Late (3+d)", "Returned"]
    sla_s = sla_df.set_index("delivery_bucket").reindex([o for o in order if o in sla_df["delivery_bucket"].values]).reset_index()
    bar_colors = [PALETTE["success"], PALETTE["accent"], PALETTE["danger"], "#8B1E3F"][: len(sla_s)]
    bars = ax1.bar(sla_s["delivery_bucket"], sla_s["avg_rating"], color=bar_colors, width=0.58)
    ax1.set_ylim(0, 5.2)
    ax1.set_ylabel("Average Customer Rating (1–5)")
    ax1.set_title("Delivery SLA Impact on Customer Rating")
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for b, r in zip(bars, sla_s["avg_rating"]):
        ax1.text(b.get_x() + b.get_width() / 2, r + 0.12, f"{r:.2f}★", ha="center", fontweight="bold", fontsize=9.5)

    # Right: A/B Checkout Conversion by Device
    groups = ["Overall", "Mobile", "Desktop"]
    ctrl = [
        ab_results["overall"]["conv_control_pct"],
        ab_results["by_device"]["Mobile"]["conv_control_pct"],
        ab_results["by_device"]["Desktop"]["conv_control_pct"],
    ]
    trt = [
        ab_results["overall"]["conv_treatment_pct"],
        ab_results["by_device"]["Mobile"]["conv_treatment_pct"],
        ab_results["by_device"]["Desktop"]["conv_treatment_pct"],
    ]
    pvals = [
        ab_results["overall"]["p_value"],
        ab_results["by_device"]["Mobile"]["p_value"],
        ab_results["by_device"]["Desktop"]["p_value"],
    ]

    x = np.arange(len(groups))
    w = 0.34
    b_c = ax2.bar(x - w / 2, ctrl, width=w, color="#94A3B8", label="Control")
    b_t = ax2.bar(x + w / 2, trt, width=w, color=PALETTE["secondary"], label="Treatment (1-Click)")
    for i, (bc, bt, pv) in enumerate(zip(b_c, b_t, pvals)):
        sig = "★" if pv < 0.05 else "n.s."
        diff = trt[i] - ctrl[i]
        top_y = max(bc.get_height(), bt.get_height())
        ax2.text(x[i], top_y + 0.7, f"{diff:+.2f}pp ({sig})", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["primary"])

    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontweight="bold")
    ax2.set_ylim(0, max(trt) * 1.28)
    ax2.set_ylabel("Conversion Rate (%)")
    ax2.set_title("1-Click Checkout A/B Test (Control vs. Treatment)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Operations SLA & Checkout Experimentation Insights", fontsize=14, fontweight="bold", color=PALETTE["primary"], y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _img_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _df_to_html_table(df: pd.DataFrame, max_rows: int = 15) -> str:
    sub = df.head(max_rows)
    headers = "".join(f"<th>{html.escape(str(c).replace('_', ' ').title())}</th>" for c in sub.columns)
    rows = []
    for row in sub.itertuples(index=False):
        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in row)
        rows.append(f"<tr>{cells}</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def build_html_dashboard(
    sql_res: dict[str, pd.DataFrame],
    cust_res: dict[str, Any],
    churn_res: dict[str, Any],
    etl_report: dict[str, Any],
) -> Path:
    monthly = sql_res["monthly_revenue_trends"]
    total_rev = float(monthly["net_revenue"].sum())
    total_profit = float(monthly["contribution_profit"].sum())
    total_orders = int(monthly["orders"].sum())
    margin_pct = 100.0 * total_profit / max(total_rev, 1.0)
    cm = churn_res["metrics"]
    ab = cust_res["ab_results"]

    imgs = {
        name: _img_to_base64(FIGURES_DIR / f"{name}.png")
        for name in [
            "01_monthly_revenue_margin",
            "02_category_profitability",
            "03_cohort_retention",
            "04_rfm_segments",
            "05_churn_diagnostics",
            "06_sla_and_ab_test",
        ]
    }

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>E-Commerce Revenue, Retention & Churn Dashboard</title>
<style>
  :root {{
    --primary: #1E3A5F;
    --secondary: #2E86AB;
    --accent: #F18F01;
    --success: #2A9D8F;
    --danger: #D64550;
    --bg: #F4F6F9;
    --card: #FFFFFF;
    --text: #1E293B;
    --muted: #64748B;
    --border: #E2E8F0;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ background: linear-gradient(135deg, #1E3A5F 0%, #2E86AB 100%); color: white; padding: 28px 36px 20px; }}
  header h1 {{ margin: 0 0 6px; font-size: 24px; letter-spacing: -0.3px; }}
  header p {{ margin: 0; opacity: 0.9; font-size: 14px; }}
  .tabs {{ display: flex; gap: 8px; padding: 0 36px; background: white; border-bottom: 1px solid var(--border); flex-wrap: wrap; }}
  .tab-btn {{ background: none; border: none; padding: 14px 18px; font-size: 14px; font-weight: 600; color: var(--muted); cursor: pointer; border-bottom: 3px solid transparent; transition: 0.15s; }}
  .tab-btn:hover {{ color: var(--primary); }}
  .tab-btn.active {{ color: var(--primary); border-bottom-color: var(--accent); }}
  main {{ max-width: 1280px; margin: 24px auto; padding: 0 24px 48px; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .kpi .label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); font-weight: 600; }}
  .kpi .value {{ font-size: 24px; font-weight: 700; color: var(--primary); margin: 6px 0 4px; }}
  .kpi .sub {{ font-size: 12px; color: var(--success); font-weight: 600; }}
  .kpi .sub.warn {{ color: var(--danger); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 22px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .card h2 {{ margin: 0 0 12px; font-size: 17px; color: var(--primary); }}
  .chart-img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #F1F5F9; color: var(--primary); text-align: left; padding: 10px 12px; border-bottom: 2px solid var(--border); font-weight: 700; white-space: nowrap; }}
  td {{ padding: 9px 12px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  tr:hover td {{ background: #F8FAFC; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 99px; font-size: 12px; font-weight: 700; background: #E0F2FE; color: var(--primary); }}
  .badge.success {{ background: #DCFCE7; color: #166534; }}
  .badge.danger {{ background: #FEE2E2; color: #991B1B; }}
  footer {{ text-align: center; padding: 20px; color: var(--muted); font-size: 12px; }}
</style>
</head>
<body>
<header>
  <h1>E-Commerce Revenue, Retention &amp; Churn Analytics Platform</h1>
  <p>End-to-End SQL Warehouse &middot; RFM K-Means Segmentation &middot; Cohort Retention &middot; Churn Model &middot; Checkout A/B Experiment (2024–2025)</p>
</header>

<nav class="tabs">
  <button class="tab-btn active" onclick="showTab('overview', this)">Executive Overview</button>
  <button class="tab-btn" onclick="showTab('retention', this)">Retention &amp; RFM</button>
  <button class="tab-btn" onclick="showTab('churn', this)">Churn &amp; Revenue at Risk</button>
  <button class="tab-btn" onclick="showTab('ops', this)">Operations &amp; A/B Test</button>
  <button class="tab-btn" onclick="showTab('data', this)">SQL &amp; ETL Audit</button>
</nav>

<main>
  <!-- OVERVIEW -->
  <section id="overview" class="panel active">
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Total Net Revenue</div><div class="value">{_format_inr_short(total_rev)}</div><div class="sub">{total_orders:,} delivered orders</div></div>
      <div class="kpi"><div class="label">Contribution Profit</div><div class="value">{_format_inr_short(total_profit)}</div><div class="sub">{margin_pct:.1f}% blended margin</div></div>
      <div class="kpi"><div class="label">Churn Model ROC-AUC</div><div class="value">{cm['test_roc_auc']:.3f}</div><div class="sub">Top-decile lift: {cm['top_decile_lift']:.2f}x</div></div>
      <div class="kpi"><div class="label">Est. Campaign ROI</div><div class="value">{cm['estimated_campaign_roi_pct']:.0f}%</div><div class="sub">Target: {cm['target_segment_customers']:,} high-risk buyers</div></div>
      <div class="kpi"><div class="label">A/B Test Decision</div><div class="value" style="font-size:16px;padding-top:6px;">{html.escape(ab['recommendation'])}</div><div class="sub">Mobile lift: {ab['by_device']['Mobile']['abs_lift_pp']:+.2f} pp (p={ab['by_device']['Mobile']['p_value']})</div></div>
    </div>

    <div class="card">
      <h2>Monthly Net Revenue &amp; Contribution Margin</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['01_monthly_revenue_margin']}" alt="Monthly Revenue" />
    </div>

    <div class="card">
      <h2>Category Profitability &amp; Return Leakage</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['02_category_profitability']}" alt="Category Profitability" />
    </div>
  </section>

  <!-- RETENTION -->
  <section id="retention" class="panel">
    <div class="card">
      <h2>Monthly Cohort Retention Matrix</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['03_cohort_retention']}" alt="Cohort Retention" />
    </div>
    <div class="card">
      <h2>RFM + K-Means Customer Segmentation</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['04_rfm_segments']}" alt="RFM Segments" />
      <h2 style="margin-top:18px;">Segment Metrics Table</h2>
      {_df_to_html_table(cust_res['rfm_summary'])}
    </div>
    <div class="card">
      <h2>Acquisition Channel LTV &amp; Repeat Rate</h2>
      {_df_to_html_table(sql_res['acquisition_channel_ltv'])}
    </div>
  </section>

  <!-- CHURN -->
  <section id="churn" class="panel">
    <div class="kpi-grid">
      <div class="kpi"><div class="label">90-Day Churn Rate</div><div class="value">{cm['overall_churn_rate_pct']:.1f}%</div><div class="sub warn">{cm['n_customers_modeled']:,} modeled buyers</div></div>
      <div class="kpi"><div class="label">Test ROC-AUC</div><div class="value">{cm['test_roc_auc']:.3f}</div><div class="sub">Train AUC: {cm['train_roc_auc']:.3f}</div></div>
      <div class="kpi"><div class="label">Revenue at Risk (High-Value)</div><div class="value">{_format_inr_short(cm['target_segment_rev_at_risk'])}</div><div class="sub warn">{cm['target_segment_customers']:,} target customers</div></div>
      <div class="kpi"><div class="label">Est. Incremental Profit</div><div class="value">{_format_inr_short(cm['estimated_incremental_profit'])}</div><div class="sub">12% save rate · 35% margin</div></div>
    </div>
    <div class="card">
      <h2>Churn Feature Drivers &amp; Decile Lift</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['05_churn_diagnostics']}" alt="Churn Diagnostics" />
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Logistic Regression Coefficients</h2>
        {_df_to_html_table(churn_res['coefficients'], max_rows=15)}
      </div>
      <div class="card">
        <h2>Test Decile Lift Table</h2>
        {_df_to_html_table(churn_res['decile_lift'], max_rows=10)}
      </div>
    </div>
  </section>

  <!-- OPS & AB -->
  <section id="ops" class="panel">
    <div class="card">
      <h2>Delivery SLA Impact &amp; 1-Click Checkout A/B Experiment</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['06_sla_and_ab_test']}" alt="SLA and AB Test" />
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Regional Performance &amp; SLA</h2>
        {_df_to_html_table(sql_res['regional_performance'])}
      </div>
      <div class="card">
        <h2>Payment Method Risk Profile</h2>
        {_df_to_html_table(sql_res['payment_method_mix'])}
      </div>
    </div>
    <div class="card">
      <h2>A/B Test Statistical Summary <span class="badge {'success' if ab['srm_check']['passed'] else 'danger'}">SRM p={ab['srm_check']['p_value']} ({'PASSED' if ab['srm_check']['passed'] else 'FAILED'})</span></h2>
      <table>
        <thead><tr><th>Segment</th><th>Control Conv.</th><th>Treatment Conv.</th><th>Lift (pp)</th><th>95% CI (pp)</th><th>p-value</th><th>Rev/Session Lift</th></tr></thead>
        <tbody>
          <tr><td><strong>Overall</strong></td><td>{ab['overall']['conv_control_pct']}%</td><td>{ab['overall']['conv_treatment_pct']}%</td><td>{ab['overall']['abs_lift_pp']:+.2f}</td><td>{ab['overall']['ci_95_pp']}</td><td>{ab['overall']['p_value']}</td><td>₹{ab['overall']['rps_control']} → ₹{ab['overall']['rps_treatment']}</td></tr>
          <tr><td><strong>Mobile</strong></td><td>{ab['by_device']['Mobile']['conv_control_pct']}%</td><td>{ab['by_device']['Mobile']['conv_treatment_pct']}%</td><td>{ab['by_device']['Mobile']['abs_lift_pp']:+.2f}</td><td>{ab['by_device']['Mobile']['ci_95_pp']}</td><td>{ab['by_device']['Mobile']['p_value']}</td><td>₹{ab['by_device']['Mobile']['rps_control']} → ₹{ab['by_device']['Mobile']['rps_treatment']}</td></tr>
          <tr><td><strong>Desktop</strong></td><td>{ab['by_device']['Desktop']['conv_control_pct']}%</td><td>{ab['by_device']['Desktop']['conv_treatment_pct']}%</td><td>{ab['by_device']['Desktop']['abs_lift_pp']:+.2f}</td><td>{ab['by_device']['Desktop']['ci_95_pp']}</td><td>{ab['by_device']['Desktop']['p_value']}</td><td>₹{ab['by_device']['Desktop']['rps_control']} → ₹{ab['by_device']['Desktop']['rps_treatment']}</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- DATA & ETL -->
  <section id="data" class="panel">
    <div class="card">
      <h2>ETL Cleaning Audit &amp; Warehouse Integrity</h2>
      <div class="grid-2">
        <div>
          <h3>Data Defects Remediated</h3>
          <ul>
            {''.join(f'<li><strong>{html.escape(k.replace("_", " ").title())}:</strong> {v}</li>' for k, v in etl_report['cleaning_audit'].items())}
          </ul>
        </div>
        <div>
          <h3>SQLite Integrity Checks</h3>
          <ul>
            {''.join(f'<li><strong>{html.escape(k.replace("_", " ").title())}:</strong> {v:,}</li>' for k, v in etl_report['warehouse_integrity'].items())}
          </ul>
        </div>
      </div>
    </div>
    <div class="card">
      <h2>Top 15 Products by Gross Profit</h2>
      {_df_to_html_table(sql_res['top_products_by_profit'], max_rows=15)}
    </div>
  </section>
</main>

<footer>Generated automatically by <code>run_pipeline.py</code> &middot; E-Commerce Revenue, Retention &amp; Churn Analytics Platform</footer>

<script>
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>
"""
    DASHBOARD_HTML_PATH.write_text(html_doc, encoding="utf-8")
    return DASHBOARD_HTML_PATH


def generate_all_visuals(
    sql_res: dict[str, pd.DataFrame],
    cust_res: dict[str, Any],
    churn_res: dict[str, Any],
    etl_report: dict[str, Any],
) -> list[Path]:
    ensure_directories()
    paths = [
        FIGURES_DIR / "01_monthly_revenue_margin.png",
        FIGURES_DIR / "02_category_profitability.png",
        FIGURES_DIR / "03_cohort_retention.png",
        FIGURES_DIR / "04_rfm_segments.png",
        FIGURES_DIR / "05_churn_diagnostics.png",
        FIGURES_DIR / "06_sla_and_ab_test.png",
    ]
    plot_monthly_revenue(sql_res["monthly_revenue_trends"], paths[0])
    plot_category_profitability(sql_res["category_profitability"], paths[1])
    plot_cohort_heatmap(cust_res["cohort_matrix"], paths[2])
    plot_rfm_segments(cust_res["rfm_summary"], paths[3])
    plot_churn_insights(churn_res["coefficients"], churn_res["decile_lift"], churn_res["metrics"], paths[4])
    plot_regional_sla_and_ab(sql_res["regional_performance"], sql_res["delivery_sla_vs_rating"], cust_res["ab_results"], paths[5])
    dash_path = build_html_dashboard(sql_res, cust_res, churn_res, etl_report)
    paths.append(dash_path)
    return paths
