"""Centralized configuration for the E-Commerce Analytics Platform."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = PROCESSED_DIR / "ecommerce_warehouse.db"

SQL_DIR = BASE_DIR / "sql"
SCHEMA_SQL = SQL_DIR / "schema.sql"
ANALYTICS_SQL = SQL_DIR / "analytics_queries.sql"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EXEC_SUMMARY_PATH = REPORTS_DIR / "executive_summary.md"
DASHBOARD_HTML_PATH = REPORTS_DIR / "dashboard.html"

# Reproducibility & simulation scale
RANDOM_SEED = 42
N_CUSTOMERS = 3500
N_PRODUCTS = 180
START_DATE = "2024-01-01"
END_DATE = "2025-12-31"
ANALYSIS_CUTOFF = "2026-01-01"  # Reference "today" for recency & churn
CHURN_HORIZON_DAYS = 90         # Inactive >= 90 days treated as churned

# Brand palette (executive clean light theme)
PALETTE = {
    "primary": "#1E3A5F",
    "secondary": "#2E86AB",
    "accent": "#F18F01",
    "success": "#2A9D8F",
    "danger": "#D64550",
    "muted": "#6C757D",
    "bg": "#F8F9FB",
    "grid": "#E2E8F0",
}


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
