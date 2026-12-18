"""Execute curated SQL analytics suite against SQLite warehouse."""

from __future__ import annotations

import re
import sqlite3

import pandas as pd

from src.config import ANALYTICS_SQL, DB_PATH, PROCESSED_DIR, ensure_directories


def parse_named_queries(sql_text: str) -> dict[str, str]:
    """Split analytics_queries.sql into {query_name: sql_body} using comment markers."""
    pattern = re.compile(r"--\s*\[QUERY:\s*([a-zA-Z0-9_]+)\s*\]")
    parts = pattern.split(sql_text)
    queries: dict[str, str] = {}
    for i in range(1, len(parts), 2):
        name = parts[i].strip()
        body = parts[i + 1].strip()
        if body:
            queries[name] = body
    return queries


def run_sql_analytics() -> dict[str, pd.DataFrame]:
    """Run all named SQL queries and persist results as CSVs in data/processed/."""
    ensure_directories()
    sql_text = ANALYTICS_SQL.read_text(encoding="utf-8")
    queries = parse_named_queries(sql_text)

    results: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(DB_PATH) as conn:
        for name, query in queries.items():
            df = pd.read_sql_query(query, conn)
            df.to_csv(PROCESSED_DIR / f"sql_{name}.csv", index=False)
            results[name] = df
    return results


if __name__ == "__main__":
    res = run_sql_analytics()
    for name, frame in res.items():
        print(f"\n=== {name} ({len(frame)} rows) ===")
        print(frame.head(3).to_string(index=False))
