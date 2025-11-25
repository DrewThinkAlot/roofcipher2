"""
ml/inspect_schema.py

Quick inspection utility for warranty.duckdb so we use the right column names.

What it does:
- Lists tables/views in warranty.duckdb.
- Prints schemas (DESCRIBE) for each table we find.
- Attempts to locate Dallas permits (permits_dallas_all or similar) and
  prints a small sample of recent Dallas rows.

Inputs:
- DuckDB database (default: warranty.duckdb or WARRANTY_DUCKDB env).
- Optional refresh from Socrata if Dallas permits are missing.

Outputs:
- Console printouts only (no tables written).
"""

from __future__ import annotations

import argparse
from typing import Iterable

import duckdb

from ml.common import DEFAULT_DB_PATH, connect_duckdb, load_dallas_permits


def describe_table(con: duckdb.DuckDBPyConnection, table: str) -> list[tuple]:
    """Return a DESCRIBE result for a DuckDB table."""
    try:
        return con.execute(f"DESCRIBE {table}").fetchall()
    except Exception:
        return []


def print_schema(con: duckdb.DuckDBPyConnection, tables: Iterable[str]) -> None:
    """Print schemas for a list of tables."""
    for tbl in tables:
        print(f"\n=== {tbl} ===")
        desc = describe_table(con, tbl)
        if not desc:
            print("  (no schema available)")
            continue
        for name, dtype, _, _, _, _ in desc:
            print(f"  {name:<30} {dtype}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect warranty.duckdb tables and Dallas permit samples.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument(
        "--refresh-dallas",
        action="store_true",
        help="Fetch Dallas permits from Socrata when no permit table is present.",
    )
    parser.add_argument(
        "--sample-start-year",
        type=int,
        default=2018,
        help="Lower bound for Dallas sample rows (default: 2018).",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=5,
        help="Number of Dallas sample rows to print (default: 5).",
    )
    args = parser.parse_args()

    con = connect_duckdb(args.db_path)
    tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    print("Tables in DuckDB:", tables or "(none)")
    print_schema(con, tables)

    print("\n--- Dallas permit sample ---")
    permits_df, source = load_dallas_permits(
        db_path=args.db_path,
        min_year=args.sample_start_year,
        refresh_from_socrata=args.refresh_dallas,
    )
    if permits_df.empty:
        if source:
            print(f"No Dallas permits found in table {source!r} for the selected window.")
        else:
            print("No Dallas permit table detected. Use --refresh-dallas to fetch from Socrata.")
        return

    print(f"Found {len(permits_df)} Dallas permit rows (source table: {source}).")
    print(permits_df.head(args.sample_limit))


if __name__ == "__main__":
    main()

