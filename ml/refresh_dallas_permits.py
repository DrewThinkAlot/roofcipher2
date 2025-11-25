"""
ml/refresh_dallas_permits.py

Convenience CLI to pull fresh Dallas permits from Socrata and rebuild
the normalized `permits_dallas_all` table in DuckDB.

This wraps `ml.common.load_dallas_permits` with refresh enabled.
"""

from __future__ import annotations

import argparse
import logging

from ml.common import DEFAULT_DB_PATH, load_dallas_permits


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Refresh Dallas permits from Socrata into DuckDB.")
    parser.add_argument(
        "--db",
        dest="db_path",
        default=DEFAULT_DB_PATH,
        help="Path to DuckDB file (default: warranty.duckdb).",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=2011,
        help="Minimum issue_year to fetch (default: 2011).",
    )
    parser.add_argument(
        "--max-year",
        type=int,
        default=None,
        help="Maximum issue_year to fetch (default: no upper bound).",
    )
    parser.add_argument(
        "--limit-per-dataset",
        type=int,
        default=None,
        help="Optional row cap per Socrata dataset (for testing).",
    )
    parser.add_argument(
        "--token",
        dest="app_token",
        default=None,
        help="Socrata app token (overrides SOCRATA_APP_TOKEN environment variable).",
    )
    parser.add_argument(
        "--table-name",
        dest="table_name",
        default="permits_dallas_all",
        help="Target DuckDB table name (default: permits_dallas_all).",
    )
    args = parser.parse_args()

    logging.info(
        "Refreshing Dallas permits into %s (years %s-%s).",
        args.table_name,
        args.min_year,
        args.max_year or "max",
    )
    df, table_name = load_dallas_permits(
        db_path=args.db_path,
        table_name=args.table_name,
        min_year=args.min_year,
        max_year=args.max_year,
        refresh_from_socrata=True,
        limit_per_dataset=args.limit_per_dataset,
        app_token=args.app_token,
    )
    logging.info("Loaded %s rows into table %s.", len(df), table_name or args.table_name)


if __name__ == "__main__":
    main()

