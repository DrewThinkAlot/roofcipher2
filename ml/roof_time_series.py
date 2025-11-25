"""
ml/roof_time_series.py

Time-series summaries of Dallas roof-like permits.

Inputs:
- DuckDB table: permits_dallas_scored (preferred) or permits_dallas_labeled.

Outputs:
- DuckDB table: time_series_roof_activity
- CSV: data/time_series_roof_activity.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from ml.common import DEFAULT_DB_PATH, ensure_dir, write_dataframe


def load_permits(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if "permits_dallas_scored" in tables:
        return con.execute("SELECT * FROM permits_dallas_scored").fetchdf()
    if "permits_dallas_labeled" in tables:
        return con.execute("SELECT * FROM permits_dallas_labeled").fetchdf()
    return pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="Time-series roof permit aggregates for Dallas.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument("--roof-threshold", type=float, default=0.7, help="Roof probability threshold.")
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default=Path("data") / "time_series_roof_activity.csv",
        help="CSV output path.",
    )
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    permits = load_permits(con)
    if permits.empty:
        print("No permit data found.")
        return

    if "issued_date" in permits.columns:
        permits["issued_date"] = pd.to_datetime(permits["issued_date"], errors="coerce")
    permits["issue_year"] = permits["issue_year"] if "issue_year" in permits.columns else permits["issued_date"].dt.year
    permits["issue_month"] = permits["issued_date"].dt.month if "issued_date" in permits.columns else pd.NA

    roof_model = permits["is_roof_model"] if "is_roof_model" in permits.columns else pd.Series(0, index=permits.index)
    roof_heur = permits["is_roof"] if "is_roof" in permits.columns else pd.Series(0, index=permits.index)
    roof_prob = permits["roof_probability"] if "roof_probability" in permits.columns else pd.Series(0, index=permits.index)

    roof_mask = (
        (roof_model.fillna(0).astype(int) == 1)
        | (roof_heur.fillna(0).astype(int) == 1)
        | (roof_prob.fillna(0) >= args.roof_threshold)
    )
    roof_permits = permits[roof_mask]
    if roof_permits.empty:
        print("No roof-like permits to aggregate.")
        return

    roof_permits["quarter"] = pd.PeriodIndex(
        pd.to_datetime(roof_permits.get("issued_date", pd.NaT), errors="coerce"), freq="Q"
    ).astype(str)

    yearly = (
        roof_permits.groupby("issue_year")
        .agg(num_roof_permits=("permit_number", "count"), avg_valuation=("valuation", "mean"))
        .reset_index()
    )
    quarterly = (
        roof_permits.groupby("quarter")
        .agg(num_roof_permits=("permit_number", "count"), avg_valuation=("valuation", "mean"))
        .reset_index()
    )
    yearly["granularity"] = "year"
    yearly = yearly.rename(columns={"issue_year": "period"})
    quarterly["granularity"] = "quarter"
    quarterly = quarterly.rename(columns={"quarter": "period"})

    combined = pd.concat([yearly, quarterly], ignore_index=True, sort=False)

    write_dataframe(con, combined, "time_series_roof_activity")
    con.close()
    print(f"Wrote {len(combined)} rows to DuckDB table time_series_roof_activity.")

    output_csv = Path(args.output_csv)
    ensure_dir(output_csv.parent)
    combined.to_csv(output_csv, index=False)
    print(f"Also wrote {output_csv}")


if __name__ == "__main__":
    main()
