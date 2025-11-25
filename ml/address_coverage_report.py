"""
ml/address_coverage_report.py

Quick QC report on address / normalization / valuation coverage across
Dallas-related DuckDB tables.

Outputs:
- Console summary
- CSV: data/address_coverage_report.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from ml.common import DEFAULT_DB_PATH, ensure_dir


def table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    names = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    return name in names


def coverage_for_table(con: duckdb.DuckDBPyConnection, name: str) -> pd.DataFrame:
    if not table_exists(con, name):
        return pd.DataFrame()

    df = con.execute(f"SELECT * FROM {name}").fetchdf()
    if df.empty:
        return pd.DataFrame()

    if "issue_year" in df.columns:
        df["year_bucket"] = df["issue_year"].astype("Int64")
    elif "appraisal_yr" in df.columns:
        df["year_bucket"] = df["appraisal_yr"].astype("Int64")
    else:
        df["year_bucket"] = pd.NA

    def has_nonempty(col: str) -> pd.Series:
        if col not in df.columns:
            return pd.Series(False, index=df.index)
        return df[col].notna() & (df[col].astype(str) != "") & (df[col].astype(str).str.lower() != "nan")

    metrics = df.groupby("year_bucket").agg(
        total_rows=("year_bucket", "size"),
        has_address=("year_bucket", lambda s: int(has_nonempty("address").loc[s.index].sum())),
        has_normalized_address=("year_bucket", lambda s: int(has_nonempty("normalized_address").loc[s.index].sum())),
        has_property_id=("year_bucket", lambda s: int(has_nonempty("property_id").loc[s.index].sum())),
        has_dcad_total_value=(
            "year_bucket",
            lambda s: int(has_nonempty("dcad_total_value").loc[s.index].sum()) if "dcad_total_value" in df.columns else 0,
        ),
        has_expected_job_value=(
            "year_bucket",
            lambda s: int(has_nonempty("expected_roof_job_value").loc[s.index].sum())
            if "expected_roof_job_value" in df.columns
            else 0,
        ),
    ).reset_index()
    metrics.insert(0, "table_name", name)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize address / valuation coverage across Dallas tables.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument(
        "--output",
        dest="output_csv",
        default=Path("data") / "address_coverage_report.csv",
        help="Where to write the coverage CSV.",
    )
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    tables = [
        "permits_dallas_all",
        "permits_dallas_scored",
        "permits_dallas_labeled",
        "properties_roof_risk",
        "dcad_properties",
    ]

    frames: list[pd.DataFrame] = []
    for name in tables:
        metrics = coverage_for_table(con, name)
        if not metrics.empty:
            frames.append(metrics)

    con.close()

    if not frames:
        print("No coverage metrics produced (tables missing or empty).")
        return

    report = pd.concat(frames, ignore_index=True)
    print(report)

    output_csv = Path(args.output_csv)
    ensure_dir(output_csv.parent)
    report.to_csv(output_csv, index=False)
    print(f"Wrote coverage report to {output_csv}")


if __name__ == "__main__":
    main()

