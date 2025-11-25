"""
ml/geo_aggregates.py

Aggregate property-level roof risk to geography (ZIP) for heatmaps.

Inputs:
- DuckDB table: properties_roof_risk

Outputs:
- DuckDB table: geo_roof_summary
- CSV: data/geo_roof_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from ml.common import DEFAULT_DB_PATH, ensure_dir, write_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Geographic aggregates for Dallas roof risk.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default=Path("data") / "geo_roof_summary.csv",
        help="CSV output path.",
    )
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if "properties_roof_risk" not in tables:
        print("properties_roof_risk not found. Run ml/property_roof_risk.py first.")
        return

    props = con.execute("SELECT * FROM properties_roof_risk").fetchdf()
    if props.empty:
        print("properties_roof_risk is empty; nothing to aggregate.")
        return

    props["zip"] = props.get("zip", "").fillna("").replace("", "UNKNOWN")

    agg_map = {
        "num_properties": ("property_id", "count"),
        "avg_roof_risk_score": ("roof_risk_score", "mean"),
        "avg_roof_age": ("roof_age", "mean"),
    }
    if "expected_roof_job_value" in props.columns:
        agg_map["avg_expected_job_value"] = ("expected_roof_job_value", "mean")
    grouped = props.groupby("zip").agg(**agg_map).reset_index()

    grouped["area_rank"] = grouped["avg_roof_risk_score"].rank(ascending=False, method="dense").astype(int)
    grouped = grouped.sort_values(["area_rank", "zip"])

    write_dataframe(con, grouped, "geo_roof_summary")
    con.close()
    print(f"Wrote {len(grouped)} rows to DuckDB table geo_roof_summary.")

    output_csv = Path(args.output_csv)
    ensure_dir(output_csv.parent)
    grouped.to_csv(output_csv, index=False)
    print(f"Also wrote {output_csv}")


if __name__ == "__main__":
    main()
