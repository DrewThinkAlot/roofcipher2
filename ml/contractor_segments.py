"""
ml/contractor_segments.py

Aggregate Dallas permits by contractor and assign simple segments.

Inputs:
- DuckDB tables: permits_dallas_scored (preferred) and/or permits_dallas_labeled.

Outputs:
- DuckDB table: contractors_enriched
- CSV: data/contractors_enriched.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from ml.common import DEFAULT_DB_PATH, write_dataframe


def load_permits(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load scored or labeled permits."""
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if "permits_dallas_scored" in tables:
        return con.execute("SELECT * FROM permits_dallas_scored").fetchdf()
    if "permits_dallas_labeled" in tables:
        return con.execute("SELECT * FROM permits_dallas_labeled").fetchdf()
    return pd.DataFrame()


def segment_row(total: int, roof_pct: float) -> str:
    """Rule-based contractor segment."""
    if total >= 20 and roof_pct >= 0.7:
        return "high-volume commercial roof specialist"
    if roof_pct >= 0.4:
        return "general GC w/ some roofs"
    if total <= 5 and roof_pct >= 0.2:
        return "low-volume roofers"
    if roof_pct >= 0.1:
        return "general GC"
    return "low-volume roofers"


def main() -> None:
    parser = argparse.ArgumentParser(description="Contractor analytics for Dallas permits.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default=Path("data") / "contractors_enriched.csv",
        help="CSV output path.",
    )
    parser.add_argument("--roof-threshold", type=float, default=0.7, help="Roof probability threshold.")
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    permits = load_permits(con)
    if permits.empty:
        print("No permit data found (expected permits_dallas_scored or permits_dallas_labeled).")
        return

    permits["contractor_name"] = permits.get("contractor_name", "").fillna("").replace("", "UNKNOWN")
    roof_model = permits["is_roof_model"] if "is_roof_model" in permits.columns else pd.Series(0, index=permits.index)
    roof_heur = permits["is_roof"] if "is_roof" in permits.columns else pd.Series(0, index=permits.index)
    roof_prob = permits["roof_probability"] if "roof_probability" in permits.columns else pd.Series(
        0.0, index=permits.index
    )

    permits["is_roof_flag"] = (
        (roof_model.fillna(0).astype(int) == 1)
        | (roof_heur.fillna(0).astype(int) == 1)
        | (roof_prob.fillna(0) >= args.roof_threshold)
    )

    permits["is_commercial_proxy"] = (
        permits.get("square_feet", 0).fillna(0) >= 4000
    ) | permits.get("permit_type", "").astype(str).str.contains("COMM", case=False, na=False)

    grouped = (
        permits.groupby("contractor_name")
        .agg(
            num_permits_total=("permit_number", "count"),
            num_roof_permits=("is_roof_flag", "sum"),
            avg_valuation_roof=("valuation", "mean"),
            avg_sqft_roof=("square_feet", "mean"),
            roof_probability_median=("roof_probability", "median"),
            roof_probability_max=("roof_probability", "max"),
            zip_coverage=("zip", pd.Series.nunique),
            pct_commercial=("is_commercial_proxy", "mean"),
        )
        .reset_index()
    )

    grouped["pct_roof"] = grouped["num_roof_permits"] / grouped["num_permits_total"].clip(lower=1)
    grouped["segment"] = grouped.apply(
        lambda row: segment_row(int(row["num_permits_total"]), float(row["pct_roof"])), axis=1
    )

    write_dataframe(con, grouped, "contractors_enriched")
    print(f"Wrote {len(grouped)} contractors to DuckDB table contractors_enriched.")

    # Additional contractor x geography/topic intelligence: where each
    # contractor does roof work and which project type dominates.
    geo_topics = (
        permits.groupby(["contractor_name", "zip"])
        .agg(
            num_permits=("permit_number", "count"),
            num_roof_permits=("is_roof_flag", "sum"),
            dominant_topic=("topic_id", lambda s: s.value_counts().idxmax() if s.notna().any() else -1),
            mean_roof_probability=("roof_probability", "mean"),
        )
        .reset_index()
    )
    write_dataframe(con, geo_topics, "contractors_geo_topics")
    con.close()
    print(f"Wrote {len(geo_topics)} contractor x ZIP rows to DuckDB table contractors_geo_topics.")

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(output_csv, index=False)
    print(f"Also wrote {output_csv}")


if __name__ == "__main__":
    main()
