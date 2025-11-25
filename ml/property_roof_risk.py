"""
ml/property_roof_risk.py

Aggregate Dallas permits to the property level and compute roof age/risk.

Inputs:
- DuckDB tables (optional, best effort):
  - permits_dallas_scored (from ml/score_roofs_2011_2013.py)
  - permits_dallas_labeled (recent labeled permits)
  - permits_dallas_all (fallback for address metadata)

Outputs:
- DuckDB table: properties_roof_risk
- CSV: data/properties_roof_risk.csv
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import pandas as pd

from ml.common import DEFAULT_DB_PATH, make_property_id, normalize_address, write_dataframe


def load_source_table(con: duckdb.DuckDBPyConnection, name: str) -> pd.DataFrame:
    """Read a table if present; otherwise return an empty DataFrame."""
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if name not in tables:
        return pd.DataFrame()
    return con.execute(f"SELECT * FROM {name}").fetchdf()


def combine_permits(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Merge scored + labeled permits for richer coverage."""
    scored = load_source_table(con, "permits_dallas_scored")
    labeled = load_source_table(con, "permits_dallas_labeled")
    base = load_source_table(con, "permits_dallas_all")

    frames = []
    if not scored.empty:
        frames.append(scored)
    if not labeled.empty:
        frames.append(labeled)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["permit_number"])

    if not base.empty and "permit_number" in combined.columns:
        addr_col = next((c for c in ("address", "permit_address") if c in base.columns), None)
        zip_col = next((c for c in ("zip", "zipcode", "property_zipcode", "property_zip") if c in base.columns), None)
        city_col = next((c for c in ("city", "property_city") if c in base.columns), None)

        subset_cols = ["permit_number"]
        for c in (addr_col, zip_col, city_col, "normalized_address"):
            if c and c in base.columns and c not in subset_cols:
                subset_cols.append(c)
        base_simple = base[subset_cols].copy()
        combined = combined.merge(base_simple, on="permit_number", how="left", suffixes=("", "_base"))

        if addr_col:
            combined["address"] = combined.get("address", pd.NA)
            combined["address"] = combined["address"].fillna(combined.get(addr_col)).fillna(combined.get("address_base"))
        if zip_col:
            combined["zip"] = combined.get("zip", pd.NA)
            combined["zip"] = combined["zip"].fillna(combined.get(zip_col)).fillna(combined.get("zip_base"))
        if city_col:
            combined["city"] = combined.get("city", pd.NA)
            combined["city"] = combined["city"].fillna(combined.get(city_col)).fillna(combined.get("city_base"))
        combined["normalized_address"] = combined.get("normalized_address", pd.NA)
        combined["normalized_address"] = combined["normalized_address"].fillna(
            combined["address"].apply(normalize_address) if "address" in combined.columns else ""
        )

    # Safety: fill essentials
    if "issue_year" not in combined.columns:
        combined["issue_year"] = pd.to_datetime(combined.get("issued_date"), errors="coerce").dt.year
    if "property_id" not in combined.columns:
        combined["property_id"] = combined.apply(
            lambda row: make_property_id(row.get("address", ""), row.get("zip", "")), axis=1
        )
        if "permit_number" in combined.columns:
            empty_pid = (
                combined["property_id"].isna()
                | (combined["property_id"] == "")
                | (combined["property_id"].astype(str).str.lower() == "nan")
            )
            combined.loc[empty_pid, "property_id"] = combined.loc[empty_pid, "permit_number"]
    else:
        missing_pid = (
            combined["property_id"].isna()
            | (combined["property_id"] == "")
            | (combined["property_id"].astype(str).str.lower() == "nan")
            | ("permit_number" in combined.columns and combined["property_id"] == combined["permit_number"])
        )
        combined.loc[missing_pid, "property_id"] = combined.apply(
            lambda row: make_property_id(row.get("address", ""), row.get("zip", "")), axis=1
        )
        if "permit_number" in combined.columns:
            empty_pid = (
                combined["property_id"].isna()
                | (combined["property_id"] == "")
                | (combined["property_id"].astype(str).str.lower() == "nan")
            )
            combined.loc[empty_pid, "property_id"] = combined.loc[empty_pid, "permit_number"]
    if "normalized_address" not in combined.columns:
        addr_series = combined["address"] if "address" in combined.columns else pd.Series("", index=combined.index)
        combined["normalized_address"] = addr_series.apply(normalize_address)
    return combined


def compute_risk_components(age: Optional[float], roof_prob_max: Optional[float], num_roof: int) -> tuple[float, float, float, float]:
    """
    Decompose roof risk into components and overall score.

    Returns (age_component, confidence_component, volume_component, total_score),
    each in roughly 0-1 range.
    """
    if age is None or pd.isna(age):
        age_component = 0.35
    else:
        # Start increasing meaningfully after ~10 years, cap by ~30.
        age_component = float(min(1.0, max(0.0, (age - 10) / 20)))

    p = float(roof_prob_max or 0.0)
    confidence_component = float(0.1 + 0.6 * p)

    volume_component = 0.05 if num_roof <= 1 else 0.15

    total = float(min(1.0, age_component + confidence_component + volume_component))
    return age_component, confidence_component, volume_component, total


def build_property_aggregates(permits: pd.DataFrame) -> pd.DataFrame:
    """Aggregate permit-level data to property-level roof risk metrics."""
    if permits.empty:
        return permits

    # Require a usable property_id
    permits = permits[
        permits["property_id"].notna()
        & (permits["property_id"].astype(str) != "")
        & (permits["property_id"].astype(str).str.lower() != "nan")
    ].copy()
    if permits.empty:
        return permits

    roof_like = permits[
        (
            permits.get("is_roof_model", 0).fillna(0).astype(int) == 1
        )
        | (permits.get("is_roof", 0).fillna(0).astype(int) == 1)
        | (permits.get("roof_probability", 0).fillna(0) >= 0.5)
    ]
    non_roof = permits.drop(roof_like.index)

    current_year = datetime.now().year

    roof_agg: dict = {
        "last_roof_year": ("issue_year", "max"),
        "num_roof_permits": ("permit_number", "count"),
    }
    if "valuation" in roof_like.columns:
        roof_agg["avg_valuation_roof"] = ("valuation", "mean")
    if "square_feet" in roof_like.columns:
        roof_agg["avg_sqft_roof"] = ("square_feet", "mean")
    if "roof_probability" in roof_like.columns:
        roof_agg["roof_probability_max"] = ("roof_probability", "max")
    if "permit_type" in roof_like.columns:
        roof_agg["last_permit_type"] = ("permit_type", "last")
    if "work_class" in roof_like.columns:
        roof_agg["last_work_class"] = ("work_class", "last")
    if "topic_id" in roof_like.columns:
        roof_agg["topic_id_last"] = ("topic_id", "last")

    roof_grouped = roof_like.groupby("property_id").agg(**roof_agg).reset_index()

    non_roof_grouped = (
        non_roof.groupby("property_id")
        .agg(num_non_roof_permits=("permit_number", "count"))
        .reset_index()
    )

    base_cols = ["address", "normalized_address", "zip", "city"]
    base = (
        permits.sort_values(["property_id", "issue_year"])
        .groupby("property_id")
        .agg({col: "last" for col in base_cols if col in permits.columns})
        .reset_index()
    )

    merged = base.merge(roof_grouped, on="property_id", how="left").merge(
        non_roof_grouped, on="property_id", how="left"
    )

    merged["num_roof_permits"] = merged["num_roof_permits"].fillna(0).astype(int)
    merged["num_non_roof_permits"] = merged["num_non_roof_permits"].fillna(0).astype(int)

    merged["roof_age"] = current_year - merged["last_roof_year"]
    merged.loc[merged["last_roof_year"].isna(), "roof_age"] = pd.NA

    comps = merged.apply(
        lambda row: compute_risk_components(
            row.get("roof_age"),
            row.get("roof_probability_max"),
            int(row.get("num_roof_permits", 0) or 0),
        ),
        axis=1,
        result_type="expand",
    )
    merged[["roof_risk_age_component", "roof_risk_conf_component", "roof_risk_volume_component", "roof_risk_score"]] = comps

    # Approximate probability of another roof event in next 3 years via a
    # smoothed logistic function of age, adjusted by model confidence.
    def next_three_years_prob(row: pd.Series) -> float:
        age = row.get("roof_age")
        p = row.get("roof_probability_max") or 0.0
        if age is None or pd.isna(age):
            base = 0.3
        else:
            # ~0.5 at 12 years, ~0.7+ by 15-16 years.
            base = 1.0 / (1.0 + float(np.exp(-0.25 * (float(age) - 12.0))))
        adj = min(1.0, max(0.0, base * (0.5 + 0.5 * float(p))))
        return float(adj)

    merged["roof_risk_next3yr"] = merged.apply(next_three_years_prob, axis=1)

    # Carry building_sqft/year_built placeholders from roof permit squares if available
    merged["building_sqft"] = merged["avg_sqft_roof"]
    merged["year_built"] = merged["last_roof_year"]

    desired_cols = [
        "property_id",
        "address",
        "normalized_address",
        "zip",
        "city",
        "last_roof_year",
        "roof_age",
            "roof_risk_score",
            "roof_risk_age_component",
            "roof_risk_conf_component",
            "roof_risk_volume_component",
            "roof_risk_next3yr",
        "num_roof_permits",
        "num_non_roof_permits",
        "avg_valuation_roof",
        "avg_sqft_roof",
        "roof_probability_max",
        "building_sqft",
        "year_built",
        "last_permit_type",
        "last_work_class",
        "topic_id_last",
    ]
    existing = [col for col in desired_cols if col in merged.columns]
    return merged[existing]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute property-level roof age and risk for Dallas.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default=Path("data") / "properties_roof_risk.csv",
        help="CSV output path.",
    )
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    permits = combine_permits(con)
    if permits.empty:
        print("No Dallas permit data available (expected permits_dallas_scored or permits_dallas_labeled).")
        return

    properties = build_property_aggregates(permits)
    if properties.empty:
        print("No property-level records produced.")
        return

    write_dataframe(con, properties, "properties_roof_risk")
    con.close()
    print(f"Wrote {len(properties)} properties to DuckDB table properties_roof_risk.")

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    properties.to_csv(output_csv, index=False)
    print(f"Also wrote {output_csv}")


if __name__ == "__main__":
    main()
