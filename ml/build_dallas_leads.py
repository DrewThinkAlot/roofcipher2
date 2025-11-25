"""
ml/build_dallas_leads.py

Assemble Dallas ML-enriched leads by combining property risk, job value,
and geo aggregates.

Inputs (DuckDB tables):
- properties_roof_risk (from ml/property_roof_risk.py, updated by ml/job_value_model.py)
- geo_roof_summary (from ml/geo_aggregates.py) [optional]

Outputs:
- CSV: warranty_leads_dallas_ml.csv
- DuckDB table: warranty_leads_dallas_ml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ml.common import ensure_dir, write_dataframe
from ml.config import DALLAS_LEAD_DEFAULTS, DEFAULT_DB_PATH


def compute_lead_score(row: pd.Series) -> float:
    """
    Composite Dallas ML lead score in 0-100 range.

    Components:
    - roof_risk_score (0-1)
    - expected_roof_job_value (log-scaled, relative to 50k-500k+ band)
    - area_rank (better ZIPs get a small boost)
    """
    risk = float(row.get("roof_risk_score") or 0.0)
    value = float(row.get("expected_roof_job_value") or 0.0)
    area_rank = row.get("area_rank")

    # Scale value: 0 at 50k, 1 by ~500k+
    if value <= 0:
        val_scaled = 0.0
    else:
        val_scaled = np.clip((np.log10(value + 1) - np.log10(5e4)) / (np.log10(5e5) - np.log10(5e4)), 0.0, 1.0)

    # Area score: higher when area_rank is closer to 1.
    if area_rank is None or pd.isna(area_rank):
        area_score = 0.5
    else:
        rank = float(area_rank)
        area_score = np.clip(1.5 - 0.1 * (rank - 1), 0.0, 1.0)

    raw = 0.5 * risk + 0.35 * val_scaled + 0.15 * area_score
    return float(np.round(raw * 100, 1))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Build Dallas ML-driven warranty leads CSV.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument(
        "--min-roof-age",
        type=int,
        default=DALLAS_LEAD_DEFAULTS["min_roof_age"],
        help="Minimum roof age for leads.",
    )
    parser.add_argument(
        "--max-roof-age",
        type=int,
        default=DALLAS_LEAD_DEFAULTS["max_roof_age"],
        help="Maximum roof age for leads.",
    )
    parser.add_argument(
        "--min-roof-risk",
        type=float,
        default=DALLAS_LEAD_DEFAULTS["min_roof_risk"],
        help="Minimum roof_risk_score threshold.",
    )
    parser.add_argument(
        "--min-job-value",
        type=float,
        default=DALLAS_LEAD_DEFAULTS["min_job_value"],
        help="Minimum expected job value.",
    )
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default=Path("warranty_leads_dallas_ml.csv"),
        help="Where to write the Dallas ML leads CSV.",
    )
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if "properties_roof_risk" not in tables:
        logging.warning("properties_roof_risk missing; run ml/property_roof_risk.py first.")
        return

    props = con.execute("SELECT * FROM properties_roof_risk").fetchdf()
    if props.empty:
        logging.warning("properties_roof_risk is empty; nothing to build.")
        return

    if "geo_roof_summary" in tables:
        geo = con.execute("SELECT * FROM geo_roof_summary").fetchdf()
        props = props.merge(geo, on="zip", how="left", suffixes=("", "_geo"))
    else:
        props["area_rank"] = pd.NA

    # Backfill address fields from DCAD situs_* columns when present.
    if "situs_address" in props.columns:
        if "address" not in props.columns:
            props["address"] = pd.NA
        addr = props["address"]
        missing_addr = addr.isna() | (addr.astype(str).str.strip() == "") | (
            addr.astype(str).str.lower() == "nan"
        )
        props.loc[missing_addr, "address"] = props.loc[missing_addr, "situs_address"]

    if "situs_zip" in props.columns:
        if "zip" not in props.columns:
            props["zip"] = pd.NA
        zip_series = props["zip"]
        missing_zip = zip_series.isna() | (zip_series.astype(str).str.strip() == "") | (
            zip_series.astype(str).str.lower() == "nan"
        )
        props.loc[missing_zip, "zip"] = props.loc[missing_zip, "situs_zip"]

    if "situs_city" in props.columns:
        if "city" not in props.columns:
            props["city"] = pd.NA
        city_series = props["city"]
        missing_city = city_series.isna() | (city_series.astype(str).str.strip() == "") | (
            city_series.astype(str).str.lower() == "nan"
        )
        props.loc[missing_city, "city"] = props.loc[missing_city, "situs_city"]

    # Fallback: if address is still missing but normalized_address exists,
    # use normalized_address so we at least have a human-usable address
    # even when DCAD has not been ingested.
    if "address" in props.columns and "normalized_address" in props.columns:
        addr_series = props["address"]
        missing_addr = addr_series.isna() | (addr_series.astype(str).str.strip() == "") | (
            addr_series.astype(str).str.lower() == "nan"
        )
        props.loc[missing_addr, "address"] = props.loc[missing_addr, "normalized_address"]

    props["roof_age"] = pd.to_numeric(props.get("roof_age"), errors="coerce")
    props["roof_risk_score"] = pd.to_numeric(props.get("roof_risk_score"), errors="coerce")
    props["expected_roof_job_value"] = pd.to_numeric(props.get("expected_roof_job_value"), errors="coerce")

    filtered = props[
        (props["roof_age"] >= args.min_roof_age)
        & (props["roof_age"] <= args.max_roof_age)
        & (props["roof_risk_score"] >= args.min_roof_risk)
        & (props["expected_roof_job_value"] >= args.min_job_value)
    ].copy()

    filtered["status"] = "Dallas ML Lead"
    filtered["city"] = filtered.get("city", "Dallas").fillna("Dallas")
    filtered["state"] = "TX"
    filtered["lead_score_dallas_ml"] = filtered.apply(compute_lead_score, axis=1)
    filtered["lead_score"] = filtered["lead_score_dallas_ml"]

    filtered["lead_summary"] = (
        "Roof age "
        + filtered["roof_age"].round(0).astype("Int64").astype(str)
        + " yrs | risk "
        + filtered["roof_risk_score"].round(2).astype(str)
        + " | expected value $"
        + filtered["expected_roof_job_value"].fillna(0).round(0).astype(int).astype(str)
    )

    output_cols = [
        "property_id",
        "address",
        "city",
        "state",
        "zip",
        "roof_age",
        "roof_risk_score",
        "roof_probability_max",
        "expected_roof_job_value",
        "num_roof_permits",
        "num_non_roof_permits",
        "last_roof_year",
        "area_rank",
        "lead_score_dallas_ml",
        "lead_score",
        "lead_summary",
        "status",
    ]
    filtered = filtered[[col for col in output_cols if col in filtered.columns]]

    output_csv = Path(args.output_csv)
    ensure_dir(output_csv.parent)
    filtered.to_csv(output_csv, index=False)
    logging.info("Wrote %s Dallas ML leads to %s", len(filtered), output_csv)

    write_dataframe(con, filtered, "warranty_leads_dallas_ml")
    con.close()
    logging.info("Saved leads to DuckDB table warranty_leads_dallas_ml.")


if __name__ == "__main__":
    main()
