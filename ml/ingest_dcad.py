"""
ml/ingest_dcad.py

Ingest Dallas Central Appraisal District (DCAD) appraisal rolls to
enrich properties with parcel valuations.

Inputs:
- One or more DCAD zip files (e.g., DCAD2025_CURRENT.ZIP) that contain
  ACCOUNT_INFO.CSV and ACCOUNT_APPRL_YEAR.CSV.
- DuckDB database with properties_roof_risk (optional but recommended).

Outputs:
- DuckDB table: dcad_properties (one row per account/year)
- properties_roof_risk updated with dcad_x columns and refreshed
  expected_roof_job_value estimates (appraisal-derived).
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Iterable, List
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml.common import (
    connect_duckdb,
    make_property_id,
    normalize_address,
    write_dataframe,
)
from ml.config import DEFAULT_DB_PATH


INFO_COLS: list[str] = [
    "ACCOUNT_NUM",
    "APPRAISAL_YR",
    "OWNER_NAME1",
    "OWNER_NAME2",
    "STREET_NUM",
    "STREET_HALF_NUM",
    "FULL_STREET_NAME",
    "BLDG_ID",
    "UNIT_ID",
    "PROPERTY_CITY",
    "PROPERTY_ZIPCODE",
    "GIS_PARCEL_ID",
]

VALUE_COLS: list[str] = [
    "ACCOUNT_NUM",
    "APPRAISAL_YR",
    "IMPR_VAL",
    "LAND_VAL",
    "TOT_VAL",
]

DCAD_ENRICH_COLS: list[str] = [
    "dcad_account_num",
    "dcad_appraisal_year",
    "dcad_total_value",
    "dcad_land_value",
    "dcad_improvement_value",
    "dcad_owner_name",
    "situs_address",
    "situs_city",
    "situs_zip",
    "bldg_id",
    "unit_id",
]


def build_situs_address(row: pd.Series) -> str:
    """Combine street number/name into a single situs address."""
    def clean_token(value: str | float | int | None) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return ""
        if text.endswith(".0"):
            text = text[:-2]
        return text

    number = clean_token(row.get("street_num"))
    half = clean_token(row.get("street_half_num"))
    street = clean_token(row.get("full_street_name"))
    parts = [number]
    if half:
        parts.append(half)
    parts.append(street)
    joined = " ".join(part for part in parts if part).upper()
    return joined


def load_csv_from_zip(zip_path: Path, filename: str, usecols: Iterable[str]) -> pd.DataFrame:
    """Read a CSV inside a DCAD zip without extracting to disk."""
    with ZipFile(zip_path) as zf:
        if filename not in zf.namelist():
            raise FileNotFoundError(f"{filename} not found inside {zip_path}")
        with zf.open(filename) as handle:
            return pd.read_csv(handle, usecols=list(usecols), dtype=str, low_memory=False)


def process_zip(zip_path: Path) -> pd.DataFrame:
    """Return a tidy appraisal DataFrame from a single DCAD zip file."""
    info = load_csv_from_zip(zip_path, "ACCOUNT_INFO.CSV", INFO_COLS)
    values = load_csv_from_zip(zip_path, "ACCOUNT_APPRL_YEAR.CSV", VALUE_COLS)

    info.columns = [c.lower() for c in info.columns]
    values.columns = [c.lower() for c in values.columns]

    merged = info.merge(values, on=["account_num", "appraisal_yr"], how="inner")
    if merged.empty:
        logging.warning("Zip %s produced no joined records.", zip_path)
        return pd.DataFrame()

    merged["situs_address"] = merged.apply(build_situs_address, axis=1)
    merged["situs_city"] = merged.get("property_city", "").fillna("").str.title()
    merged["situs_zip"] = merged.get("property_zipcode", "").fillna("").astype(str).str[:5]

    merged["normalized_address"] = merged["situs_address"].apply(normalize_address)
    merged["property_id"] = merged.apply(
        lambda row: make_property_id(row.get("normalized_address", ""), row.get("situs_zip", "")),
        axis=1,
    )

    for col in ("impr_val", "land_val", "tot_val"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    merged["owner_name"] = merged["owner_name1"].fillna("").where(merged["owner_name1"].notna(), "")
    merged.loc[merged["owner_name"] == "", "owner_name"] = merged.get("owner_name2", "").fillna("")

    keep_cols = [
        "property_id",
        "account_num",
        "appraisal_yr",
        "situs_address",
        "situs_city",
        "situs_zip",
        "owner_name",
        "gis_parcel_id",
        "land_val",
        "impr_val",
        "tot_val",
        "bldg_id",
        "unit_id",
    ]
    tidy = merged[keep_cols].copy()
    tidy = tidy[tidy["property_id"].notna() & (tidy["property_id"] != "")]
    tidy["dcad_source_zip"] = zip_path.name
    return tidy


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Ingest DCAD appraisal data into DuckDB.")
    parser.add_argument(
        "--db",
        dest="db_path",
        default=DEFAULT_DB_PATH,
        help="DuckDB path (default: warranty.duckdb).",
    )
    parser.add_argument(
        "--zip",
        dest="zip_paths",
        action="append",
        required=True,
        help="Path to a DCAD zip file (repeat for multiple years).",
    )
    parser.add_argument(
        "--value-ratio",
        type=float,
        default=0.08,
        help="Fraction of total appraisal value to use as roof job estimate (default: 8%%).",
    )
    parser.add_argument(
        "--min-job-value",
        type=float,
        default=50000.0,
        help="Minimum expected roof job value when deriving from appraisal data.",
    )
    parser.add_argument(
        "--max-job-value",
        type=float,
        default=2000000.0,
        help="Maximum expected roof job value when deriving from appraisal data.",
    )
    args = parser.parse_args()

    frames: List[pd.DataFrame] = []
    for path_str in args.zip_paths:
        path = Path(os.path.expanduser(path_str)).resolve()
        if not path.exists():
            logging.warning("Zip path %s does not exist; skipping.", path)
            continue
        logging.info("Processing %s", path)
        frame = process_zip(path)
        if not frame.empty:
            frames.append(frame)

    if not frames:
        logging.error("No appraisal data loaded; aborting.")
        return

    combined = pd.concat(frames, ignore_index=True)
    logging.info("Loaded %s appraisal rows from %s files.", len(combined), len(frames))

    con = connect_duckdb(args.db_path)
    write_dataframe(con, combined, "dcad_properties")
    logging.info("Wrote dcad_properties table.")

    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if "properties_roof_risk" not in tables:
        logging.info("properties_roof_risk missing; skipping enrichment join.")
        con.close()
        return

    props = con.execute("SELECT * FROM properties_roof_risk").fetchdf()
    latest = (
        combined.sort_values(["property_id", "appraisal_yr"])
        .drop_duplicates("property_id", keep="last")
        .rename(
            columns={
                "account_num": "dcad_account_num",
                "appraisal_yr": "dcad_appraisal_year",
                "tot_val": "dcad_total_value",
                "land_val": "dcad_land_value",
                "impr_val": "dcad_improvement_value",
                "owner_name": "dcad_owner_name",
            }
        )
    )
    enrich_cols = [
        "property_id",
        "dcad_account_num",
        "dcad_appraisal_year",
        "dcad_total_value",
        "dcad_land_value",
        "dcad_improvement_value",
        "dcad_owner_name",
        "situs_address",
        "situs_city",
        "situs_zip",
    ]
    latest = latest[enrich_cols]
    for col in DCAD_ENRICH_COLS:
        if col in props.columns:
            props = props.drop(columns=[col])
    merged = props.merge(latest, on="property_id", how="left")

    def derive_job_value(row: pd.Series) -> float | None:
        total = row.get("dcad_total_value")
        if pd.isna(total):
            return None
        estimate = float(total) * args.value_ratio
        return float(np.clip(estimate, args.min_job_value, args.max_job_value))

    dcad_job_values = merged.apply(derive_job_value, axis=1)
    merged["expected_roof_job_value"] = dcad_job_values.where(
        dcad_job_values.notna(), merged.get("expected_roof_job_value")
    )
    merged["expected_roof_job_value"] = merged["expected_roof_job_value"].astype(float, errors="ignore")

    write_dataframe(con, merged, "properties_roof_risk")
    con.close()
    logging.info("Updated properties_roof_risk with DCAD valuations.")


if __name__ == "__main__":
    main()
