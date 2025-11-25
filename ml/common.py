"""
Shared helpers for the Dallas roof intelligence pipeline.

Inputs:
- warranty.duckdb (or WARRANTY_DUCKDB env) for reading/writing tables.
- Dallas OpenData Building Permits Socrata datasets if a refresh is requested.

Outputs:
- Normalized permit DataFrames with consistent columns.
- Convenience helpers for writing tables/views used across ML scripts.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import duckdb
import pandas as pd

try:
    from sodapy import Socrata
except ImportError:  # pragma: no cover - optional dependency
    Socrata = None

from ml.config import DEFAULT_DB_PATH

# Dallas Building Permits datasets (fiscal year splits) from Dallas OpenData.
DALLAS_DATASET_IDS: list[str] = [
    "azf5-sdcr",  # FY 2011-2012
    "fs84-rv8z",  # FY 2013-2014
    "rzm4-tcqx",  # FY 2015-2016
    "w2uy-zn9f",  # FY 2017-2018
    "e7gq-4sah",  # Recent years
]

# Table names we will probe in DuckDB for Dallas permits.
PERMIT_TABLE_CANDIDATES: list[str] = [
    "permits_dallas_all",
    "dallas_permits",
    "permits_dallas",
    "permits",
]

# Regex patterns for roof detection used across scripts.
ROOF_TEXT_PATTERNS: list[str] = [
    r"\broof\b",
    r"re[-\s]?roof",
    r"\broofing\b",
    r"shingle",
    r"tpo",
    r"epdm",
    r"modified\s+bitumen",
    r"built[-\s]?up\s+roof",
    r"roof\s+recover",
    r"roof\s+overlay",
    r"roof\s+replacement",
    r"metal\s+roof",
]

ROOF_NEGATIVE_PATTERNS: list[str] = [
    r"roof\s+drain",
    r"roof\s+hatch",
    r"rooftop\s+unit",
    r"\brtu\b",
    r"hvac",
    r"mechanical",
    r"solar",
    r"sign",
    r"antenna",
]

# Negative control keywords for non-roof trades to build a clean 0-label set.
NON_ROOF_KEYWORDS: list[str] = [
    "plumb",
    "sewer",
    "water heater",
    "gas",
    "electric",
    "lighting",
    "panel",
    "solar",
    "sign",
    "fire alarm",
    "sprinkler",
    "mechanical",
    "hvac",
    "chiller",
    "generator",
]


def ensure_dir(path: Path | str) -> None:
    """Create a directory path if it does not exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def connect_duckdb(db_path: str = DEFAULT_DB_PATH) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection."""
    return duckdb.connect(db_path)


def table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    """Return True if a table or view exists in DuckDB."""
    names = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    return name in names


def find_first_table(con: duckdb.DuckDBPyConnection, candidates: Sequence[str]) -> Optional[str]:
    """Return the first candidate table present in DuckDB."""
    names = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    for candidate in candidates:
        if candidate in names:
            return candidate
    return None


def normalize_address(addr: str) -> str:
    """
    Uppercase and de-punctuate an address for joins/keys.

    Light normalization:
    - uppercases
    - strips punctuation
    - normalizes common street suffixes (STREET -> ST, ROAD -> RD, etc.)
    - normalizes leading/trailing directionals (NORTH -> N, etc.)
    - drops unit markers (STE, SUITE, UNIT, APT, #...) to improve parcel-level matching
    """
    if not addr:
        return ""

    cleaned = re.sub(r"[^A-Z0-9 ]+", " ", str(addr).upper())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""

    tokens = cleaned.split()

    directional_map = {
        "NORTH": "N",
        "SOUTH": "S",
        "EAST": "E",
        "WEST": "W",
        "NORTHEAST": "NE",
        "NORTHWEST": "NW",
        "SOUTHEAST": "SE",
        "SOUTHWEST": "SW",
    }
    suffix_map = {
        "STREET": "ST",
        "ST": "ST",
        "ROAD": "RD",
        "RD": "RD",
        "AVENUE": "AVE",
        "AVE": "AVE",
        "BOULEVARD": "BLVD",
        "BLVD": "BLVD",
        "DRIVE": "DR",
        "DR": "DR",
        "LANE": "LN",
        "LN": "LN",
        "COURT": "CT",
        "CT": "CT",
        "PLACE": "PL",
        "PL": "PL",
        "PARKWAY": "PKWY",
        "PKWY": "PKWY",
        "HIGHWAY": "HWY",
        "HWY": "HWY",
        "CIRCLE": "CIR",
        "CIR": "CIR",
        "TERRACE": "TER",
        "TER": "TER",
    }

    unit_markers = {"STE", "SUITE", "UNIT", "APT", "APARTMENT", "#"}
    normalized_tokens: list[str] = []
    n = len(tokens)
    skip_next = False
    for i, tok in enumerate(tokens):
        if skip_next:
            skip_next = False
            continue
        if tok in unit_markers or tok.startswith("#"):
            if i + 1 < n:
                skip_next = True
            continue
        if (i == 0 or i == n - 1) and tok in directional_map:
            tok = directional_map[tok]
        if i == n - 1 and tok in suffix_map:
            tok = suffix_map[tok]
        normalized_tokens.append(tok)

    return " ".join(normalized_tokens)


def make_property_id(address: str, zip_code: str | float | None = None) -> str:
    """
    Build a simple property key from normalized address + zip.
    The zip portion is optional; when absent we fall back to address only.
    """
    addr = normalize_address(address)
    zip_clean = ""
    if zip_code and str(zip_code) != "nan":
        zip_clean = re.sub(r"[^0-9]", "", str(zip_code))
    return f"{addr}|{zip_clean}" if zip_clean else addr


def _first_present(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    """Return the first candidate column name that exists in df.columns."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def normalize_dallas_permits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize Dallas permit fields into a modeling-friendly shape.

    Output columns (all optional if source data lacks them):
    - permit_number
    - issued_date (datetime64)
    - issue_year (int)
    - work_description
    - contractor_name
    - permit_type
    - work_class
    - valuation
    - square_feet
    - address
    - zip
    - city (always 'Dallas')
    - normalized_address
    - property_id
    """
    if df.empty:
        return df

    out = df.copy()

    if "permit_number" not in out.columns:
        alt = _first_present(out, ["permit", "permit_id", "application_number"])
        out["permit_number"] = out[alt] if alt else out.index.astype(str)

    addr_col = _first_present(out, ["street_address", "address", "full_address", "location", "address1"])
    out["address"] = out[addr_col] if addr_col else ""

    issued_col = _first_present(out, ["issued_date", "issue_date", "application_date"])
    out["issued_date"] = pd.to_datetime(out[issued_col] if issued_col else pd.NaT, errors="coerce")
    out["issue_year"] = out["issued_date"].dt.year

    desc_col = _first_present(out, ["work_description", "project_description", "description"])
    out["work_description"] = out[desc_col] if desc_col else ""

    contractor_col = _first_present(out, ["contractor_company_name", "contractor_name", "contractor", "builder_name"])
    out["contractor_name"] = out[contractor_col] if contractor_col else ""

    permit_type_col = _first_present(out, ["permit_type", "permit_kind", "permitcategory"])
    out["permit_type"] = out[permit_type_col] if permit_type_col else ""
    work_class_col = _first_present(out, ["work_class", "permit_class", "permitclassmapped", "permit_class_mapped"])
    out["work_class"] = out[work_class_col] if work_class_col else ""

    val_col = _first_present(out, ["value", "valuation", "estimated_value", "job_value"])
    out["valuation"] = pd.to_numeric(out[val_col] if val_col else pd.Series(pd.NA, index=out.index), errors="coerce")

    sf_col = _first_present(out, ["area", "square_feet", "sq_ft", "sqft", "project_area"])
    out["square_feet"] = pd.to_numeric(
        out[sf_col] if sf_col else pd.Series(pd.NA, index=out.index), errors="coerce"
    )

    zip_col = _first_present(out, ["zip", "zipcode", "zip_code", "postal_code"])
    if zip_col:
        out["zip"] = out[zip_col].astype(str).str.extract(r"([0-9]{5})")[0]
    else:
        out["zip"] = ""

    out["city"] = "Dallas"
    out["normalized_address"] = out["address"].apply(normalize_address)
    out["property_id"] = out.apply(lambda row: make_property_id(row.get("address", ""), row.get("zip", "")), axis=1)
    # If we still lack a property_id (missing address/zip), fall back to permit_number to keep rows usable downstream.
    missing_pid = (
        out["property_id"].isna()
        | (out["property_id"] == "")
        | (out["property_id"].astype(str).str.lower() == "nan")
    )
    out.loc[missing_pid, "property_id"] = out["permit_number"]

    missing_norm_addr = (
        out["normalized_address"].isna()
        | (out["normalized_address"] == "")
        | (out["normalized_address"].astype(str).str.lower() == "nan")
    )
    out.loc[missing_norm_addr, "normalized_address"] = out["address"]

    return out[
        [
            "permit_number",
            "issued_date",
            "issue_year",
            "work_description",
            "contractor_name",
            "permit_type",
            "work_class",
            "valuation",
            "square_feet",
            "address",
            "zip",
            "city",
            "normalized_address",
            "property_id",
        ]
    ]


def fetch_dallas_permits(
    min_year: int = 2011,
    max_year: Optional[int] = None,
    limit_per_dataset: Optional[int] = None,
    app_token: Optional[str] = None,
) -> pd.DataFrame:
    """
    Pull Dallas Building Permits directly from Socrata.
    Uses issued_date filters to keep results bounded by year.
    """
    if Socrata is None:
        raise ImportError("sodapy is required to fetch Dallas permits from Socrata.")

    client = Socrata("www.dallasopendata.com", app_token, timeout=60)
    frames: list[pd.DataFrame] = []
    start = f"{min_year}-01-01T00:00:00"
    end = f"{(max_year or min_year + 30)}-12-31T23:59:59"
    where = f"issued_date between '{start}' and '{end}'"

    for dataset in DALLAS_DATASET_IDS:
        offset = 0
        # Socrata default limit is 1000; use a higher page size for speed.
        page_size = 5000
        rows_seen = 0
        while True:
            batch = client.get(dataset, where=where, limit=page_size, offset=offset)
            if not batch:
                break
            frames.append(pd.DataFrame.from_records(batch))
            offset += page_size
            rows_seen += len(batch)
            if limit_per_dataset and rows_seen >= limit_per_dataset:
                break

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    return normalize_dallas_permits(combined)


def load_dallas_permits(
    db_path: str = DEFAULT_DB_PATH,
    table_name: str = "permits_dallas_all",
    min_year: Optional[int] = None,
    max_year: Optional[int] = None,
    refresh_from_socrata: bool = False,
    limit_per_dataset: Optional[int] = None,
    app_token: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Load Dallas permits from DuckDB if present; optionally refresh from Socrata.

    Returns a tuple (df, source_table_name). source_table_name is None when no data found.
    """
    con = connect_duckdb(db_path)

    table = table_name if table_exists(con, table_name) else find_first_table(con, PERMIT_TABLE_CANDIDATES)
    df: pd.DataFrame

    if table and not refresh_from_socrata:
        clauses = []
        if min_year:
            clauses.append(f"issue_year >= {int(min_year)}")
        if max_year:
            clauses.append(f"issue_year <= {int(max_year)}")
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        try:
            df = con.execute(f"SELECT * FROM {table} {where}").fetchdf()
            con.close()
            return df, table
        except Exception:
            if not refresh_from_socrata:
                con.close()
                return pd.DataFrame(), table

    if not refresh_from_socrata:
        con.close()
        return pd.DataFrame(), table

    df = fetch_dallas_permits(
        min_year=min_year or 2011,
        max_year=max_year,
        limit_per_dataset=limit_per_dataset,
        app_token=app_token,
    )
    if df.empty:
        con.close()
        return df, None

    con.register("df_tmp", df)
    try:
        con.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM df_tmp")
    finally:
        con.unregister("df_tmp")
        con.close()
    return df, table_name


def write_dataframe(
    con: duckdb.DuckDBPyConnection, df: pd.DataFrame, table: str, mode: str = "replace"
) -> None:
    """
    Persist a DataFrame into DuckDB.
    mode: 'replace' -> CREATE OR REPLACE TABLE; 'append' -> INSERT INTO.
    """
    con.register("tmp_df", df)
    try:
        if mode == "append" and table_exists(con, table):
            con.execute(f"INSERT INTO {table} SELECT * FROM tmp_df")
        else:
            con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM tmp_df")
    finally:
        con.unregister("tmp_df")
