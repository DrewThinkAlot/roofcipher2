"""
warranty_hunter.py
Utility to surface commercial roof permits that are likely nearing the end
of their warranty window (15–20 years old) using the City of Orlando Socrata API.

Workflow:
1) Pull historical roof-related permits from 2004–2010.
2) Pull newer roof-related permits from 2011–2025.
3) Drop any historical address that already has a newer roof permit.
4) Save the remaining “expiring” addresses to warranty_leads.csv.
"""

from __future__ import annotations

import logging
import os
from dotenv import load_dotenv

load_dotenv()
import re
import argparse
from datetime import datetime
from typing import List, Optional, Sequence

import pandas as pd
from sodapy import Socrata

from ml.common import normalize_address as normalize_address_ml

try:
    import duckdb  # type: ignore[import]
except ImportError:  # pragma: no cover - optional dependency
    duckdb = None

# Socrata configuration by city.
# Dallas uses the Dallas OpenData "Building Permits" Socrata dataset (e7gq-4sah);
# the normalization layer below keeps the rest of the pipeline city-agnostic.
CITY_CONFIG = {
    "orlando": {
        "domain": "data.cityoforlando.net",
        "dataset_id": "ryhf-m453",  # Permit Applications
        "city": "Orlando",
        "state": "FL",
    },
    "dallas": {
        "domain": "www.dallasopendata.com",
        # Family of Building Permits datasets split by fiscal year.
        # e7gq-4sah is the most recent; older fiscal years are separate tables
        # with an almost identical schema.
        "dataset_id": "e7gq-4sah",  # canonical for metadata
        "dataset_ids": [
            "azf5-sdcr",  # FY 2011-2012
            "fs84-rv8z",  # FY 2013-2014
            "rzm4-tcqx",  # FY 2015-2016
            "w2uy-zn9f",  # FY 2017-2018
            "e7gq-4sah",  # Building Permits (recent years)
        ],
        "city": "Dallas",
        "state": "TX",
    },
}

DEFAULT_CITY = "orlando"

# Backwards-compatible aliases for the original Orlando-only constants.
DOMAIN = CITY_CONFIG[DEFAULT_CITY]["domain"]
DATASET_ID = CITY_CONFIG[DEFAULT_CITY]["dataset_id"]


def get_city_dataset_ids(city: str) -> List[str]:
    """
    Return the list of underlying Socrata dataset IDs for a city.

    Orlando uses a single Permit Applications dataset. Dallas uses a
    family of Building Permits datasets split by fiscal year that all
    share the same schema.
    """
    cfg = CITY_CONFIG.get(city)
    if cfg is None:
        raise ValueError(f"Unsupported city: {city}")
    if "dataset_ids" in cfg:
        return list(cfg["dataset_ids"])
    return [cfg["dataset_id"]]

# Date bounds (inclusive)
# Approximate 15–20 year “warranty window”.
OLD_START_YEAR = 2003
OLD_END_YEAR = 2012
NEW_START_YEAR = 2013
NEW_END_YEAR = 2025

# Output table name (CSV); DuckDB is optional and configured via CLI.
OUTPUT_TABLE = "warranty_leads.csv"


def normalize_address_key(raw: str) -> str:
    """
    Create a normalized address key for comparing addresses across
    permits and time windows.

    This delegates to the shared ml.common.normalize_address helper so
    that all Dallas/Orlando pipelines use the same normalization logic
    for joins and survival checks.
    """
    return normalize_address_ml(str(raw)) if raw is not None else ""


def get_client(app_token: Optional[str] = None, city: str = DEFAULT_CITY) -> Socrata:
    """
    Build a Socrata client. Provide SOCRATA_APP_TOKEN in the environment
    for higher rate limits; username/password are not required for public data.
    """
    cfg = CITY_CONFIG.get(city)
    if cfg is None:
        raise ValueError(f"Unsupported city: {city}")

    if app_token is None:
        app_token = os.getenv("SOCRATA_APP_TOKEN")
    # Use a more generous timeout to reduce read timeouts on large queries.
    return Socrata(cfg["domain"], app_token, timeout=60)


def available_fields(client: Socrata, city: str) -> set[str]:
    """
    Fetch dataset metadata to discover which columns exist.
    """
    cfg = CITY_CONFIG.get(city)
    if cfg is None:
        raise ValueError(f"Unsupported city: {city}")
    meta = client.get_metadata(cfg["dataset_id"])
    fields = {col["fieldName"] for col in meta.get("columns", []) if "fieldName" in col}
    return fields


def normalize_raw_permits(df: pd.DataFrame, city: str) -> pd.DataFrame:
    """
    Normalize city-specific permit fields into a shared internal schema.

    The returned DataFrame uses the Orlando-style column names:
    - permit_number
    - permit_address (uppercased / stripped)
    - processed_date (datetime)
    - project_name
    - worktype
    - application_type
    - estimated_cost
    - square_footage

    Additional columns (e.g., neighborhood, mainstreet_district,
    commissioner_district) are preserved if present.
    """
    if df.empty:
        return df

    df = df.copy()

    if city == "orlando":
        # Orlando dataset already uses the target column names; just ensure
        # the same cleanup that the original pipeline performed, plus an
        # address_key suitable for comparisons.
        if "processed_date" in df.columns:
            df["processed_date"] = pd.to_datetime(df["processed_date"], errors="coerce")
        if "permit_address" in df.columns:
            df["permit_address"] = df["permit_address"].astype(str).str.upper().str.strip()
            df["address_key"] = df["permit_address"].apply(normalize_address_key)
        return df

    if city == "dallas":
        # Map Dallas OpenData Building Permits into the Orlando-style schema.
        # Street Address -> permit_address
        if "street_address" in df.columns and "permit_address" not in df.columns:
            df["permit_address"] = df["street_address"]

        # Issued Date -> processed_date
        if "issued_date" in df.columns and "processed_date" not in df.columns:
            df["processed_date"] = df["issued_date"]

        # Work Description -> project_name
        if "work_description" in df.columns and "project_name" not in df.columns:
            df["project_name"] = df["work_description"]

        # Permit Type -> worktype
        if "permit_type" in df.columns and "worktype" not in df.columns:
            df["worktype"] = df["permit_type"]

        # Land Use -> application_type
        if "land_use" in df.columns and "application_type" not in df.columns:
            df["application_type"] = df["land_use"]

        # Value -> estimated_cost
        if "value" in df.columns and "estimated_cost" not in df.columns:
            df["estimated_cost"] = df["value"]

        # Area -> square_footage
        if "area" in df.columns and "square_footage" not in df.columns:
            df["square_footage"] = df["area"]

        # Standardize key fields
        if "processed_date" in df.columns:
            df["processed_date"] = pd.to_datetime(df["processed_date"], errors="coerce")
        if "permit_address" in df.columns:
            df["permit_address"] = df["permit_address"].astype(str).str.upper().str.strip()
            df["address_key"] = df["permit_address"].apply(normalize_address_key)

        return df

    # For any future cities, return a copy without modification.
    return df


def infer_use_case(application_type: str, project_name: str) -> str:
    """
    Rough guess at building / project use based on text fields.
    """
    text = f"{application_type} {project_name}".upper()

    if any(k in text for k in ("WAREHOUSE", "INDUSTRIAL", "DISTRIB")):
        return "Industrial / Warehouse"
    if any(k in text for k in ("RETAIL", "SHOP", "CENTER", "PLAZA", "MALL")):
        return "Retail / Shopping Center"
    if "OFFICE" in text:
        return "Office / Professional"
    if any(k in text for k in ("APARTMENT", "APTS", "MULTI", "CONDO")):
        return "Multifamily / Residential Income"
    if any(k in text for k in ("SCHOOL", "CHURCH", "HOSP", "MEDICAL", "CLINIC")):
        return "Institutional"
    return "General Commercial"


def categorize_owner(owner_name: str) -> str:
    """
    Heuristic classification of owner type from name.
    """
    if not owner_name:
        return "Unknown"

    text = owner_name.upper()

    if any(k in text for k in ("CITY OF", "COUNTY", "STATE OF", "SCHOOL BOARD")):
        return "Government / Public"
    if any(k in text for k in ("CHURCH", "MINISTR", "TEMPLE", "MOSQUE", "SYNAGOG", "CATHEDRAL")):
        return "Religious / Non-profit"
    if any(k in text for k in ("UNIVERSITY", "COLLEGE", "HOSPITAL", "MEDICAL CENTER")):
        return "Institutional / Campus"
    if any(k in text for k in ("REIT", "TRUST", "FUND", "ADVISORS", "CAPITAL", "ASSET MANAGEMENT")):
        return "Institutional / Fund Owner"
    if any(
        k in text
        for k in (
            " LLC",
            " L.L.C",
            " INC",
            " CORP",
            " COMPANY",
            " CO ",
            " HOLDINGS",
            " PROPERTIES",
            " REALTY",
            " INVEST",
        )
    ):
        return "Commercial Investor / LLC"
    return "Individual / Local Owner"


def normalize_owner_key(owner_name: str) -> str:
    """
    Create a normalized key for grouping properties by owner.
    Strips common entity suffixes and punctuation.
    """
    if not owner_name:
        return ""
    name = owner_name.upper()
    # Strip common endings
    suffixes = [
        " LLC",
        " L.L.C.",
        " L.L.C",
        " INC.",
        " INC",
        " CORPORATION",
        " CORP.",
        " CORP",
        " COMPANY",
        " CO.",
        " CO",
        " LP",
        " L.P.",
        " LLP",
        " L.L.P.",
        " PROPERTIES",
        " HOLDINGS",
        " TRUST",
    ]
    for suff in suffixes:
        if name.endswith(suff):
            name = name[: -len(suff)]
            break
    # Remove punctuation, collapse whitespace
    name = re.sub(r"[^A-Z0-9 ]+", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def categorize_job_size(sf: float) -> str:
    if pd.isna(sf):
        return "UNKNOWN"
    if sf < 5000:
        return "SMALL"
    if sf < 20000:
        return "MEDIUM"
    if sf < 60000:
        return "LARGE"
    return "XL"


def categorize_urgency(age: float) -> str:
    if pd.isna(age):
        return "UNKNOWN"
    if age >= 22:
        return "CRITICAL"
    if age >= 18:
        return "HIGH"
    if age >= 15:
        return "MEDIUM"
    return "LOW"


def compute_lead_score(row: pd.Series) -> int:
    age = row.get("roof_age")
    size = row.get("job_size")
    est = row.get("estimated_cost")

    score = 0
    if pd.notna(age):
        if age >= 22:
            score += 3
        elif age >= 18:
            score += 2
        elif age >= 15:
            score += 1

    size_weights = {"SMALL": 0, "MEDIUM": 1, "LARGE": 2, "XL": 3}
    score += size_weights.get(size, 0)

    if pd.notna(est) and est >= 500000:
        score += 1

    return int(max(1, min(5, score)))


def choose_owner(row: pd.Series) -> str:
    prop = str(row.get("property_owner_name") or "").strip()
    parcel = str(row.get("parcel_owner_name") or "").strip()
    return (prop or parcel).upper()


def infer_decision_maker(category: str) -> str:
    if category == "Government / Public":
        return "Facilities Director or Capital Projects Manager"
    if category == "Religious / Non-profit":
        return "Facilities Manager or Church Board/Administrator"
    if category in ("Institutional / Campus", "Institutional / Fund Owner"):
        return "Asset Manager or Facilities Director at the owning institution"
    if category == "Commercial Investor / LLC":
        return "Owner/Managing Member or Asset Manager"
    if category == "Individual / Local Owner":
        return "Property Owner"
    return "Owner or Property Manager"


def build_territory(row: pd.Series, city: str) -> str:
    parts: List[str] = []
    for col in ("neighborhood", "mainstreet_district", "commissioner_district"):
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    if not parts:
        cfg = CITY_CONFIG.get(city, CITY_CONFIG[DEFAULT_CITY])
        return f"{cfg['city']} - Unclassified"
    seen = set()
    ordered = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return " / ".join(ordered)


def route_label(row: pd.Series, city: str) -> str:
    cfg = CITY_CONFIG.get(city, CITY_CONFIG[DEFAULT_CITY])
    terr = row.get("territory") or cfg["city"]
    seq = int(row.get("route_seq") or 0)
    bucket = seq // 10 + 1
    short = terr.split(" / ")[0][:15]
    return f"{short}-R{bucket}"


def build_lead_summary(row: pd.Series) -> str:
    addr = str(row.get("permit_address") or "").title()
    year = row.get("built_year")
    size = row.get("job_size") or "UNKNOWN"
    use_case = row.get("use_case_guess") or "Commercial"
    sf = row.get("square_footage")

    parts: List[str] = []
    if pd.notna(year):
        parts.append(f"{int(year)} roof")
    else:
        parts.append("Roof permit on file")

    if size != "UNKNOWN":
        parts.append(size.lower())

    parts.append(use_case.lower())

    headline = " ".join(parts)

    if pd.notna(sf) and sf > 0:
        size_phrase = f" (~{int(sf):,} SF)"
    else:
        size_phrase = ""

    return f"{headline} at {addr}{size_phrase}".strip()


def build_why_now(row: pd.Series) -> str:
    age = row.get("roof_age")
    urgency = row.get("urgency") or "UNKNOWN"
    score = row.get("lead_score")

    reasons: List[str] = []
    if pd.notna(age):
        reasons.append(f"roof is approximately {int(age)} years old")

    if urgency in ("CRITICAL", "HIGH"):
        reasons.append("likely at or beyond typical warranty life")
    elif urgency == "MEDIUM":
        reasons.append("approaching end of typical warranty period")

    size = row.get("job_size")
    if size in ("LARGE", "XL"):
        reasons.append(f"{size.lower()} job size suitable for commercial crews")

    if pd.notna(score) and score >= 4:
        reasons.append("ranks among the higher-value opportunities in this dataset")

    if not reasons:
        return "No newer roof permits found; potential candidate for proactive warranty replacement."

    return (
        "No newer roof permits found for this address; "
        + ", ".join(reasons)
        + "."
    )


def enrich_survivors_with_owner_and_territory(
    survivors: pd.DataFrame, client: Socrata, city: str
) -> pd.DataFrame:
    """
    For the smaller set of expiring assets, pull in owner and territory
    fields via permit_number to avoid heavy wide queries over the full dataset.
    """
    if survivors.empty or "permit_number" not in survivors.columns:
        return survivors

    # Orlando has rich owner / territory fields on the permit applications
    # dataset. Dallas does not expose equivalent owner / neighborhood data
    # on the Building Permits dataset, so we skip this enrichment there.
    if city != "orlando":
        return survivors

    permits = survivors["permit_number"].dropna().unique().tolist()
    if not permits:
        return survivors

    needed_cols = [
        "permit_number",
        "property_owner_name",
        "parcel_owner_name",
        "parcel_number",
        "neighborhood",
        "mainstreet_district",
        "commissioner_district",
    ]

    extra_rows: List[dict] = []
    batch_size = 40
    for i in range(0, len(permits), batch_size):
        batch_ids = permits[i : i + batch_size]
        id_list = ",".join(f"'{pid}'" for pid in batch_ids)
        where = f"permit_number in ({id_list})"
        resp = client.get(DATASET_ID, where=where, select=",".join(needed_cols))
        extra_rows.extend(resp)

    if not extra_rows:
        return survivors

    extra_df = pd.DataFrame.from_records(extra_rows)
    for col in ("property_owner_name", "parcel_owner_name"):
        if col in extra_df.columns:
            extra_df[col] = extra_df[col].astype(str).str.upper().str.strip()

    merged = survivors.merge(extra_df, on="permit_number", how="left")
    return merged


def build_where_clause(
    start_year: int, end_year: int, roof_fields: Sequence[str], city: str
) -> str:
    """
    Construct the SoQL filter:
    - date field within the year span
    - roof-related worktype / descriptive text
    """
    date_start = f"{start_year}-01-01T00:00:00"
    date_end = f"{end_year}-12-31T23:59:59"

    if city == "dallas":
        # Dallas "issued_date" is a text field in e7gq-4sah, so we apply
        # date filtering after retrieval in pandas. Here we only filter on
        # roof-related text to keep the API pull small.
        date_field = "issued_date"
    else:
        # Orlando and any future cities default to processed_date.
        date_field = "processed_date"

    # Use both worktype-style fields and descriptive text fields where available.
    clauses: List[str] = []
    if city == "orlando":
        # Prioritize worktype = 'Roof' where possible (Orlando-specific).
        clauses.append('upper(worktype) = "ROOF"')

    # Text search in descriptive fields (e.g. project_name, work_description).
    text_bits: List[str] = []
    for field in roof_fields:
        text_bits.append(f"upper({field}) like \"%ROOF%\"")
        text_bits.append(f"upper({field}) like \"%REROOF%\"")
        text_bits.append(f"upper({field}) like \"%NEW ROOF%\"")
    if text_bits:
        clauses.append("(" + " OR ".join(text_bits) + ")")

    roof_clause = " OR ".join(clauses) if clauses else "1=1"

    if city == "dallas":
        # Date filtering handled after fetch in pandas; only apply roof clause here.
        return f"({roof_clause})"

    where_parts: List[str] = [
        f"{date_field} between '{date_start}' and '{date_end}'",
        f"({roof_clause})",
    ]
    return " AND ".join(where_parts)


def find_addresses_with_new_roof(
    old_permits: pd.DataFrame, roof_fields: Sequence[str], city: str, client: Socrata
) -> set[str]:
    """
    For the addresses in old_permits, check whether any have roof permits
    in the newer time window, without scanning the entire dataset.
    """
    if old_permits.empty or "permit_address" not in old_permits.columns:
        return set()

    # Build a normalized key set for the historical addresses we care about.
    key_col = "address_key" if "address_key" in old_permits.columns else "permit_address"
    old_keys = (
        old_permits[key_col]
        .dropna()
        .astype(str)
        .map(normalize_address_key)
        .unique()
        .tolist()
    )
    old_key_set: set[str] = {k for k in old_keys if k}
    if not old_key_set:
        return set()

    logging.info(
        "Checking %d historical address keys for newer roof permits in %s",
        len(old_key_set),
        city,
    )

    date_start = f"{NEW_START_YEAR}-01-01T00:00:00"
    date_end = f"{NEW_END_YEAR}-12-31T23:59:59"

    if city == "dallas":
        date_field = "issued_date"
        address_field = "street_address"
    else:
        date_field = "processed_date"
        address_field = "permit_address"

    # For "new" roofs, be stricter than for the historical pull:
    # focus on obvious re-roof / replacement language rather than any
    # mention of "roof" to avoid treating minor repairs as resets.
    text_bits: List[str] = []
    for field in roof_fields:
        text_bits.append(f'upper({field}) like "%REROOF%"')
        text_bits.append(f'upper({field}) like "%RE-ROOF%"')
        text_bits.append(f'upper({field}) like "%RE ROOF%"')
        text_bits.append(f'upper({field}) like "%NEW ROOF%"')
        text_bits.append(f'upper({field}) like "%ROOF REPLACEMENT%"')
    roof_clause = " OR ".join(text_bits) if text_bits else 'upper(worktype) = "ROOF"'

    # Track normalized address keys so minor formatting differences
    # (e.g., "ST" vs "STREET") do not cause false survival.
    found: set[str] = set()
    limit = 10000
    dataset_ids = get_city_dataset_ids(city)

    for dataset_id in dataset_ids:
        offset = 0
        while True:
            if city == "dallas":
                # Date is text; fetch all likely roof permits and filter by date locally.
                where = f"({roof_clause})"
                rows = client.get(
                    dataset_id,
                    where=where,
                    select=f"{address_field},{date_field}",
                    limit=limit,
                    offset=offset,
                )
            else:
                where = (
                    f"{date_field} between '{date_start}' and '{date_end}'"
                    f" AND ({roof_clause})"
                )
                rows = client.get(
                    dataset_id,
                    where=where,
                    select=address_field,
                    limit=limit,
                    offset=offset,
                )

            if not rows:
                break

            for r in rows:
                addr_raw = str(r.get(address_field, "")).upper().strip()
                if not addr_raw:
                    continue
                if city == "dallas":
                    ts = r.get(date_field)
                    ts_parsed = pd.to_datetime(ts, errors="coerce")
                    if pd.isna(ts_parsed):
                        continue
                    if ts_parsed < pd.Timestamp(f"{NEW_START_YEAR}-01-01") or ts_parsed > pd.Timestamp(
                        f"{NEW_END_YEAR}-12-31"
                    ):
                        continue
                addr_key = normalize_address_key(addr_raw)
                if addr_key and addr_key in old_key_set:
                    found.add(addr_key)

            offset += limit

    logging.info("Found %d address keys with newer roof permits in %s", len(found), city)
    return found


def fetch_permits(
    start_year: int,
    end_year: int,
    roof_fields: Sequence[str],
    city: str,
    client: Optional[Socrata] = None,
) -> pd.DataFrame:
    """
    Pull permits for the given year window. Fetches all rows via pagination.
    """
    client = client or get_client(city=city)
    # Use a moderate page size that the API handles reliably.
    limit = 10000
    rows: List[dict] = []
    where_clause = build_where_clause(start_year, end_year, roof_fields, city)

    if city == "dallas":
        # Dallas Building Permits dataset field names.
        select_cols = [
            "permit_number",
            "street_address",
            "issued_date",
            "work_description",
            "permit_type",
            "land_use",
            "value",
            "area",
        ]
    else:
        # Orlando Permit Applications dataset field names.
        select_cols = [
            "permit_number",
            "permit_address",
            "processed_date",
            "project_name",
            "worktype",
            "application_type",
            "estimated_cost",
            "square_footage",
        ]
        if "nature_of_work" in roof_fields:
            select_cols.append("nature_of_work")

    # Ensure any roof_fields we reference in WHERE are also selected.
    for field in roof_fields:
        if field not in select_cols:
            select_cols.append(field)

    dataset_ids = get_city_dataset_ids(city)
    for dataset_id in dataset_ids:
        offset = 0
        while True:
            batch = client.get(
                dataset_id,
                where=where_clause,
                select=",".join(select_cols),
                limit=limit,
                offset=offset,
            )
            if not batch:
                break
            rows.extend(batch)
            offset += limit

    if not rows:
        return pd.DataFrame()

    df_raw = pd.DataFrame.from_records(rows)
    df = normalize_raw_permits(df_raw, city)
    if city == "dallas" and not df.empty:
        # issued_date is text in e7gq-4sah; normalize then filter by year bounds.
        df = df[
            (df["processed_date"] >= f"{start_year}-01-01")
            & (df["processed_date"] <= f"{end_year}-12-31")
        ]
    return df


def find_expiring_assets(city: str = DEFAULT_CITY, app_token: Optional[str] = None) -> pd.DataFrame:
    """
    Identify historical roof permits that have not received a newer roof permit.
    """
    client = get_client(app_token, city=city)
    fields = available_fields(client, city)

    # Choose descriptive fields used to detect roof-related work.
    roof_fields: List[str] = []
    if city == "dallas":
        candidates = ["work_description"]
    else:
        # Orlando and default: use project_name for roof-related text search.
        candidates = ["project_name"]
    for candidate in candidates:
        if candidate in fields:
            roof_fields.append(candidate)
    if not roof_fields:
        roof_fields.append(candidates[0])

    # City-specific historical window:
    # - Orlando keeps the original 2003–2012 span.
    # - Dallas uses 2011–2013 to reflect the available Building Permits history.
    if city == "dallas":
        old_start_year = 2011
        old_end_year = 2013
    else:
        old_start_year = OLD_START_YEAR
        old_end_year = OLD_END_YEAR

    old_permits = fetch_permits(old_start_year, old_end_year, roof_fields, city, client)

    # Normalize and derive commercial flag for historical permits only
    if not old_permits.empty:
        old_permits["application_type"] = old_permits["application_type"].astype(str).str.upper()
        old_permits["estimated_cost"] = pd.to_numeric(old_permits["estimated_cost"], errors="coerce")
        old_permits["square_footage"] = pd.to_numeric(old_permits["square_footage"], errors="coerce")

        commercial_flag = (
            old_permits["application_type"].str.contains("COMM", na=False)
            | old_permits["square_footage"].ge(4000, fill_value=False)
            | old_permits["estimated_cost"].ge(175000, fill_value=False)
        )
        # Exclude obvious small single-family style projects
        probable_residential = (
            old_permits["square_footage"].lt(2500, fill_value=False)
            & old_permits["estimated_cost"].lt(150000, fill_value=False)
            & (
                old_permits["application_type"].str.contains("SINGLE", na=False)
                | old_permits["application_type"].str.contains("RES", na=False)
                | old_permits["application_type"].str.contains("SFR", na=False)
                | old_permits["application_type"].str.contains("TOWN", na=False)
            )
        )
        old_permits["is_commercial"] = commercial_flag & ~probable_residential

    if "is_commercial" in old_permits.columns:
        old_permits = old_permits[old_permits["is_commercial"]]
    else:
        # If we could not compute a commercial flag, treat as no candidates.
        old_permits = old_permits.iloc[0:0]

    if old_permits.empty:
        logging.info("No historical commercial roof permits found for city=%s in configured window.", city)
        return old_permits

    new_addresses = find_addresses_with_new_roof(old_permits, roof_fields, city, client)
    key_col = "address_key" if "address_key" in old_permits.columns else "permit_address"
    survivors = old_permits[~old_permits[key_col].isin(new_addresses)].copy()

    survivors["built_year"] = survivors["processed_date"].dt.year

    # Enrich expiring assets with owner / territory fields only for this smaller set
    survivors = enrich_survivors_with_owner_and_territory(survivors, client, city)

    # Derived analytics for sales value
    current_year = datetime.now().year
    survivors["roof_age"] = current_year - survivors["built_year"]
    # Only keep roofs that are at least a certain age.
    # Orlando uses the original 15-year threshold; Dallas uses 14 years to
    # account for shorter available history in the Building Permits data.
    min_age = 14 if city == "dallas" else 15
    survivors = survivors[survivors["roof_age"] >= min_age].copy()

    survivors["job_size"] = survivors["square_footage"].apply(categorize_job_size)
    survivors["urgency"] = survivors["roof_age"].apply(categorize_urgency)

    survivors["lead_score"] = survivors.apply(compute_lead_score, axis=1)

    # Owner-centric enrichment
    survivors["owner_name"] = survivors.apply(choose_owner, axis=1)
    survivors["owner_category"] = survivors["owner_name"].apply(categorize_owner)
    survivors["owner_group_key"] = survivors["owner_name"].apply(normalize_owner_key)
    # Group size: how many expiring roofs appear to share this owner
    survivors["owner_group_size"] = (
        survivors.groupby("owner_group_key")["owner_group_key"].transform("size")
    )

    survivors["likely_decision_maker"] = survivors["owner_category"].apply(infer_decision_maker)

    # Territory / routing suggestions
    survivors["territory"] = survivors.apply(lambda row: build_territory(row, city), axis=1)
    # Simple routing bucket: chunk leads within a territory into small groups
    survivors = survivors.sort_values(["territory", "permit_address"]).reset_index(drop=True)
    survivors["route_seq"] = survivors.groupby("territory").cumcount()

    survivors["route_group"] = survivors.apply(lambda row: route_label(row, city), axis=1)

    # LLM-style descriptive fields using deterministic templates.
    survivors["use_case_guess"] = survivors.apply(
        lambda row: infer_use_case(
            str(row.get("application_type") or ""),
            str(row.get("project_name") or ""),
        ),
        axis=1,
    )

    survivors["lead_summary"] = survivors.apply(build_lead_summary, axis=1)
    survivors["why_now"] = survivors.apply(build_why_now, axis=1)

    survivors["status"] = survivors["built_year"].apply(
        lambda year: f"Expiring Asset: {year}" if pd.notna(year) else "Expiring Asset"
    )

    # Standard address fields for external enrichment tools
    survivors["address"] = survivors["permit_address"].str.title()
    cfg = CITY_CONFIG.get(city, CITY_CONFIG[DEFAULT_CITY])
    survivors["city"] = cfg["city"]
    survivors["state"] = cfg["state"]
    survivors["zip"] = ""

    # Ensure optional Orlando-specific columns exist so the output schema
    # stays consistent across cities.
    for col in ("neighborhood", "mainstreet_district", "commissioner_district"):
        if col not in survivors.columns:
            survivors[col] = ""

    output_cols = [
        "permit_number",
        "permit_address",
        "address",
        "city",
        "state",
        "zip",
        "processed_date",
        "built_year",
        "roof_age",
        "job_size",
        "urgency",
        "lead_score",
        "owner_name",
        "owner_category",
        "owner_group_key",
        "owner_group_size",
        "likely_decision_maker",
        "territory",
        "route_group",
        "use_case_guess",
        "lead_summary",
        "why_now",
        "application_type",
        "estimated_cost",
        "square_footage",
        "neighborhood",
        "mainstreet_district",
        "commissioner_district",
        "project_name",
        "is_commercial",
        "status",
    ]
    if "nature_of_work" in survivors.columns:
        output_cols.insert(3, "nature_of_work")

    return survivors[output_cols]


def write_leads_to_duckdb(leads: pd.DataFrame, db_path: str, table: str = "warranty_leads") -> None:
    """
    Persist the leads DataFrame into a local DuckDB database.

    This gives you a free, embedded analytics store you can query alongside
    any other enrichment tables you build with open-source tools.
    """
    if duckdb is None:
        raise ImportError(
            "duckdb is not installed. Install it with 'pip install duckdb' to use --duckdb."
        )

    conn = duckdb.connect(db_path)
    try:
        conn.register("leads_df", leads)
        conn.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM leads_df")
        conn.unregister("leads_df")
    finally:
        conn.close()


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("warranty_hunter.log", mode="a", encoding="utf-8"),
        ],
    )

    parser = argparse.ArgumentParser(
        description=(
            "Identify commercial roofs nearing warranty end-of-life "
            "using city permit datasets (currently Orlando, FL and Dallas, TX)."
        )
    )
    parser.add_argument(
        "--token",
        dest="token",
        help="Socrata app token (overrides SOCRATA_APP_TOKEN environment variable if provided).",
        default=None,
    )
    parser.add_argument(
        "--duckdb",
        dest="duckdb_path",
        help=(
            "Optional path to a DuckDB database file. When provided, the script will "
            "also write the resulting leads into a 'warranty_leads' table inside that DB."
        ),
        default=None,
    )
    parser.add_argument(
        "--city",
        dest="city",
        choices=sorted(CITY_CONFIG.keys()),
        default=DEFAULT_CITY,
        help=(
            "Target city for permit search. "
            "Defaults to 'orlando'. Supported values: orlando, dallas."
        ),
    )
    args = parser.parse_args(argv)

    leads = find_expiring_assets(city=args.city, app_token=args.token)
    if leads.empty:
        logging.info("No expiring assets identified for city=%s.", args.city)
        return

    leads.to_csv(OUTPUT_TABLE, index=False)
    logging.info("Saved %d expiring assets to %s.", len(leads), OUTPUT_TABLE)

    if args.duckdb_path:
        write_leads_to_duckdb(leads, args.duckdb_path)
        logging.info(
            "Wrote %d expiring assets into DuckDB database '%s' (table: warranty_leads).",
            len(leads),
            args.duckdb_path,
        )


if __name__ == "__main__":
    main()
