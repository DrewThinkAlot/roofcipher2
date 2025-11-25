"""
spacy_enrich.py

Optional NLP enrichment step that uses spaCy on top of DuckDB-backed leads.

Typical workflow:
1) Generate leads and load into DuckDB:
     python warranty_hunter.py --duckdb warranty.duckdb

2) Enrich with contacts from your open-source pipeline:
     python duckdb_enrichment.py --db warranty.duckdb \
         --contacts contacts_open_source.csv \
         --output warranty_leads_enriched.csv \
         --output-table warranty_leads_enriched

3) Run this script to add role categories and a primary contact selection:
     python spacy_enrich.py --db warranty.duckdb \
         --input-table warranty_leads_enriched \
         --output-table warranty_leads_nlp \
         --output-csv warranty_leads_nlp.csv
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

import pandas as pd

try:
    import duckdb  # type: ignore[import]
except ImportError:
    duckdb = None

try:
    from openai import OpenAI  # type: ignore[import]
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None


ROLE_PRIORITY = {
    "Facilities / Operations": 5,
    "Property Management": 4,
    "Asset Management": 3,
    "Executive / Owner": 2,
    "Other / Unknown": 1,
}

# Persistent cache for LLM-based role classification.
# The cache is stored as JSON on disk so repeat runs do not re-classify
# the same titles.
ROLE_CACHE_VERSION = 1
ROLE_CACHE_PATH = Path(os.getenv("ROLE_CACHE_PATH", "data/role_cache.json"))
_ROLE_CACHE: dict[str, str] = {}


def _load_role_cache() -> None:
    """
    Load cached role classifications from disk into _ROLE_CACHE.

    The on-disk format is a small JSON document:
    {
        "version": 1,
        "entries": {
            "Director of Facilities": "Facilities / Operations",
            ...
        }
    }
    """
    global _ROLE_CACHE

    try:
        if not ROLE_CACHE_PATH.exists():
            return
        with ROLE_CACHE_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        # If anything goes wrong (corrupt JSON, permissions, etc.),
        # start with an empty cache rather than failing the script.
        _ROLE_CACHE = {}
        return

    version = payload.get("version")
    if version != ROLE_CACHE_VERSION:
        # Ignore mismatched versions; start fresh.
        _ROLE_CACHE = {}
        return

    entries = payload.get("entries") or {}
    if isinstance(entries, dict):
        # Ensure all keys and values are strings
        _ROLE_CACHE = {str(k): str(v) for k, v in entries.items()}
    else:
        _ROLE_CACHE = {}


def _save_role_cache() -> None:
    """
    Persist the in-memory _ROLE_CACHE to disk.
    """
    try:
        ROLE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": ROLE_CACHE_VERSION,
            "entries": _ROLE_CACHE,
        }
        with ROLE_CACHE_PATH.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception:
        # Caching should never break the main pipeline; ignore failures.
        return


# Load any existing cache at import time so classify_role_llm can use it.
_load_role_cache()


def classify_role_llm(title: str) -> Optional[str]:
    """
    Optional LLM-based role classification using OpenAI's gpt-5-mini.
    Falls back to None if OpenAI is not available or any error occurs.

    The API key must be provided via the OPENAI_API_KEY environment
    variable. This function does not embed or manage keys itself.
    """
    if not title:
        return None

    if OpenAI is None or not os.getenv("OPENAI_API_KEY"):
        return None

    cached = _ROLE_CACHE.get(title)
    if cached is not None:
        return cached

    client = OpenAI()

    system_prompt = (
        "You classify job titles into a small set of roles "
        "for commercial building roof warranty outreach."
    )
    user_prompt = (
        "Classify the following job title into exactly ONE of these labels:\n"
        "- Facilities / Operations\n"
        "- Property Management\n"
        "- Asset Management\n"
        "- Executive / Owner\n"
        "- Other / Unknown\n\n"
        f'Title: "{title}"\n\n'
        "Respond with just the label text, nothing else."
    )

    try:
        resp = client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        label = (resp.choices[0].message.content or "").strip()
    except Exception:
        return None

    norm = label.lower()
    if "facil" in norm or "operations" in norm:
        result = "Facilities / Operations"
    elif "property" in norm:
        result = "Property Management"
    elif "asset" in norm or "investment" in norm or "portfolio" in norm:
        result = "Asset Management"
    elif any(k in norm for k in ("owner", "principal", "ceo", "president", "partner")):
        result = "Executive / Owner"
    else:
        result = "Other / Unknown"

    _ROLE_CACHE[title] = result
    _save_role_cache()
    return result


def classify_role(title: str) -> str:
    text = (title or "").upper()
    if not text:
        return "Other / Unknown"

    if any(k in text for k in ("FACILITIES", "FACILITY", "MAINTENANCE", "OPERATIONS", "BUILDING ENGINEER")):
        return "Facilities / Operations"
    if any(k in text for k in ("PROPERTY MANAGER", "PROP MGR", "COMMUNITY MANAGER", "PORTFOLIO MANAGER")):
        return "Property Management"
    if any(k in text for k in ("ASSET MANAGER", "ACQUISITIONS", "INVESTMENTS", "PORTFOLIO DIRECTOR")):
        return "Asset Management"
    if any(
        k in text
        for k in (
            "OWNER",
            "PRINCIPAL",
            "PRESIDENT",
            "CEO",
            "MANAGING PARTNER",
            "MANAGING MEMBER",
        )
    ):
        return "Executive / Owner"
    return "Other / Unknown"


def classify_role_with_llm(title: str) -> str:
    """
    Use LLM-based classification when available, otherwise fall back
    to the deterministic keyword rules.
    """
    llm_label = classify_role_llm(title)
    if llm_label is not None:
        return llm_label
    return classify_role(title)


def choose_primary_contact(row: pd.Series) -> Tuple[int, str]:
    best_index = 0
    best_category = "Other / Unknown"
    best_priority = 0

    for idx in (1, 2, 3):
        def safe_get(col: str) -> str:
            val = row.get(col)
            if pd.isna(val):
                return ""
            return str(val).strip()

        name = safe_get(f"contact_name{idx}")
        title = safe_get(f"contact_title{idx}")
        email = safe_get(f"contact_email{idx}")
        phone = safe_get(f"contact_phone{idx}")

        if not (name or title or email or phone):
            continue

        category = classify_role_with_llm(title)
        priority = ROLE_PRIORITY.get(category, 0)

        if priority > best_priority:
            best_priority = priority
            best_category = category
            best_index = idx

    return best_index, best_category


def build_contact_note(row: pd.Series, idx: int, category: str) -> str:
    def safe_get(col: str) -> str:
        val = row.get(col)
        if pd.isna(val):
            return ""
        return str(val).strip()

    name = safe_get(f"contact_name{idx}")
    title = safe_get(f"contact_title{idx}")
    email = safe_get(f"contact_email{idx}")
    phone = safe_get(f"contact_phone{idx}")

    parts = []
    if name:
        parts.append(name)
    if title:
        parts.append(title)
    if category:
        parts.append(f"({category})")

    contact_desc = ", ".join(parts) if parts else "Unspecified contact"

    channel_bits = []
    if email:
        channel_bits.append("email available")
    if phone:
        channel_bits.append("phone available")

    channels = ", ".join(channel_bits) if channel_bits else "no direct contact info found"

    return f"Primary contact: {contact_desc}; {channels}."


def run_spacy_enrichment(
    db_path: str,
    input_table: str,
    output_table: str,
    output_csv: Optional[str],
    spacy_model: str,
) -> None:
    if duckdb is None:
        raise ImportError(
            "duckdb is not installed. Install it with 'pip install duckdb' to use this script."
        )

    conn = duckdb.connect(db_path)
    try:
        leads = conn.execute(f"SELECT * FROM {input_table}").fetchdf()
    finally:
        conn.close()

    # Map Clay columns if standard contact columns are missing
    if "contact_title1" not in leads.columns and "Jobtitle - People" in leads.columns:
        print("Mapping Clay '... - People' columns to 'contact_...1' columns.")
        leads["contact_title1"] = leads["Jobtitle - People"]
        
        # Construct name from First and Last if available
        if "Firstname - People" in leads.columns and "Lastname - People" in leads.columns:
            leads["contact_name1"] = (
                leads["Firstname - People"].fillna("") + " " + leads["Lastname - People"].fillna("")
            ).str.strip()
        else:
            leads["contact_name1"] = ""
            
        leads["contact_email1"] = leads.get("Work Email", "")
        leads["contact_phone1"] = ""  # Phone not clearly present in the snippet
        
        # Ensure other indices exist but are empty
        for i in (2, 3):
            leads[f"contact_name{i}"] = ""
            leads[f"contact_title{i}"] = ""
            leads[f"contact_email{i}"] = ""
            leads[f"contact_phone{i}"] = ""

    def enrich_row(row: pd.Series) -> pd.Series:
        idx, category = choose_primary_contact(row)
        if idx == 0:
            row["primary_contact_name"] = ""
            row["primary_contact_title"] = ""
            row["primary_contact_email"] = ""
            row["primary_contact_phone"] = ""
            row["primary_contact_role_category"] = "None"
            row["nlp_contact_note"] = "No contacts with actionable details."
            return row

        def safe_get(col: str) -> str:
            val = row.get(col)
            if pd.isna(val):
                return ""
            return str(val).strip()

        title = safe_get(f"contact_title{idx}")

        row["primary_contact_name"] = safe_get(f"contact_name{idx}")
        row["primary_contact_title"] = title
        row["primary_contact_email"] = safe_get(f"contact_email{idx}")
        row["primary_contact_phone"] = safe_get(f"contact_phone{idx}")
        row["primary_contact_role_category"] = category
        row["nlp_contact_note"] = build_contact_note(row, idx, category)
        return row

    enriched = leads.apply(enrich_row, axis=1)

    conn = duckdb.connect(db_path)
    try:
        conn.register("enriched_df", enriched)
        conn.execute(f"CREATE OR REPLACE TABLE {output_table} AS SELECT * FROM enriched_df")
        conn.unregister("enriched_df")
    finally:
        conn.close()

    if output_csv:
        enriched.to_csv(output_csv, index=False)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Add spaCy-based role categories and primary contact selection on top of DuckDB leads."
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        default="warranty.duckdb",
        help="Path to DuckDB database (default: warranty.duckdb).",
    )
    parser.add_argument(
        "--input-table",
        dest="input_table",
        default="warranty_leads_enriched",
        help="Name of DuckDB table that contains enriched leads (default: warranty_leads_enriched).",
    )
    parser.add_argument(
        "--output-table",
        dest="output_table",
        default="warranty_leads_nlp",
        help="Name of DuckDB table to store NLP-enriched leads (default: warranty_leads_nlp).",
    )
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default="warranty_leads_nlp.csv",
        help="Optional CSV path for NLP-enriched leads (default: warranty_leads_nlp.csv).",
    )
    parser.add_argument(
        "--spacy-model",
        dest="spacy_model",
        default="en_core_web_sm",
        help="spaCy model name to load (default: en_core_web_sm).",
    )
    args = parser.parse_args(argv)

    run_spacy_enrichment(
        db_path=args.db_path,
        input_table=args.input_table,
        output_table=args.output_table,
        output_csv=args.output_csv,
        spacy_model=args.spacy_model,
    )


if __name__ == "__main__":
    main()
