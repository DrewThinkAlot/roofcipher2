"""
duckdb_enrichment.py

LEGACY: superseded by the Clay-based enrichment pipeline.
This module is kept for reference and backwards compatibility only.

Minimal, open-source-friendly enrichment pipeline around warranty_hunter outputs.

Workflow (FOSS-only, legacy):
1) Run warranty_hunter.py to produce warranty_leads.csv
   and optionally load it into DuckDB:
      python warranty_hunter.py --duckdb warranty.duckdb

2) Use your free/open-source tools (Scrapy, Playwright, spaCy, local LLM via
   Ollama, etc.) to build a contacts CSV with columns like:
      owner_group_key (or company_name)
      contact_name
      contact_title
      contact_email
      contact_phone

3) Run this script to merge those contacts back onto the leads,
   using DuckDB as the join/analytics engine:
      python duckdb_enrichment.py --db warranty.duckdb \
          --contacts contacts_open_source.csv \
          --output warranty_leads_enriched.csv

You can then keep using DuckDB for further analysis, dashboards,
or additional enrichment steps—all with free/open-source components.
"""

from __future__ import annotations

import argparse
from typing import Optional

import pandas as pd

try:
    import duckdb  # type: ignore[import]
except ImportError:
    duckdb = None


def add_owner_merge_key(
    df: pd.DataFrame, name_col: str = "owner_name", group_col: str = "owner_group_key"
) -> pd.DataFrame:
    """
    Add a normalized owner_merge_key column to a DataFrame.
    Prefers group_col when present; otherwise falls back to name_col.

    This mirrors the logic used in apollo_merge.py but is intentionally
    generic: the contacts can come from any open-source-based enrichment
    process (scrapers, local LLM, etc.).
    """
    df = df.copy()

    if group_col in df.columns:
        key_series = df[group_col].astype(str)
    elif name_col in df.columns:
        key_series = df[name_col].astype(str)
    else:
        raise KeyError(f"Neither {group_col!r} nor {name_col!r} found in columns.")

    df["owner_merge_key"] = key_series.str.upper().str.strip()
    return df


def prepare_contacts_for_merge(
    contacts: pd.DataFrame,
    name_col: str = "company_name",
    group_col: str = "owner_group_key",
    full_name_col: str = "contact_name",
    title_col: str = "contact_title",
    email_col: str = "contact_email",
    phone_col: str = "contact_phone",
    max_contacts_per_owner: int = 3,
) -> pd.DataFrame:
    """
    Normalize a generic contacts CSV into a compact table with:
    - owner_merge_key
    - up to N contacts per owner, each with name/title/email/phone.

    This is intentionally flexible: as long as your enrichment
    system produces these columns (or you remap them here), it
    will merge cleanly back into the leads.
    """
    df = contacts.copy()

    # Ensure expected contact fields exist (fill with empty strings if missing).
    for col in (full_name_col, title_col, email_col, phone_col):
        if col not in df.columns:
            df[col] = ""

    # Build owner_merge_key using owner_group_key if available, otherwise company_name.
    df = add_owner_merge_key(df, name_col=name_col, group_col=group_col)

    # Keep only rows with a non-empty merge key.
    df = df[df["owner_merge_key"].notna() & (df["owner_merge_key"] != "")]

    # Optionally, drop rows without an email or phone if you want only actionable contacts.
    df = df[
        (df[email_col].notna() & (df[email_col] != ""))
        | (df[phone_col].notna() & (df[phone_col] != ""))
    ]

    # Within each owner, keep the first few contacts (you control ranking upstream).
    df = df.copy()
    df.sort_values(["owner_merge_key"], inplace=True)
    df["contact_rank"] = df.groupby("owner_merge_key").cumcount() + 1
    df = df[df["contact_rank"] <= max_contacts_per_owner]

    # Pivot to wide format: one row per owner_merge_key.
    wide = df.pivot(
        index="owner_merge_key",
        columns="contact_rank",
        values=[full_name_col, title_col, email_col, phone_col],
    )

    # Flatten MultiIndex columns into names like contact_name1, contact_title1, etc.
    wide.columns = [
        f"{field.replace(full_name_col, 'contact_name').replace(title_col, 'contact_title').replace(email_col, 'contact_email').replace(phone_col, 'contact_phone')}{int(rank)}"
        for field, rank in wide.columns.to_flat_index()
    ]
    wide.reset_index(inplace=True)

    return wide


def enrich_leads_with_contacts_duckdb(
    db_path: str,
    leads_table: str,
    contacts_path: str,
    output_path: str,
    output_table: str,
) -> None:
    """
    Load leads from DuckDB, merge in contact data from a CSV using owner_merge_key,
    and write an enriched CSV.

    The DuckDB database remains a central store you can keep reusing and
    enriching with other open-source tools.
    """
    if duckdb is None:
        raise ImportError(
            "duckdb is not installed. Install it with 'pip install duckdb' to use this script."
        )

    # Load leads from DuckDB into pandas for flexible manipulation.
    conn = duckdb.connect(db_path)
    try:
        leads = conn.execute(f"SELECT * FROM {leads_table}").fetchdf()
    finally:
        conn.close()

    contacts = pd.read_csv(contacts_path)

    leads = add_owner_merge_key(leads)
    contacts_wide = prepare_contacts_for_merge(contacts)

    merged = leads.merge(contacts_wide, on="owner_merge_key", how="left")
    merged.drop(columns=["owner_merge_key"], inplace=True)

    merged.to_csv(output_path, index=False)
    print(f"Saved enriched leads with open-source contacts to {output_path}")

    conn = duckdb.connect(db_path)
    try:
        conn.register("enriched_df", merged)
        conn.execute(f"CREATE OR REPLACE TABLE {output_table} AS SELECT * FROM enriched_df")
        conn.unregister("enriched_df")
    finally:
        conn.close()


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Use DuckDB as a hub to merge warranty_hunter leads with contacts "
            "produced by any open-source enrichment pipeline."
        )
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        default="warranty.duckdb",
        help="Path to DuckDB database created by warranty_hunter.py (default: warranty.duckdb).",
    )
    parser.add_argument(
        "--leads-table",
        dest="leads_table",
        default="warranty_leads",
        help="DuckDB table name containing leads (default: warranty_leads).",
    )
    parser.add_argument(
        "--contacts",
        dest="contacts_path",
        default="contacts_open_source.csv",
        help="Path to contacts CSV produced by your open-source tools (default: contacts_open_source.csv).",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        default="warranty_leads_enriched.csv",
        help="Output CSV path for enriched leads (default: warranty_leads_enriched.csv).",
    )
    parser.add_argument(
        "--output-table",
        dest="output_table",
        default="warranty_leads_enriched",
        help="Name of DuckDB table to store enriched leads (default: warranty_leads_enriched).",
    )
    args = parser.parse_args(argv)

    enrich_leads_with_contacts_duckdb(
        db_path=args.db_path,
        leads_table=args.leads_table,
        contacts_path=args.contacts_path,
        output_path=args.output_path,
        output_table=args.output_table,
    )


if __name__ == "__main__":
    main()

