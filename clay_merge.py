"""
clay_merge.py

Merge Clay-enriched contacts back into the property-level warranty_leads
table using DuckDB as the central store.

Expected Clay export contract (clay_contacts_enriched.csv):

- One row per owner_group_key (the same normalized key produced by
  warranty_hunter.py and exported via owners_for_clay.py).
- Required column:
    owner_group_key
- Recommended contact columns (up to 3 contacts per owner):
    contact_name_1,  contact_title_1,  contact_email_1,  contact_phone_1
    contact_name_2,  contact_title_2,  contact_email_2,  contact_phone_2
    contact_name_3,  contact_title_3,  contact_email_3,  contact_phone_3

Clay can include additional columns (e.g., company_domain, linkedin_url);
all non-key columns will be passed through to the enriched leads.

Typical workflow:

1) Build base leads + DuckDB:
     python warranty_hunter.py --duckdb warranty.duckdb
   or:
     python pipeline_orlando.py build-base

2) Export owners_for_clay.csv:
     python owners_for_clay.py --db warranty.duckdb
   or:
     python pipeline_orlando.py export-owners-for-clay

3) In Clay:
   - Import owners_for_clay.csv
   - Map owner_group_key through unchanged
   - Enrich with 1–3 best decision makers per owner
   - Export clay_contacts_enriched.csv using the schema above

4) Merge Clay contacts back into leads:
     python clay_merge.py --db warranty.duckdb \
         --leads-table warranty_leads \
         --clay-csv clay_contacts_enriched.csv \
         --output-table warranty_leads_enriched \
         --output-csv warranty_leads_enriched.csv

   or via the pipeline:
     python pipeline_orlando.py merge-clay
"""

from __future__ import annotations

import argparse
from typing import Optional

import duckdb
import pandas as pd


def add_owner_merge_key(df: pd.DataFrame, key_col: str = "owner_group_key") -> pd.DataFrame:
    """
    Add a normalized owner_merge_key column to a DataFrame based on owner_group_key.
    This mirrors the normalization used elsewhere: uppercased and trimmed.
    """
    if key_col not in df.columns:
        raise KeyError(f"Required column {key_col!r} not found in contacts CSV.")

    out = df.copy()
    out["owner_merge_key"] = out[key_col].astype(str).str.upper().str.strip()
    return out


def merge_clay_contacts(
    db_path: str = "warranty.duckdb",
    leads_table: str = "warranty_leads",
    clay_csv_path: str = "clay_contacts_enriched.csv",
    output_table: str = "warranty_leads_enriched",
    output_csv: str = "warranty_leads_enriched.csv",
) -> None:
    """
    Load leads from DuckDB and Clay contacts from CSV, join on owner_group_key,
    and write a property-level enriched table + CSV.
    """
    conn = duckdb.connect(db_path)
    try:
        leads = conn.execute(f"SELECT * FROM {leads_table}").fetchdf()
    finally:
        conn.close()

    if leads.empty:
        raise RuntimeError(f"No rows found in DuckDB table {leads_table!r}.")

    clay_contacts = pd.read_csv(clay_csv_path)
    if clay_contacts.empty:
        raise RuntimeError(f"Clay contacts CSV {clay_csv_path!r} is empty.")

    # Normalize join key on both sides.
    leads_norm = leads.copy()
    if "owner_group_key" not in leads_norm.columns:
        raise KeyError("Leads table must contain 'owner_group_key' column.")
    leads_norm["owner_merge_key"] = leads_norm["owner_group_key"].astype(str).str.upper().str.strip()

    clay_norm = add_owner_merge_key(clay_contacts, key_col="owner_group_key")

    # Keep all non-key columns from Clay and join on owner_merge_key.
    clay_value_cols = [c for c in clay_norm.columns if c not in ("owner_group_key", "owner_merge_key")]
    clay_for_merge = clay_norm[["owner_merge_key"] + clay_value_cols]

    merged = leads_norm.merge(clay_for_merge, on="owner_merge_key", how="left")
    merged.drop(columns=["owner_merge_key"], inplace=True)

    merged.to_csv(output_csv, index=False)
    print(f"Saved {len(merged)} enriched leads with Clay contacts to {output_csv}")

    conn = duckdb.connect(db_path)
    try:
        conn.register("enriched_df", merged)
        conn.execute(f"CREATE OR REPLACE TABLE {output_table} AS SELECT * FROM enriched_df")
        conn.unregister("enriched_df")
    finally:
        conn.close()


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Merge Clay contacts export into warranty_hunter leads using DuckDB."
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        default="warranty.duckdb",
        help="Path to DuckDB database file (default: warranty.duckdb).",
    )
    parser.add_argument(
        "--leads-table",
        dest="leads_table",
        default="warranty_leads",
        help="DuckDB table containing property-level leads (default: warranty_leads).",
    )
    parser.add_argument(
        "--clay-csv",
        dest="clay_csv_path",
        default="clay_contacts_enriched.csv",
        help="Path to Clay contacts CSV (default: clay_contacts_enriched.csv).",
    )
    parser.add_argument(
        "--output-table",
        dest="output_table",
        default="warranty_leads_enriched",
        help="DuckDB table name for enriched leads (default: warranty_leads_enriched).",
    )
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default="warranty_leads_enriched.csv",
        help="Output CSV path for enriched leads (default: warranty_leads_enriched.csv).",
    )
    args = parser.parse_args(argv)

    merge_clay_contacts(
        db_path=args.db_path,
        leads_table=args.leads_table,
        clay_csv_path=args.clay_csv_path,
        output_table=args.output_table,
        output_csv=args.output_csv,
    )


if __name__ == "__main__":
    main()

