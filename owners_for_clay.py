"""
owners_for_clay.py

Export a deduplicated, owner-level CSV from the warranty_leads DuckDB table
for upload into Clay.

Typical Clay workflow:

1) Build base leads and DuckDB:
     python warranty_hunter.py --duckdb warranty.duckdb
   or via the pipeline:
     python pipeline_orlando.py build-base

2) Export owners_for_clay.csv (one row per owner_group_key):
     python owners_for_clay.py --db warranty.duckdb --output owners_for_clay.csv
   or via the pipeline:
     python pipeline_orlando.py export-owners-for-clay

   The owners_for_clay.csv schema is designed for Clay:
   - owner_group_key   (primary join key back to leads)
   - owner_name        (representative owner name for the group)
   - num_properties    (count of expiring-roof properties in that group)
   - sample_address    (one representative address in the group)
   - city
   - state
   - max_roof_age      (maximum roof_age across the group)
   - avg_roof_age      (average roof_age across the group)
   - lead_score_max    (maximum lead_score across the group)
   - owner_group_size  (redundant with num_properties, kept for convenience)

3) Upload owners_for_clay.csv into Clay and use Clay to:
   - identify the correct company/domain for each owner_group_key
   - find 1–3 decision makers (Facilities/Property/Asset Manager, etc.)
   - enrich each contact with email and phone

4) Export a Clay output CSV named clay_contacts_enriched.csv with columns:
   - owner_group_key
   - contact_name_1, contact_title_1, contact_email_1, contact_phone_1
   - contact_name_2, contact_title_2, contact_email_2, contact_phone_2
   - contact_name_3, contact_title_3, contact_email_3, contact_phone_3
   (additional columns are fine; they will be passed through)
"""

from __future__ import annotations

import argparse
from typing import Optional

import duckdb


def export_owners_for_clay(
    db_path: str = "warranty.duckdb",
    leads_table: str = "warranty_leads",
    output_csv: str = "owners_for_clay.csv",
    output_table: str = "owners_for_clay",
) -> None:
    """
    Build an owner-level table from the property-level warranty_leads table
    and write it both into DuckDB and to a CSV suitable for Clay.
    """
    conn = duckdb.connect(db_path)
    try:
        # Create or replace a DuckDB table with one row per owner_group_key.
        conn.execute(
            f"""
            CREATE OR REPLACE TABLE {output_table} AS
            SELECT
                owner_group_key,
                MIN(owner_name) AS owner_name,
                COUNT(*) AS num_properties,
                MIN(address) AS sample_address,
                MIN(city) AS city,
                MIN(state) AS state,
                MAX(roof_age) AS max_roof_age,
                AVG(roof_age) AS avg_roof_age,
                MAX(lead_score) AS lead_score_max,
                MAX(owner_group_size) AS owner_group_size
            FROM {leads_table}
            WHERE owner_group_key IS NOT NULL
              AND owner_group_key <> ''
            GROUP BY owner_group_key
            ORDER BY num_properties DESC
            """
        )

        owners_df = conn.execute(f"SELECT * FROM {output_table}").fetchdf()
    finally:
        conn.close()

    owners_df.to_csv(output_csv, index=False)
    print(f"Saved {len(owners_df)} owners to {output_csv} (table: {output_table})")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export a deduplicated owner list from the warranty_leads DuckDB table "
            "for upload into Clay."
        )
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
        "--output",
        dest="output_csv",
        default="owners_for_clay.csv",
        help="Output CSV path for Clay owner-level export (default: owners_for_clay.csv).",
    )
    parser.add_argument(
        "--output-table",
        dest="output_table",
        default="owners_for_clay",
        help="DuckDB table name for owner-level data (default: owners_for_clay).",
    )
    args = parser.parse_args(argv)

    export_owners_for_clay(
        db_path=args.db_path,
        leads_table=args.leads_table,
        output_csv=args.output_csv,
        output_table=args.output_table,
    )


if __name__ == "__main__":
    main()

