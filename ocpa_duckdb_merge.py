"""
ocpa_duckdb_merge.py

Load OCPA-enriched owner data into DuckDB and join it to your
lead tables by owner_group_key so all fields live in the same
analytics store as your leads and contacts.

Typical workflow:

1) Generate leads and load into DuckDB:
     python warranty_hunter.py --duckdb warranty.duckdb

2) (Optional) Enrich with contacts into DuckDB using Clay:
     python clay_merge.py --db warranty.duckdb \
         --leads-table warranty_leads \
         --clay-csv clay_contacts_enriched.csv \
         --output-table warranty_leads_enriched \
         --output-csv warranty_leads_enriched.csv

3) Scrape OCPA and create ocpa_owners_enriched.csv:
     scrapy runspider ocpa_owner_spider.py \
         -a owners_csv=owners_for_clay.csv \
         -a url_column=ocpa_url \
         -o ocpa_owners_enriched.csv

4) Load OCPA data into DuckDB and join to leads:
     python ocpa_duckdb_merge.py --db warranty.duckdb \
         --ocpa-csv ocpa_owners_enriched.csv \
         --leads-table warranty_leads_enriched \
         --output-table warranty_leads_ocpa \
         --output-csv warranty_leads_ocpa.csv
"""

from __future__ import annotations

import argparse
from typing import Optional

import duckdb
import pandas as pd


def load_ocpa_to_duckdb(
    db_path: str,
    ocpa_csv_path: str,
    ocpa_table: str = "ocpa_owners",
) -> None:
    """
    Load ocpa_owners_enriched.csv into a DuckDB table.
    """
    conn = duckdb.connect(db_path)
    try:
        conn.execute(
            f"""
            CREATE OR REPLACE TABLE {ocpa_table} AS
            SELECT * FROM read_csv_auto(?, HEADER=TRUE)
            """,
            [ocpa_csv_path],
        )
    finally:
        conn.close()


def merge_leads_with_ocpa(
    db_path: str,
    leads_table: str = "warranty_leads_enriched",
    ocpa_table: str = "ocpa_owners",
    output_table: str = "warranty_leads_ocpa",
    output_csv: Optional[str] = None,
) -> None:
    """
    Create a joined DuckDB table with leads + OCPA fields,
    keyed by owner_group_key. Optionally export to CSV.
    """
    conn = duckdb.connect(db_path)
    try:
        conn.execute(
            f"""
            CREATE OR REPLACE TABLE {output_table} AS
            SELECT
                l.*,
                o.ocpa_url,
                o.ocpa_parcel_number,
                o.ocpa_owner_name,
                o.ocpa_mailing_address,
                o.ocpa_site_address
            FROM {leads_table} AS l
            LEFT JOIN {ocpa_table} AS o
              ON upper(coalesce(l.owner_group_key, '')) =
                 upper(coalesce(o.owner_group_key, ''))
            """
        )
        df = conn.execute(f"SELECT * FROM {output_table}").fetchdf()
    finally:
        conn.close()

    if output_csv:
        df.to_csv(output_csv, index=False)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Load OCPA owner data into DuckDB and join it to warranty leads "
            "by owner_group_key."
        )
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        default="warranty.duckdb",
        help="Path to DuckDB database (default: warranty.duckdb).",
    )
    parser.add_argument(
        "--ocpa-csv",
        dest="ocpa_csv_path",
        default="ocpa_owners_enriched.csv",
        help="Path to OCPA-enriched owners CSV (default: ocpa_owners_enriched.csv).",
    )
    parser.add_argument(
        "--ocpa-table",
        dest="ocpa_table",
        default="ocpa_owners",
        help="DuckDB table name for OCPA owners (default: ocpa_owners).",
    )
    parser.add_argument(
        "--leads-table",
        dest="leads_table",
        default="warranty_leads_enriched",
        help="DuckDB table name containing leads (default: warranty_leads_enriched).",
    )
    parser.add_argument(
        "--output-table",
        dest="output_table",
        default="warranty_leads_ocpa",
        help="DuckDB table name for joined leads + OCPA data (default: warranty_leads_ocpa).",
    )
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default="warranty_leads_ocpa.csv",
        help="Optional CSV path for joined leads (default: warranty_leads_ocpa.csv).",
    )
    args = parser.parse_args(argv)

    load_ocpa_to_duckdb(
        db_path=args.db_path,
        ocpa_csv_path=args.ocpa_csv_path,
        ocpa_table=args.ocpa_table,
    )

    merge_leads_with_ocpa(
        db_path=args.db_path,
        leads_table=args.leads_table,
        ocpa_table=args.ocpa_table,
        output_table=args.output_table,
        output_csv=args.output_csv,
    )


if __name__ == "__main__":
    main()
