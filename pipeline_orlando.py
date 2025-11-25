"""
pipeline_orlando.py

Convenience CLI for the Orlando warranty-hunter workflow, using DuckDB
as the central store and Clay as the primary contact enrichment layer.

Core stages:
1) Build base leads from the City of Orlando Socrata API
   (property-level warranty_leads table + warranty_leads.csv).
2) Export a deduplicated owner list for Clay (owners_for_clay.csv).
3) After you enrich contacts in Clay and export clay_contacts_enriched.csv,
   merge those contacts back into the leads (warranty_leads_enriched).
4) Optionally, layer on OCPA enrichment and NLP scoring.

Example commands:

- Build base leads:
    python pipeline_orlando.py build-base

- Export owners for Clay:
    python pipeline_orlando.py export-owners-for-clay

- After Clay export (clay_contacts_enriched.csv), merge contacts:
    python pipeline_orlando.py merge-clay

- Optional: merge OCPA owner-level enrichment on top of either
  warranty_leads or warranty_leads_enriched (auto-detected):
    python pipeline_orlando.py merge-ocpa

- Optional: run spaCy NLP enrichment on the richest available table
  (prefers warranty_leads_ocpa, falls back to warranty_leads_enriched):
    python pipeline_orlando.py nlp
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

import duckdb
import pandas as pd

import warranty_hunter
from owners_for_clay import export_owners_for_clay
from ocpa_duckdb_merge import load_ocpa_to_duckdb, merge_leads_with_ocpa
from prepare_roofer_export import prepare_roofer_export

try:
    from spacy_enrich import run_spacy_enrichment  # type: ignore[import]
except ImportError:
    run_spacy_enrichment = None


def run_leads_step(db_path: str) -> None:
    """
    Generate property-level leads and optionally persist them into DuckDB.
    """
    leads = warranty_hunter.find_expiring_assets()
    if leads.empty:
        print("No expiring assets identified; aborting pipeline.")
        return

    leads.to_csv("warranty_leads.csv", index=False)
    print(f"Saved {len(leads)} expiring assets to warranty_leads.csv")

    if not db_path:
        return

    warranty_hunter.write_leads_to_duckdb(leads, db_path)
    print(f"Wrote leads into DuckDB {db_path} (table: warranty_leads)")


def run_export_owners_for_clay_step(db_path: str, output_csv: str = "owners_for_clay.csv") -> None:
    """
    Export one row per owner_group_key from the warranty_leads DuckDB table
    into owners_for_clay.csv for upload into Clay.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"DuckDB database not found at {db_path!r}. Run build-base first.")

    export_owners_for_clay(
        db_path=db_path,
        leads_table="warranty_leads",
        output_csv=output_csv,
        output_table="owners_for_clay",
    )


def run_clay_merge_step(
    db_path: str,
    clay_csv_path: str = "clay_contacts_enriched.csv",
    output_table: str = "warranty_leads_enriched",
    output_csv: str = "warranty_leads_enriched.csv",
) -> None:
    """
    Merge Clay contacts back into the property-level leads, producing
    warranty_leads_enriched in DuckDB and warranty_leads_enriched.csv.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"DuckDB database not found at {db_path!r}. Run build-base first.")

    if not os.path.exists(clay_csv_path):
        raise FileNotFoundError(
            f"Clay contacts CSV {clay_csv_path!r} not found. "
            f"Export it from Clay before running merge-clay."
        )

    # Import locally to avoid a circular import.
    from clay_merge import merge_clay_contacts

    merge_clay_contacts(
        db_path=db_path,
        leads_table="warranty_leads",
        clay_csv_path=clay_csv_path,
        output_table=output_table,
        output_csv=output_csv,
    )


def run_ocpa_merge_step(
    db_path: str,
    input_table: str = "auto",
    output_table: str = "warranty_leads_ocpa",
    output_csv: str = "warranty_leads_ocpa.csv",
) -> None:
    """
    Merge OCPA-enriched owner data on top of leads, keyed by owner_group_key.

    When input_table == 'auto' (default), this prefers warranty_leads_enriched
    if present, and falls back to warranty_leads otherwise.
    """
    if not os.path.exists("ocpa_owners_enriched.csv"):
        print("ocpa_owners_enriched.csv not found; skipping OCPA merge.")
        return

    conn = duckdb.connect(db_path)
    try:
        tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    finally:
        conn.close()

    if input_table == "auto":
        leads_table = "warranty_leads_enriched" if "warranty_leads_enriched" in tables else "warranty_leads"
    else:
        leads_table = input_table

    print(f"Using leads table {leads_table!r} for OCPA merge.")

    load_ocpa_to_duckdb(
        db_path=db_path,
        ocpa_csv_path="ocpa_owners_enriched.csv",
        ocpa_table="ocpa_owners",
    )

    merge_leads_with_ocpa(
        db_path=db_path,
        leads_table=leads_table,
        ocpa_table="ocpa_owners",
        output_table=output_table,
        output_csv=output_csv,
    )


def run_spacy_step(db_path: str, spacy_model: str = "en_core_web_sm") -> None:
    """
    Run spaCy NLP enrichment on the richest available leads table.

    Prefers warranty_leads_ocpa when present, otherwise falls back to
    warranty_leads_enriched. Writes warranty_leads_nlp in DuckDB and
    warranty_leads_nlp.csv on disk.
    """
    if run_spacy_enrichment is None:
        print("spaCy enrichment not available (spacy_enrich not importable); skipping NLP step.")
        return

    conn = duckdb.connect(db_path)
    try:
        tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    finally:
        conn.close()

    input_table = "warranty_leads_enriched"
    if "warranty_leads_ocpa" in tables:
        input_table = "warranty_leads_ocpa"

    print(f"Running spaCy enrichment on table {input_table!r} using model {spacy_model!r}.")

    run_spacy_enrichment(
        db_path=db_path,
        input_table=input_table,
        output_table="warranty_leads_nlp",
        output_csv="warranty_leads_nlp.csv",
        spacy_model=spacy_model,
    )


def run_roofer_export_step(
    input_csv: str = "warranty_leads_nlp.csv",
    output_csv: str = "warranty_leads_for_roofers.csv",
) -> None:
    """
    Build a slim, roofer-facing export CSV from the internal
    warranty_leads_nlp.csv dataset.

    This is typically run after Clay, OCPA, and NLP steps so that
    primary contacts and notes are fully populated.
    """
    prepare_roofer_export(input_csv=input_csv, output_csv=output_csv)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the Orlando warranty-hunter pipeline using DuckDB and Clay."
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        default="warranty.duckdb",
        help="Path to DuckDB database file (default: warranty.duckdb).",
    )

    subparsers = parser.add_subparsers(dest="command")

    # build-base: fetch permits, generate warranty_leads.csv + DuckDB table.
    subparsers.add_parser(
        "build-base",
        help="Generate warranty_leads.csv and load warranty_leads into DuckDB.",
    )

    # export-owners-for-clay: owner-level CSV for Clay.
    owners_parser = subparsers.add_parser(
        "export-owners-for-clay",
        help="Export owners_for_clay.csv from the warranty_leads DuckDB table.",
    )
    owners_parser.add_argument(
        "--output",
        dest="owners_output",
        default="owners_for_clay.csv",
        help="Output CSV path for Clay owner export (default: owners_for_clay.csv).",
    )

    # merge-clay: merge Clay contacts into leads.
    clay_parser = subparsers.add_parser(
        "merge-clay",
        help="Merge clay_contacts_enriched.csv into warranty_leads and update DuckDB.",
    )
    clay_parser.add_argument(
        "--clay-csv",
        dest="clay_csv_path",
        default="clay_contacts_enriched.csv",
        help="Path to Clay contacts CSV (default: clay_contacts_enriched.csv).",
    )
    clay_parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default="warranty_leads_enriched.csv",
        help="Output CSV path for enriched leads (default: warranty_leads_enriched.csv).",
    )
    clay_parser.add_argument(
        "--output-table",
        dest="output_table",
        default="warranty_leads_enriched",
        help="DuckDB table name for enriched leads (default: warranty_leads_enriched).",
    )

    # merge-ocpa: join OCPA owner-level data on top of leads.
    ocpa_parser = subparsers.add_parser(
        "merge-ocpa",
        help=(
            "Merge ocpa_owners_enriched.csv into leads in DuckDB. "
            "By default, uses warranty_leads_enriched if present, "
            "otherwise falls back to warranty_leads."
        ),
    )
    ocpa_parser.add_argument(
        "--input-table",
        dest="input_table",
        default="auto",
        help=(
            "Source leads table for OCPA merge (default: auto, which prefers "
            "warranty_leads_enriched if it exists, otherwise warranty_leads)."
        ),
    )
    ocpa_parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default="warranty_leads_ocpa.csv",
        help="Output CSV path for joined leads (default: warranty_leads_ocpa.csv).",
    )
    ocpa_parser.add_argument(
        "--output-table",
        dest="output_table",
        default="warranty_leads_ocpa",
        help="DuckDB table name for joined leads + OCPA data (default: warranty_leads_ocpa).",
    )

    # nlp: run spaCy enrichment on the richest available leads table.
    nlp_parser = subparsers.add_parser(
        "nlp",
        help=(
            "Run spaCy NLP enrichment on the most enriched leads table available "
            "(prefers warranty_leads_ocpa, then warranty_leads_enriched)."
        ),
    )
    nlp_parser.add_argument(
        "--model",
        dest="spacy_model",
        default="en_core_web_sm",
        help="spaCy model to use (default: en_core_web_sm).",
    )

    # export-roofers: create a roofer-facing CSV.
    roofers_parser = subparsers.add_parser(
        "export-roofers",
        help=(
            "Generate a slim, roofer-facing CSV from warranty_leads_nlp.csv "
            "(warranty_leads_for_roofers.csv)."
        ),
    )
    roofers_parser.add_argument(
        "--input",
        dest="input_csv",
        default="warranty_leads_nlp.csv",
        help="Internal NLP-enriched CSV to use (default: warranty_leads_nlp.csv).",
    )
    roofers_parser.add_argument(
        "--output",
        dest="output_csv",
        default="warranty_leads_for_roofers.csv",
        help="Output roofer-facing CSV path (default: warranty_leads_for_roofers.csv).",
    )

    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return

    if args.command == "build-base":
        run_leads_step(args.db_path)
    elif args.command == "export-owners-for-clay":
        run_export_owners_for_clay_step(args.db_path, output_csv=args.owners_output)
    elif args.command == "merge-clay":
        run_clay_merge_step(
            db_path=args.db_path,
            clay_csv_path=args.clay_csv_path,
            output_table=args.output_table,
            output_csv=args.output_csv,
        )
    elif args.command == "merge-ocpa":
        run_ocpa_merge_step(
            db_path=args.db_path,
            input_table=args.input_table,
            output_table=args.output_table,
            output_csv=args.output_csv,
        )
    elif args.command == "nlp":
        run_spacy_step(args.db_path, spacy_model=args.spacy_model)
    elif args.command == "export-roofers":
        run_roofer_export_step(
            input_csv=args.input_csv,
            output_csv=args.output_csv,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
