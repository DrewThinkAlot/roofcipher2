"""
ml/enrich_dallas_leads.py

Post-process Dallas ML leads to backfill address fields from a
manual/property-level enrichment CSV keyed by property_id.

Typical use:
- Generate base leads:
    python -m ml.build_dallas_leads --db warranty.duckdb
- Prepare a CSV like data/manual_property_enrichment.csv with:
    property_id,address,city,state,zip
- Merge and write an enriched leads CSV:
    python -m ml.enrich_dallas_leads --db warranty.duckdb
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from ml.common import ensure_dir, write_dataframe, connect_duckdb, table_exists
from ml.config import DEFAULT_DB_PATH


def backfill_columns(leads: pd.DataFrame, enrich: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Backfill selected columns in leads from *_enrich columns."""
    merged = leads.merge(enrich, on="property_id", how="left", suffixes=("", "_enrich"))

    for col in columns:
        enrich_col = f"{col}_enrich"
        if enrich_col not in merged.columns:
            continue
        if col not in merged.columns:
            merged[col] = pd.NA
        base = merged[col]
        missing = (
            base.isna()
            | (base.astype(str).str.strip() == "")
            | (base.astype(str).str.lower() == "nan")
        )
        merged.loc[missing, col] = merged.loc[missing, enrich_col]
        merged = merged.drop(columns=[enrich_col])

    return merged


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Enrich Dallas ML leads with manual property-level data.")
    parser.add_argument(
        "--db",
        dest="db_path",
        default=DEFAULT_DB_PATH,
        help="DuckDB path (default: warranty.duckdb).",
    )
    parser.add_argument(
        "--leads-csv",
        dest="leads_csv",
        default=Path("warranty_leads_dallas_ml.csv"),
        help="Input Dallas ML leads CSV path.",
    )
    parser.add_argument(
        "--enrichment-csv",
        dest="enrichment_csv",
        default=Path("data") / "manual_property_enrichment.csv",
        help="Manual property enrichment CSV (must contain property_id).",
    )
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default=Path("warranty_leads_dallas_ml_enriched.csv"),
        help="Where to write the enriched Dallas ML leads CSV.",
    )
    args = parser.parse_args()

    leads_path = Path(args.leads_csv)
    enrich_path = Path(args.enrichment_csv)

    if not leads_path.exists():
        logging.error("Leads CSV %s does not exist; run ml.build_dallas_leads first.", leads_path)
        return
    if not enrich_path.exists():
        logging.error("Enrichment CSV %s does not exist; create it with property_id,address,city,state,zip.", enrich_path)
        return

    leads = pd.read_csv(leads_path, dtype={"property_id": "string"})
    if "property_id" not in leads.columns:
        logging.error("Leads CSV is missing property_id; cannot join.")
        return

    enrich = pd.read_csv(enrich_path, dtype={"property_id": "string"})
    if "property_id" not in enrich.columns:
        logging.error("Enrichment CSV is missing property_id; cannot join.")
        return

    logging.info("Loaded %s leads and %s enrichment rows.", len(leads), len(enrich))

    enriched = backfill_columns(leads, enrich, ["address", "city", "state", "zip"])

    # Best-effort join with LLM triage signals at the property_id level so
    # downstream consumers can see review flags directly on the leads.
    try:
        con_triage = connect_duckdb(args.db_path)
    except Exception:
        con_triage = None

    if con_triage is not None:
        try:
            if table_exists(con_triage, "permits_dallas_scored_triaged") and "property_id" in enriched.columns:
                triaged = con_triage.execute(
                    """
                    WITH triage_by_property AS (
                        SELECT
                            property_id,
                            MAX(CASE WHEN needs_review THEN 1 ELSE 0 END) AS needs_review_flag,
                            ANY_VALUE(needs_review_reason) FILTER (
                                WHERE llm_triage_confidence = (
                                    SELECT MAX(t2.llm_triage_confidence)
                                    FROM permits_dallas_scored_triaged t2
                                    WHERE t2.property_id = permits_dallas_scored_triaged.property_id
                                )
                            ) AS best_reason,
                            MAX(llm_triage_confidence) AS llm_triage_confidence_max
                        FROM permits_dallas_scored_triaged
                        GROUP BY property_id
                    )
                    SELECT
                        property_id,
                        needs_review_flag::BOOLEAN AS needs_review,
                        COALESCE(best_reason, '') AS needs_review_reason,
                        COALESCE(llm_triage_confidence_max, 0.0) AS llm_triage_confidence_max
                    FROM triage_by_property
                    """
                ).fetchdf()
                if not triaged.empty:
                    enriched = enriched.merge(triaged, on="property_id", how="left")
        finally:
            con_triage.close()

    output_csv = Path(args.output_csv)
    ensure_dir(output_csv.parent)
    enriched.to_csv(output_csv, index=False)
    logging.info("Wrote enriched leads CSV to %s", output_csv)

    # Optionally also mirror to DuckDB for downstream use.
    try:
        con = connect_duckdb(args.db_path)
    except Exception:
        logging.warning("Could not open DuckDB at %s; skipping table write.", args.db_path)
        return

    write_dataframe(con, enriched, "warranty_leads_dallas_ml_enriched")
    con.close()
    logging.info("Saved enriched leads to DuckDB table warranty_leads_dallas_ml_enriched.")


if __name__ == "__main__":
    main()
