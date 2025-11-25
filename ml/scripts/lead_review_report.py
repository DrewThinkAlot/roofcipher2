"""
ml/scripts/lead_review_report.py

Summarize LLM data-quality triage signals alongside Dallas ML leads.

Inputs (DuckDB tables, best-effort):
- warranty_leads_dallas_ml_enriched (from ml/enrich_dallas_leads.py)
- permits_dallas_scored_triaged (from ml/scripts/llm_data_quality_triage.py)

Outputs:
- CSV: data/lead_review_report.csv
- Console summary of how many leads are flagged for review.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from ml.common import DEFAULT_DB_PATH, ensure_dir, table_exists


def build_report(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Join leads with triage info at the property_id level."""
    if not table_exists(con, "warranty_leads_dallas_ml_enriched"):
        return pd.DataFrame()
    if not table_exists(con, "permits_dallas_scored_triaged"):
        # Leads exist but no triage info yet.
        leads = con.execute("SELECT * FROM warranty_leads_dallas_ml_enriched").fetchdf()
        leads["needs_review"] = False
        leads["needs_review_reason"] = ""
        leads["llm_triage_confidence_max"] = 0.0
        return leads

    query = """
        WITH triage_by_property AS (
            SELECT
                property_id,
                /* any permit with needs_review=true flags the property */
                MAX(CASE WHEN needs_review THEN 1 ELSE 0 END) AS needs_review_flag,
                /* pick the reason from the highest-confidence row */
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
            l.*,
            COALESCE(t.needs_review_flag, 0)::BOOLEAN AS needs_review,
            COALESCE(t.best_reason, '') AS needs_review_reason,
            COALESCE(t.llm_triage_confidence_max, 0.0) AS llm_triage_confidence_max
        FROM warranty_leads_dallas_ml_enriched l
        LEFT JOIN triage_by_property t
        ON l.property_id = t.property_id
    """
    return con.execute(query).fetchdf()


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize LLM triage signals for Dallas ML leads.")
    parser.add_argument(
        "--db",
        dest="db_path",
        default=DEFAULT_DB_PATH,
        help="Path to DuckDB file (default: warranty.duckdb).",
    )
    parser.add_argument(
        "--output",
        dest="output_csv",
        default=Path("data") / "lead_review_report.csv",
        help="Where to write the lead review CSV.",
    )
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    report = build_report(con)
    con.close()

    if report.empty:
        print(
            "No report produced; expected DuckDB table warranty_leads_dallas_ml_enriched "
            "and optionally permits_dallas_scored_triaged."
        )
        return

    num_leads = len(report)
    num_flagged = int(report["needs_review"].sum())
    print(f"Total leads: {num_leads}, leads flagged for review: {num_flagged}")

    output_csv = Path(args.output_csv)
    ensure_dir(output_csv.parent)
    report.to_csv(output_csv, index=False)
    print(f"Wrote lead review report to {output_csv}")


if __name__ == "__main__":
    main()

