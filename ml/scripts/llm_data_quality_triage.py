"""
ml/scripts/llm_data_quality_triage.py

Use an LLM to triage Dallas permit data quality issues and richer semantics.

Two main capabilities:
- Data quality triage: flag rows with suspicious address/city/zip or
  obviously non-roof descriptions and write a `needs_review_reason` column.
- Text semantics: get an LLM opinion on whether a permit is roof-related
  and which project topic label applies, and write helper columns that
  downstream scripts can optionally use.

This script is intentionally optional: if no LLM is configured, it will
log and exit without modifying any tables.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any, Dict

import duckdb
import pandas as pd

from ml.common import DEFAULT_DB_PATH, normalize_address, write_dataframe
from ml.llm_utils import LLMNotConfiguredError, call_json_llm, is_configured, summarize_exception


def build_triage_payload(row: pd.Series) -> str:
    """Construct a compact JSON-like payload string for the LLM."""
    data = {
        "permit_number": str(row.get("permit_number", "")),
        "issued_date": str(row.get("issued_date", "")),
        "work_description": str(row.get("work_description", "")),
        "contractor_name": str(row.get("contractor_name", "")),
        "permit_type": str(row.get("permit_type", "")),
        "roof_probability": float(row.get("roof_probability", 0.0) or 0.0),
        "is_roof_model": int(row.get("is_roof_model", 0) or 0),
        "address_original": str(row.get("address", "")),
        "address_normalized": normalize_address(str(row.get("address", ""))),
        "city": str(row.get("city", "")),
        "zip": str(row.get("zip", "")),
    }
    return (
        "Here is a Dallas building permit row as JSON.\n\n"
        "Row:\n"
        + pd.Series(data).to_json()
        + "\n\n"
        "You are a data quality assistant for lead generation.\n"
        "Return a JSON object with:\n"
        '{\n'
        '  "needs_review": true or false,\n'
        '  "reason": short string explaining why (empty if no review),\n'
        '  "roof_semantic_label": short string like "roof", "not roof", "maybe roof",\n'
        '  "project_topic_label": very short category like "roof / envelope",\n'
        '  "confidence": number 0-1 for your overall confidence\n'
        "}\n"
        "Be conservative: only set needs_review=true when there is a clear issue such as:\n"
        "- address obviously malformed or placeholder,\n"
        "- city/zip inconsistent for Dallas,\n"
        "- description clearly non-roof but roof_probability is high.\n"
    )


def triage_dataframe(df: pd.DataFrame, max_rows: int | None = None) -> pd.DataFrame:
    """Apply LLM triage row-by-row and return a copy with new columns."""
    if max_rows is not None and len(df) > max_rows:
        df = df.head(max_rows).copy()
    else:
        df = df.copy()

    needs_review: list[bool] = []
    reasons: list[str] = []
    roof_labels: list[str] = []
    topic_labels: list[str] = []
    confidences: list[float] = []

    system_prompt = (
        "You are an assistant helping to clean Dallas building permit data for a roof "
        "lead-generation model. Focus on obvious issues and keep outputs concise."
    )

    for _, row in df.iterrows():
        user_prompt = build_triage_payload(row)
        try:
            resp: Dict[str, Any] = call_json_llm(system_prompt, user_prompt)
        except Exception as exc:
            # Fail-soft: mark no-review and log the issue.
            logging.warning("LLM triage failed for permit %s: %s", row.get("permit_number"), summarize_exception(exc))
            needs_review.append(False)
            reasons.append("")
            roof_labels.append("")
            topic_labels.append("")
            confidences.append(0.0)
            continue

        needs_review.append(bool(resp.get("needs_review", False)))
        reasons.append(str(resp.get("reason", "")))
        roof_labels.append(str(resp.get("roof_semantic_label", "")))
        topic_labels.append(str(resp.get("project_topic_label", "")))
        confidences.append(float(resp.get("confidence", 0.0) or 0.0))

    df["needs_review"] = needs_review
    df["needs_review_reason"] = reasons
    df["roof_label_llm"] = roof_labels
    df["project_topic_llm"] = topic_labels
    df["llm_triage_confidence"] = confidences
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="LLM-based data quality triage for Dallas permits.")
    parser.add_argument(
        "--db",
        dest="db_path",
        default=DEFAULT_DB_PATH,
        help="Path to DuckDB file (default: warranty.duckdb).",
    )
    parser.add_argument(
        "--source-table",
        dest="source_table",
        default="permits_dallas_scored",
        help="Source DuckDB table to triage (default: permits_dallas_scored).",
    )
    parser.add_argument(
        "--output-table",
        dest="output_table",
        default="permits_dallas_scored_triaged",
        help="Output DuckDB table name (default: permits_dallas_scored_triaged).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on number of rows to triage (for experimentation).",
    )
    args = parser.parse_args()

    if not is_configured():
        logging.error(
            "LLM is not configured (missing OPENAI_API_KEY). "
            "Set it to enable LLM triage."
        )
        raise LLMNotConfiguredError("LLM not configured.")

    con = duckdb.connect(args.db_path)
    try:
        df = con.execute(f"SELECT * FROM {args.source_table}").fetchdf()
    except Exception as exc:
        con.close()
        logging.error("Failed to load source table %s: %s", args.source_table, summarize_exception(exc))
        return

    if df.empty:
        logging.warning("Source table %s is empty; nothing to triage.", args.source_table)
        con.close()
        return

    logging.info("Loaded %s rows from %s", len(df), args.source_table)
    triaged = triage_dataframe(df, max_rows=args.max_rows)
    write_dataframe(con, triaged, args.output_table)
    con.close()
    logging.info("Wrote triaged permits with LLM annotations to table %s", args.output_table)


if __name__ == "__main__":
    main()

