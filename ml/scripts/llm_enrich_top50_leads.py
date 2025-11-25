"""
ml/scripts/llm_enrich_top50_leads.py

Lightweight LLM enrichment for a small set of Dallas leads
without running the full permit-level triage pipeline.

Reads a top-50 (or similar) Dallas ML leads CSV and adds:
- needs_review: bool
- needs_review_reason: short explanation
- outreach_priority: 1-5 score where 5 is highest
- outreach_angle: short suggestion on how to frame outreach

Outputs a new CSV alongside the input with `_llm` suffix.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from ml.llm_utils import LLMNotConfiguredError, call_json_llm, is_configured, summarize_exception


SYSTEM_PROMPT = (
    "You are a sales strategist helping a commercial roofing company "
    "prioritize and message outreach to property decision makers.\n"
    "You receive one lead at a time with numeric scores and a short summary."
)


def _build_payload_from_row(row: pd.Series) -> Dict[str, Any]:
    """Construct a JSON-serializable payload describing a single lead."""
    return {
        "property_id": str(row.get("property_id", "")),
        "address": str(row.get("address", "")),
        "city": str(row.get("city", "")),
        "state": str(row.get("state", "")),
        "zip": str(row.get("zip", "")),
        "roof_age": float(row.get("roof_age") or 0.0),
        "roof_risk_score": float(row.get("roof_risk_score") or 0.0),
        "roof_probability_max": float(row.get("roof_probability_max") or 0.0),
        "expected_roof_job_value": float(row.get("expected_roof_job_value") or 0.0),
        "lead_score_ml": float(row.get("lead_score_dallas_ml") or 0.0),
        "lead_score_combined": float(row.get("lead_score") or 0.0),
        "lead_summary": str(row.get("lead_summary", "")),
        "status": str(row.get("status", "")),
    }


def build_batch_prompt(batch_rows: list[pd.Series]) -> str:
    """
    Build a prompt for a batch of leads.

    The LLM is asked to return a JSON array with one object per input
    lead, in the same order.
    """
    leads_payload = [_build_payload_from_row(row) for row in batch_rows]
    payload: Dict[str, Any] = {"leads": leads_payload}
    return (
        "Here is a JSON payload with multiple Dallas roof leads under the key "
        '"leads". Each element in `leads` is one lead:\n\n'
        + pd.Series(payload).to_json()
        + "\n\n"
        "Return a JSON object with a single key `results` whose value is a "
        "JSON array with exactly one object per input lead, in the same order "
        "as provided. Each object in `results` must have exactly these keys:\n"
        '{\n'
        '  "needs_review": true or false,\n'
        '  "needs_review_reason": short string (empty if no review),\n'
        '  "outreach_priority": integer 1-5 where 5 is best,\n'
        '  "outreach_angle": very short phrase on how to frame outreach\n'
        "}\n"
        "Only flag needs_review=true if something looks off or ambiguous "
        "(e.g., unusually low roof age, contradictory scores, strange status).\n"
    )


def enrich_leads(df: pd.DataFrame, batch_size: int = 5) -> pd.DataFrame:
    """
    Apply LLM enrichment for a small set of leads using batched calls.

    Instead of one LLM call per lead, we send small batches (default 5)
    to reduce per-request overhead and speed up processing.
    """
    df = df.copy()
    n = len(df)
    needs_review: list[bool] = [False] * n
    reasons: list[str] = [""] * n
    priorities: list[int] = [3] * n
    angles: list[str] = [""] * n

    indices = list(range(n))
    for start in range(0, n, batch_size):
        batch_indices = indices[start : start + batch_size]
        batch_rows = [df.iloc[i] for i in batch_indices]
        user_prompt = build_batch_prompt(batch_rows)
        try:
            result = call_json_llm(SYSTEM_PROMPT, user_prompt)
        except LLMNotConfiguredError:
            # Re-raise to stop the whole run if config is missing.
            raise
        except Exception as exc:
            logging.warning(
                "LLM error for batch starting at row %d: %s",
                start,
                summarize_exception(exc),
            )
            result = []

        # Expect a JSON object with a `results` array per instructions.
        if not isinstance(result, dict):
            logging.warning(
                "Unexpected LLM batch result type %r, expected dict; treating "
                "as empty results.",
                type(result),
            )
            batch_results: list[Dict[str, Any]] = []
        else:
            raw_results = result.get("results", [])
            if not isinstance(raw_results, list):
                logging.warning(
                    "Unexpected `results` type %r inside LLM response; "
                    "treating as empty results.",
                    type(raw_results),
                )
                batch_results = []
            else:
                batch_results = list(raw_results)

        if len(batch_results) != len(batch_indices):
            logging.warning(
                "LLM batch size mismatch: expected %d, got %d.",
                len(batch_indices),
                len(batch_results),
            )
            if len(batch_results) < len(batch_indices):
                batch_results.extend({} for _ in range(len(batch_indices) - len(batch_results)))
            else:
                batch_results = batch_results[: len(batch_indices)]

        for pos, idx in enumerate(batch_indices):
            row_result = batch_results[pos] or {}
            needs_review[idx] = bool(row_result.get("needs_review", False))
            reasons[idx] = str(row_result.get("needs_review_reason", ""))
            try:
                prio = int(row_result.get("outreach_priority", 3))
            except Exception:
                prio = 3
            priorities[idx] = max(1, min(5, prio))
            angles[idx] = str(row_result.get("outreach_angle", ""))

    df["needs_review_llm"] = needs_review
    df["needs_review_reason_llm"] = reasons
    df["outreach_priority_llm"] = priorities
    df["outreach_angle_llm"] = angles
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="LLM-enrich a small set of Dallas ML leads (e.g., top 50).")
    parser.add_argument(
        "--input-csv",
        dest="input_csv",
        default=Path("warranty_leads_dallas_top50_best.csv"),
        help="Path to the input leads CSV (default: warranty_leads_dallas_top50_best.csv).",
    )
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default=Path("warranty_leads_dallas_top50_best_llm.csv"),
        help="Where to write the LLM-enriched leads CSV (default: warranty_leads_dallas_top50_best_llm.csv).",
    )
    parser.add_argument(
        "--batch-size",
        dest="batch_size",
        type=int,
        default=5,
        help="Number of leads to send per LLM call (default: 5).",
    )
    args = parser.parse_args()

    if not is_configured():
        logging.error("LLM is not configured (missing OPENAI_API_KEY). Set it to enable LLM lead enrichment.")
        raise SystemExit(1)

    input_path = Path(args.input_csv)
    if not input_path.exists():
        logging.error("Input CSV %s does not exist.", input_path)
        raise SystemExit(1)

    df = pd.read_csv(input_path)
    logging.info("Loaded %d leads from %s.", len(df), input_path)

    enriched = enrich_leads(df, batch_size=args.batch_size)

    output_path = Path(args.output_csv)
    enriched.to_csv(output_path, index=False)
    logging.info("Wrote LLM-enriched leads to %s.", output_path)


if __name__ == "__main__":
    main()
