"""
select_top_roofer_leads.py

Utility to carve out a "product slice" of the Orlando warranty leads
for marketing / demo purposes.

It reads the roofer-facing export from ``prepare_roofer_export.py``
(``warranty_leads_for_roofers.csv``), ranks leads using a simple
heuristic, and writes a smaller CSV with the top N leads. You can use
that product CSV to:

- Publish a stable "50 or 70 best leads" file for buyers.
- Feed a Supabase table that powers the Lovable marketing site samples.

Example:

    python select_top_roofer_leads.py \\
        --input warranty_leads_for_roofers.csv \\
        --output warranty_leads_product_top50.csv \\
        --top-n 50
"""

from __future__ import annotations

import argparse
from typing import Optional

import pandas as pd


def score_row(row: pd.Series) -> float:
    """
    Compute a sort key for a lead.

    Heuristic (higher is better):
    - Higher lead_score first.
    - Then HIGH > MEDIUM > LOW urgency.
    - Then larger roof_age (older roofs more urgent).
    - Then larger job_size bucket.
    """
    lead_score = float(row.get("lead_score", 0) or 0)

    urgency = (row.get("urgency") or "").upper()
    urgency_map = {"HIGH": 2, "MEDIUM": 1, "LOW": 0}
    urgency_score = urgency_map.get(urgency, 0)

    try:
        roof_age = float(row.get("roof_age", 0) or 0)
    except (TypeError, ValueError):
        roof_age = 0.0

    job_size = (row.get("job_size") or "").upper()
    size_map = {"LARGE": 2, "MEDIUM": 1, "SMALL": 0}
    job_score = size_map.get(job_size, 0)

    # Weighted sum: tweak weights as needed.
    return lead_score * 10 + urgency_score * 3 + roof_age + job_score


def build_product_slice(
    input_csv: str,
    output_csv: str,
    top_n: int = 50,
) -> None:
    """
    Load the roofer export, rank leads, and write the top N to output_csv.
    """
    df = pd.read_csv(input_csv)

    if df.empty:
        raise SystemExit(f"No rows found in {input_csv}")

    df = df.copy()
    df["__product_score"] = df.apply(score_row, axis=1)
    df_sorted = df.sort_values("__product_score", ascending=False)

    product_df = df_sorted.head(top_n).drop(columns=["__product_score"])

    product_df.to_csv(output_csv, index=False)
    print(
        f"Saved product slice with top {len(product_df)} leads "
        f"to {output_csv}"
    )


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select a top-N product slice from warranty_leads_for_roofers.csv "
            "for use in marketing/demo exports."
        )
    )
    parser.add_argument(
        "--input",
        dest="input_csv",
        default="warranty_leads_for_roofers.csv",
        help="Path to roofer-facing CSV (default: warranty_leads_for_roofers.csv).",
    )
    parser.add_argument(
        "--output",
        dest="output_csv",
        default="warranty_leads_product_top50.csv",
        help="Output path for product slice CSV (default: warranty_leads_product_top50.csv).",
    )
    parser.add_argument(
        "--top-n",
        dest="top_n",
        type=int,
        default=50,
        help="Number of top leads to keep (default: 50).",
    )

    args = parser.parse_args(argv)
    build_product_slice(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        top_n=args.top_n,
    )


if __name__ == "__main__":
    main()

