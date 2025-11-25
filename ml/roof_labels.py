"""
ml/roof_labels.py

Build a labeled Dallas permit dataset with heuristic roof vs non-roof flags.

Inputs:
- Dallas permits loaded from DuckDB (permits_dallas_all or similar).
- Optional refresh from Socrata when no permit table exists locally.

Outputs:
- DuckDB table: permits_dallas_labeled
- CSV: data/dallas_permits_labeled.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Tuple

import duckdb
import pandas as pd

from ml.common import (
    DEFAULT_DB_PATH,
    NON_ROOF_KEYWORDS,
    ROOF_NEGATIVE_PATTERNS,
    ROOF_TEXT_PATTERNS,
    ensure_dir,
    load_dallas_permits,
    write_dataframe,
)


POS_RE = re.compile("|".join(ROOF_TEXT_PATTERNS), flags=re.IGNORECASE)
NEG_RE = re.compile("|".join(ROOF_NEGATIVE_PATTERNS), flags=re.IGNORECASE)
NEGATIVE_KEYWORDS = [kw.lower() for kw in NON_ROOF_KEYWORDS]


def label_row(row: pd.Series) -> Tuple[int, str]:
    """
    Apply heuristics:
    - Contractor name contains roof* => roof.
    - Description matches positive patterns and not negative => roof.
    - Clear negative trade keywords => non-roof.
    - Otherwise non-roof.
    """
    desc = str(row.get("work_description") or "")
    contractor = str(row.get("contractor_name") or "")
    desc_lower = desc.lower()
    contractor_lower = contractor.lower()

    if any(tok in contractor_lower for tok in ("roof", "roofing", "roofer", "roofers")):
        return 1, "contractor_roof"

    if NEG_RE.search(desc):
        return 0, "negative_pattern"

    if POS_RE.search(desc):
        return 1, "text_positive"

    if any(kw in desc_lower for kw in NEGATIVE_KEYWORDS):
        return 0, "other_trade"

    return 0, "default_non_roof"


def main() -> None:
    parser = argparse.ArgumentParser(description="Label Dallas permits with heuristic roof flags.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument(
        "--min-year",
        type=int,
        default=2018,
        help="Lower bound for permits pulled into the labeled set (default: 2018).",
    )
    parser.add_argument(
        "--max-year",
        type=int,
        default=None,
        help="Upper bound for permits pulled into the labeled set (default: none).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force a Socrata refresh into permits_dallas_all before labeling.",
    )
    parser.add_argument(
        "--limit-per-dataset",
        type=int,
        default=None,
        help="Optional row cap per Socrata dataset when refreshing (for quick tests).",
    )
    args = parser.parse_args()

    permits_df, source = load_dallas_permits(
        db_path=args.db_path,
        min_year=args.min_year,
        max_year=args.max_year,
        refresh_from_socrata=args.refresh,
        limit_per_dataset=args.limit_per_dataset,
    )
    if permits_df.empty:
        msg = "No Dallas permits found."
        if source:
            msg += f" Source table checked: {source}."
        print(msg)
        return

    # Safety: ensure issue_year exists for downstream filtering.
    if "issue_year" not in permits_df.columns:
        permits_df["issue_year"] = pd.to_datetime(permits_df.get("issued_date"), errors="coerce").dt.year

    labels, reasons = zip(*permits_df.apply(label_row, axis=1))
    labeled = permits_df.copy()
    labeled["is_roof"] = labels
    labeled["label_reason"] = reasons

    output_csv = Path("data") / "dallas_permits_labeled.csv"
    ensure_dir(output_csv.parent)
    labeled.to_csv(output_csv, index=False)
    print(f"Wrote labeled permits to {output_csv} ({len(labeled)} rows, source table: {source or 'Socrata'})")

    con = duckdb.connect(args.db_path)
    write_dataframe(con, labeled, "permits_dallas_labeled")
    con.close()
    print("Saved labeled permits to DuckDB table permits_dallas_labeled.")


if __name__ == "__main__":
    main()
