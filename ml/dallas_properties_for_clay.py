"""
ml/dallas_properties_for_clay.py

Export Dallas properties and roof analytics for external enrichment tools
like Clay. This mirrors the Orlando owners_for_clay step but works off
properties rather than owners, since Dallas permit data does not provide
rich owner fields out of the box.

Inputs:
- DuckDB table: properties_roof_risk

Outputs:
- CSV: dallas_properties_for_clay.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from ml.common import DEFAULT_DB_PATH, ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Dallas properties for Clay-style enrichment.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument(
        "--output",
        dest="output_csv",
        default=Path("dallas_properties_for_clay.csv"),
        help="Output CSV path (default: dallas_properties_for_clay.csv).",
    )
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if "properties_roof_risk" not in tables:
        print("properties_roof_risk not found; run ml/property_roof_risk.py first.")
        return

    props = con.execute("SELECT * FROM properties_roof_risk").fetchdf()
    con.close()
    if props.empty:
        print("properties_roof_risk is empty; nothing to export.")
        return

    # Slim export focused on identifiers + roof analytics.
    export_cols = [
        "property_id",
        "address",
        "normalized_address",
        "zip",
        "city",
        "roof_age",
        "roof_risk_score",
        "roof_risk_next3yr",
        "expected_roof_job_value",
        "num_roof_permits",
        "num_non_roof_permits",
    ]
    available = [c for c in export_cols if c in props.columns]
    out = props[available].copy()

    output_csv = Path(args.output_csv)
    ensure_dir(output_csv.parent)
    out.to_csv(output_csv, index=False)
    print(f"Wrote {len(out)} Dallas properties to {output_csv}")


if __name__ == "__main__":
    main()

