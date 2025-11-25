"""
ml/score_roofs_2011_2013.py

Use the trained roof classifier to backfill roof probabilities on
2011-2013 Dallas permits.

Inputs:
- models/roof_classifier.joblib (from ml/train_roof_model.py)
- Dallas permits in DuckDB (permits_dallas_all or similar), or fetched
  from Socrata when --refresh is set.

Outputs:
- DuckDB table: permits_dallas_scored
- CSV (optional): data/dallas_permits_scored.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import joblib
import pandas as pd

from ml.common import DEFAULT_DB_PATH, ensure_dir, load_dallas_permits, write_dataframe
from ml.features import prepare_roof_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Dallas permits (2011-2013) with the roof classifier.")
    parser.add_argument(
        "--db",
        dest="db_path",
        default=DEFAULT_DB_PATH,
        help="Path to DuckDB file containing permits_dallas_all.",
    )
    parser.add_argument(
        "--model-path",
        dest="model_path",
        default=Path("models") / "roof_classifier.joblib",
        help="Path to trained model joblib.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Probability threshold for is_roof_model (default: 0.7).",
    )
    parser.add_argument("--refresh", action="store_true", help="Refresh Dallas permits from Socrata before scoring.")
    parser.add_argument(
        "--limit-per-dataset",
        type=int,
        default=None,
        help="Optional row cap per Socrata dataset when refreshing.",
    )
    parser.add_argument(
        "--write-csv",
        action="store_true",
        help="Also write data/dallas_permits_scored.csv for inspection.",
    )
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        print(f"Model not found at {args.model_path}. Train it first with ml/train_roof_model.py.")
        return

    model = joblib.load(args.model_path)

    permits_df, source = load_dallas_permits(
        db_path=args.db_path,
        min_year=2011,
        max_year=2013,
        refresh_from_socrata=args.refresh,
        limit_per_dataset=args.limit_per_dataset,
    )
    if permits_df.empty:
        print("No Dallas permits available to score.")
        return

    features = prepare_roof_features(permits_df)
    probabilities = model.predict_proba(features)[:, 1]
    scored = permits_df.copy()
    scored["roof_probability"] = probabilities
    scored["is_roof_model"] = (scored["roof_probability"] >= args.threshold).astype(int)

    con = duckdb.connect(args.db_path)
    write_dataframe(con, scored, "permits_dallas_scored")
    con.close()
    print(f"Wrote {len(scored)} scored permits to DuckDB table permits_dallas_scored (source: {source or 'Socrata'}).")

    if args.write_csv:
        output_csv = Path("data") / "dallas_permits_scored.csv"
        ensure_dir(output_csv.parent)
        scored.to_csv(output_csv, index=False)
        print(f"Also wrote {output_csv}")


if __name__ == "__main__":
    main()
