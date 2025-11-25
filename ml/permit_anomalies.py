"""
ml/permit_anomalies.py

Flag unusual Dallas permits using a simple IsolationForest anomaly detector.

Inputs:
- DuckDB table: permits_dallas_scored (preferred) or permits_dallas_labeled.

Outputs:
- DuckDB table: permits_anomalies (anomaly_score per permit)
- CSV: data/permits_anomalies.csv (optional)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from ml.common import DEFAULT_DB_PATH, ensure_dir, write_dataframe


def load_permits(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if "permits_dallas_scored" in tables:
        return con.execute("SELECT * FROM permits_dallas_scored").fetchdf()
    if "permits_dallas_labeled" in tables:
        return con.execute("SELECT * FROM permits_dallas_labeled").fetchdf()
    return pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="Anomaly detection for Dallas permits.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument("--contamination", type=float, default=0.02, help="IsolationForest contamination fraction.")
    parser.add_argument("--write-csv", action="store_true", help="Also write data/permits_anomalies.csv.")
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    permits = load_permits(con)
    if permits.empty:
        print("No permit data available for anomaly detection.")
        return

    val_series = permits["valuation"] if "valuation" in permits.columns else pd.Series(0, index=permits.index)
    sf_series = permits["square_feet"] if "square_feet" in permits.columns else pd.Series(1, index=permits.index)
    permits["valuation_per_sqft"] = val_series / sf_series.replace(0, 1)

    feature_cols = ["valuation", "square_feet", "valuation_per_sqft", "roof_probability"]
    available = [col for col in feature_cols if col in permits.columns]
    features = permits[available] if available else permits[["valuation"]]
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(features)

    iso = IsolationForest(random_state=42, contamination=args.contamination)
    iso.fit(X)
    scores = -iso.score_samples(X)

    result = permits[["permit_number"]].copy()
    for col in ["valuation", "square_feet", "roof_probability"]:
        result[col] = permits.get(col)
    result["valuation_per_sqft"] = permits["valuation_per_sqft"]
    result["anomaly_score"] = scores
    result = result.sort_values("anomaly_score", ascending=False)

    write_dataframe(con, result, "permits_anomalies")
    con.close()
    print(f"Wrote {len(result)} anomaly-scored permits to DuckDB table permits_anomalies.")

    if args.write_csv:
        output_csv = Path("data") / "permits_anomalies.csv"
        ensure_dir(output_csv.parent)
        result.to_csv(output_csv, index=False)
        print(f"Also wrote {output_csv}")


if __name__ == "__main__":
    main()
