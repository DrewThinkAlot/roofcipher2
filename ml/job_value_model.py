"""
ml/job_value_model.py

Train a regression model to estimate roof job valuation and score properties.

Inputs:
- DuckDB tables: permits_dallas_scored (training data) and properties_roof_risk (scoring).

Outputs:
- models/job_value_model.joblib
- DuckDB table properties_roof_risk updated with expected_roof_job_value
- CSV (optional): data/properties_roof_risk_with_value.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml.common import ensure_dir, write_dataframe
from ml.config import DEFAULT_DB_PATH, JOB_VALUE_DEFAULTS
from ml.features import TEXT_COMBINED_COL, build_text_combined


DCAD_ENRICH_COLS = [
    "dcad_account_num",
    "dcad_appraisal_year",
    "dcad_total_value",
    "dcad_land_value",
    "dcad_improvement_value",
    "dcad_owner_name",
    "situs_address",
    "situs_city",
    "situs_zip",
    "bldg_id",
    "unit_id",
]


def heuristic_value(props: pd.DataFrame) -> pd.DataFrame:
    """Fallback valuation when training data and DCAD are unavailable."""
    data = props.copy()
    sqft = pd.to_numeric(data.get("avg_sqft_roof", data.get("building_sqft", pd.NA)), errors="coerce")
    data["expected_roof_job_value"] = sqft.fillna(0) * 25
    data.loc[data["expected_roof_job_value"] <= 0, "expected_roof_job_value"] = 150000
    return data


def load_training_permits(con: duckdb.DuckDBPyConnection, roof_threshold: float) -> pd.DataFrame:
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    source = "permits_dallas_scored" if "permits_dallas_scored" in tables else None
    if source is None:
        return pd.DataFrame()
    df = con.execute(f"SELECT * FROM {source}").fetchdf()
    df = df[
        (df.get("is_roof_model", 0) == 1)
        | (df.get("is_roof", 0) == 1)
        | (df.get("roof_probability", 0) >= roof_threshold)
    ]
    df = df[pd.notna(df.get("valuation")) & (pd.to_numeric(df.get("valuation"), errors="coerce") > 0)]
    return df


def build_regression_pipeline(max_features: int = 3000) -> Pipeline:
    text_transformer = TfidfVectorizer(max_features=max_features, stop_words="english")
    categorical_cols = ["permit_type", "work_class", "topic_id"]
    numeric_cols = ["square_feet", "roof_probability", "issue_year"]

    preprocess = ColumnTransformer(
        transformers=[
            ("text", text_transformer, TEXT_COMBINED_COL),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols),
        ]
    )

    model = GradientBoostingRegressor(random_state=42)
    return Pipeline([("preprocess", preprocess), ("model", model)])


def prepare_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data[TEXT_COMBINED_COL] = build_text_combined(data)
    data["permit_type"] = data.get("permit_type", "").fillna("").astype(str)
    data["work_class"] = data.get("work_class", "").fillna("").astype(str)
    data["topic_id"] = data.get("topic_id", -1).fillna(-1).astype(int)
    data["square_feet"] = pd.to_numeric(data.get("square_feet", pd.NA), errors="coerce")
    data["roof_probability"] = pd.to_numeric(data.get("roof_probability", pd.NA), errors="coerce")
    data["issue_year"] = pd.to_numeric(data.get("issue_year", pd.NA), errors="coerce")
    return data


def score_properties(model: Pipeline, props: pd.DataFrame) -> pd.DataFrame:
    data = props.copy()
    data[TEXT_COMBINED_COL] = data.get("normalized_address", "").fillna("").astype(str)
    data["permit_type"] = data.get("last_permit_type", "").fillna("").astype(str)
    data["work_class"] = data.get("last_work_class", "").fillna("").astype(str)
    data["topic_id"] = data.get("topic_id_last", -1).fillna(-1).astype(int)
    data["square_feet"] = pd.to_numeric(
        data.get("avg_sqft_roof", data.get("building_sqft", pd.NA)), errors="coerce"
    )
    data["roof_probability"] = pd.to_numeric(data.get("roof_probability_max", pd.NA), errors="coerce")
    data["issue_year"] = pd.to_numeric(data.get("last_roof_year", pd.NA), errors="coerce")

    preds = model.predict(data[[TEXT_COMBINED_COL, "permit_type", "work_class", "topic_id", "square_feet", "roof_probability", "issue_year"]])
    data["expected_roof_job_value"] = preds
    return data


def fetch_latest_dcad(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if "dcad_properties" not in tables:
        return pd.DataFrame()
    query = """
        WITH ranked AS (
            SELECT
                property_id,
                account_num AS dcad_account_num,
                appraisal_yr AS dcad_appraisal_year,
                land_val AS dcad_land_value,
                impr_val AS dcad_improvement_value,
                tot_val AS dcad_total_value,
                owner_name AS dcad_owner_name,
                situs_address,
                situs_city,
                situs_zip,
                bldg_id,
                unit_id,
                ROW_NUMBER() OVER (PARTITION BY property_id ORDER BY appraisal_yr DESC) AS rn
            FROM dcad_properties
        )
        SELECT * FROM ranked WHERE rn = 1
    """
    latest = con.execute(query).fetchdf()
    latest = latest.drop(columns=["rn"])
    return latest


def apply_dcad_job_values(
    props: pd.DataFrame,
    value_ratio: float,
    min_job_value: float,
    max_job_value: float,
) -> pd.DataFrame:
    """Use DCAD total value to estimate roof job value when model training is unavailable."""
    if "dcad_total_value" not in props.columns:
        return pd.DataFrame()
    totals = pd.to_numeric(props["dcad_total_value"], errors="coerce")
    mask = totals.notna()
    if not mask.any():
        return pd.DataFrame()
    data = props.copy()
    estimates = (totals * value_ratio).clip(lower=min_job_value, upper=max_job_value)
    data.loc[mask, "expected_roof_job_value"] = estimates[mask]
    return data


def drop_existing_dcad_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = [col for col in DCAD_ENRICH_COLS if col in df.columns]
    if cols:
        return df.drop(columns=cols)
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Train/apply a job valuation model for roof permits.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument(
        "--model-path",
        dest="model_path",
        default=JOB_VALUE_DEFAULTS["model_path"],
        help="Where to save the trained regressor.",
    )
    parser.add_argument(
        "--report-path",
        dest="report_path",
        default=JOB_VALUE_DEFAULTS["report_path"],
        help="Where to write regression metrics as JSON.",
    )
    parser.add_argument("--max-features", type=int, default=JOB_VALUE_DEFAULTS["max_features"], help="Max TF-IDF features.")
    parser.add_argument(
        "--roof-threshold",
        type=float,
        default=JOB_VALUE_DEFAULTS["roof_threshold"],
        help="Roof probability threshold for training rows.",
    )
    parser.add_argument(
        "--value-ratio",
        type=float,
        default=0.08,
        help="Fraction of DCAD total value to treat as the expected roof job value when training data is unavailable.",
    )
    parser.add_argument(
        "--min-job-value",
        type=float,
        default=50000.0,
        help="Minimum expected roof job value when deriving from DCAD.",
    )
    parser.add_argument(
        "--max-job-value",
        type=float,
        default=2_000_000.0,
        help="Maximum expected roof job value when deriving from DCAD.",
    )
    parser.add_argument("--write-csv", action="store_true", help="Write property CSV with expected job values.")
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    training_df = load_training_permits(con, roof_threshold=args.roof_threshold)
    if training_df.empty:
        logging.warning("No roof permits with valuations found for training; attempting DCAD-derived valuation.")
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if "properties_roof_risk" not in tables:
            logging.error("properties_roof_risk not found; nothing to score.")
            con.close()
            return
        props = con.execute("SELECT * FROM properties_roof_risk").fetchdf()
        props = drop_existing_dcad_columns(props)
        dcad_latest = fetch_latest_dcad(con)
        if not dcad_latest.empty:
            props = props.merge(dcad_latest, on="property_id", how="left")
        scored_props = apply_dcad_job_values(props, args.value_ratio, args.min_job_value, args.max_job_value)
        if scored_props.empty:
            logging.warning("DCAD-derived valuation unavailable; falling back to heuristic.")
            scored_props = heuristic_value(props)
        else:
            missing_mask = scored_props["expected_roof_job_value"].isna()
            if missing_mask.any():
                logging.info("Filling %s properties without DCAD values using heuristic.", missing_mask.sum())
                heuristic_props = heuristic_value(props)
                scored_props.loc[missing_mask, "expected_roof_job_value"] = heuristic_props.loc[
                    missing_mask, "expected_roof_job_value"
                ]
        write_dataframe(con, scored_props, "properties_roof_risk")
        con.close()
        if args.write_csv:
            output_csv = Path("data") / "properties_roof_risk_with_value.csv"
            ensure_dir(output_csv.parent)
            scored_props.to_csv(output_csv, index=False)
            logging.info("Also wrote %s", output_csv)
        logging.info("Updated properties_roof_risk with fallback valuation strategy.")
        return

    training_df = prepare_training_frame(training_df)
    y = np.log1p(training_df["valuation"].astype(float))

    model = build_regression_pipeline(max_features=args.max_features)
    X_train, X_test, y_train, y_test = train_test_split(
        training_df[[TEXT_COMBINED_COL, "permit_type", "work_class", "topic_id", "square_feet", "roof_probability", "issue_year"]],
        y,
        test_size=0.2,
        random_state=42,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))
    logging.info("MAE (log target): %.3f", mae)
    logging.info("R^2: %.3f", r2)

    ensure_dir(Path(args.model_path).parent)
    joblib.dump(model, args.model_path)
    logging.info("Saved job value model to %s", args.model_path)

    report_path = Path(args.report_path)
    ensure_dir(report_path.parent)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump({"mae_log": mae, "r2": r2}, f, indent=2)
    logging.info("Wrote job value report JSON to %s", report_path)

    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if "properties_roof_risk" not in tables:
        logging.error("properties_roof_risk not found; skipping scoring step.")
        con.close()
        return

    props = con.execute("SELECT * FROM properties_roof_risk").fetchdf()
    props = drop_existing_dcad_columns(props)
    dcad_latest = fetch_latest_dcad(con)
    if not dcad_latest.empty:
        props = props.merge(dcad_latest, on="property_id", how="left")
    scored_props = score_properties(model, props)
    missing_mask = scored_props["expected_roof_job_value"].isna()
    if missing_mask.any():
        logging.info("Filling %s model-missing properties with heuristic estimates.", missing_mask.sum())
        heuristic_props = heuristic_value(props)
        scored_props.loc[missing_mask, "expected_roof_job_value"] = heuristic_props.loc[
            missing_mask, "expected_roof_job_value"
        ]
    write_dataframe(con, scored_props, "properties_roof_risk")
    con.close()
    logging.info("Updated properties_roof_risk with expected_roof_job_value for %s properties.", len(scored_props))

    if args.write_csv:
        output_csv = Path("data") / "properties_roof_risk_with_value.csv"
        ensure_dir(output_csv.parent)
        scored_props.to_csv(output_csv, index=False)
        logging.info("Also wrote %s", output_csv)


if __name__ == "__main__":
    main()
