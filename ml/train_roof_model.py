"""
ml/train_roof_model.py

Train a text+tabular classifier to detect roof permits in Dallas.

Inputs:
- CSV: data/dallas_permits_labeled.csv (preferred if present)
- or DuckDB table: permits_dallas_labeled

Outputs:
- models/roof_classifier.joblib (full sklearn pipeline)
- Console classification_report for a train/test split.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import duckdb
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml.common import ensure_dir, connect_duckdb, table_exists
from ml.config import DEFAULT_DB_PATH, ROOF_MODEL_DEFAULTS
from ml.features import (
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    ROOF_FEATURE_COLUMNS,
    TEXT_COMBINED_COL,
    prepare_roof_features,
)


def load_labeled_permits(input_csv: Path, db_path: str) -> pd.DataFrame:
    """Load labeled permits from CSV or DuckDB."""
    if input_csv.exists():
        df = pd.read_csv(input_csv)
        print(f"Loaded {len(df)} rows from {input_csv}")
    else:
        con = duckdb.connect(db_path)
        try:
            df = con.execute("SELECT * FROM permits_dallas_labeled").fetchdf()
            print(f"Loaded {len(df)} rows from DuckDB table permits_dallas_labeled")
        finally:
            con.close()
    return df


def maybe_augment_with_llm_semantics(df: pd.DataFrame, db_path: str) -> pd.DataFrame:
    """
    Optionally join LLM-derived semantics (roof_label_llm, project_topic_llm, etc.)
    from permits_dallas_scored_triaged when available.

    This is best-effort and safe to ignore when the triaged table or permit_number
    is missing.
    """
    if "permit_number" not in df.columns:
        return df

    con = connect_duckdb(db_path)
    try:
        if not table_exists(con, "permits_dallas_scored_triaged"):
            return df
        triaged = con.execute(
            """
            SELECT
                permit_number,
                roof_label_llm,
                project_topic_llm,
                needs_review,
                needs_review_reason,
                llm_triage_confidence
            FROM permits_dallas_scored_triaged
            """
        ).fetchdf()
    finally:
        con.close()

    if triaged.empty:
        return df

    merged = df.merge(
        triaged,
        on="permit_number",
        how="left",
        suffixes=("", "_llmtriage"),
    )
    return merged


def build_pipeline(max_features: int = 5000, calibrate: bool = True, class_weight: str | dict | None = None) -> Pipeline:
    """Construct the preprocessing + model pipeline."""
    text_transformer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", text_transformer, TEXT_COMBINED_COL),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
            ("num", numeric_transformer, NUMERIC_COLS),
        ]
    )

    base_model = LogisticRegression(max_iter=500, class_weight=class_weight)
    model = CalibratedClassifierCV(base_model, cv=3, method="sigmoid") if calibrate else base_model
    clf = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )
    return clf


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Train a roof permit classifier for Dallas.")
    parser.add_argument(
        "--input-csv",
        dest="input_csv",
        default=Path("data") / "dallas_permits_labeled.csv",
        help="Path to labeled CSV (default: data/dallas_permits_labeled.csv).",
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        default=DEFAULT_DB_PATH,
        help="DuckDB path to read permits_dallas_labeled when CSV is missing.",
    )
    parser.add_argument(
        "--output-model",
        dest="output_model",
        default=Path("models") / "roof_classifier.joblib",
        help="Path to save the trained model (default: models/roof_classifier.joblib).",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=ROOF_MODEL_DEFAULTS["max_features"],
        help="Max features for TfidfVectorizer.",
    )
    parser.add_argument(
        "--class-weight",
        dest="class_weight",
        default=ROOF_MODEL_DEFAULTS["class_weight"],
        help="Class weight strategy for the classifier (e.g., 'balanced').",
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Disable probability calibration (default: calibrated).",
    )
    parser.add_argument(
        "--report-path",
        dest="report_path",
        default=ROOF_MODEL_DEFAULTS["report_path"],
        help="Where to write a JSON classification report.",
    )
    args = parser.parse_args()

    labeled_df = load_labeled_permits(Path(args.input_csv), args.db_path)
    # Best-effort enrichment with LLM semantics, if present.
    labeled_df = maybe_augment_with_llm_semantics(labeled_df, args.db_path)
    if labeled_df.empty or "is_roof" not in labeled_df.columns:
        logging.error("No labeled data found or missing is_roof column; aborting.")
        return

    features = prepare_roof_features(labeled_df)
    target = labeled_df["is_roof"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42, stratify=target)

    pipeline = build_pipeline(
        max_features=args.max_features,
        calibrate=not args.no_calibration,
        class_weight=args.class_weight,
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    logging.info("Classification report on hold-out set:\n%s", classification_report(y_test, y_pred))

    ensure_dir(Path(args.output_model).parent)
    joblib.dump(pipeline, args.output_model)
    logging.info("Saved trained model to %s", args.output_model)

    report_path = Path(args.report_path)
    ensure_dir(report_path.parent)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
    logging.info("Wrote classification report JSON to %s", report_path)


if __name__ == "__main__":
    main()
