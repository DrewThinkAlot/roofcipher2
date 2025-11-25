"""
Feature preparation helpers shared by the Dallas ML scripts.

The goal is to keep training and scoring pipelines aligned on column names.
"""

from __future__ import annotations

from typing import Iterable, List

import pandas as pd

# Columns expected by the roof classifier.
TEXT_COMBINED_COL = "text_combined"
TEXT_FIELDS: list[str] = ["work_description", "contractor_name"]

# Base categorical/ numeric features from permit metadata.
BASE_CATEGORICAL_COLS: list[str] = ["permit_type", "work_class"]
LLM_CATEGORICAL_COLS: list[str] = [
    # Optional LLM semantics; created as empty strings when not present.
    "roof_label_llm",
    "project_topic_llm",
]
CATEGORICAL_COLS: list[str] = BASE_CATEGORICAL_COLS + LLM_CATEGORICAL_COLS
NUMERIC_COLS: list[str] = ["valuation", "square_feet"]
ROOF_FEATURE_COLUMNS: list[str] = [TEXT_COMBINED_COL] + CATEGORICAL_COLS + NUMERIC_COLS


def build_text_combined(df: pd.DataFrame, fields: Iterable[str] = TEXT_FIELDS) -> pd.Series:
    """Concatenate text fields into a single text feature."""
    parts = []
    for field in fields:
        if field in df.columns:
            parts.append(df[field].fillna("").astype(str))
        else:
            parts.append(pd.Series("", index=df.index))
    combined = parts[0]
    for segment in parts[1:]:
        combined = (combined + " " + segment).str.strip()
    return combined.str.strip()


def prepare_roof_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the feature columns expected by the roof classifier exist and are typed.
    Returns a DataFrame with columns in ROOF_FEATURE_COLUMNS order.
    """
    data = df.copy()
    data[TEXT_COMBINED_COL] = build_text_combined(data)

    for col in CATEGORICAL_COLS:
        data[col] = data[col] if col in data.columns else ""
        data[col] = data[col].fillna("").astype(str)

    for col in NUMERIC_COLS:
        data[col] = pd.to_numeric(data[col] if col in data.columns else pd.NA, errors="coerce")

    return data[ROOF_FEATURE_COLUMNS]
