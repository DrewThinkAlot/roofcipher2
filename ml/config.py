"""
Centralized configuration defaults for the Dallas ML pipeline.

These are intentionally light-weight (no external deps) so they can be
imported by CLI scripts without side effects.
"""

from __future__ import annotations

import os
from pathlib import Path

# Shared DuckDB location; can be overridden via env for flexibility.
DEFAULT_DB_PATH: str = os.getenv("WARRANTY_DUCKDB", "warranty.duckdb")

# Default thresholds for Dallas lead construction.
DALLAS_LEAD_DEFAULTS = {
    "min_roof_age": 12,
    "max_roof_age": 25,
    "min_roof_risk": 0.6,
    "min_job_value": 50_000.0,
}

# Roof classifier training defaults.
ROOF_MODEL_DEFAULTS = {
    "max_features": 5000,
    "calibrate": True,
    "class_weight": "balanced",
    "report_path": Path("reports") / "roof_model_report.json",
}

# Job value model defaults.
JOB_VALUE_DEFAULTS = {
    "max_features": 3000,
    "roof_threshold": 0.5,
    "model_path": Path("models") / "job_value_model.joblib",
    "report_path": Path("reports") / "job_value_model_report.json",
}

# Simple helper for creating report directories without importing ml.common.
def ensure_dir(path: Path | str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)

