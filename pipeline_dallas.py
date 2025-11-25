"""
pipeline_dallas.py

One-shot orchestrator for the Dallas ML pipeline. This mirrors the
Orlando pipeline flow and reduces manual step running.

Steps (in order):
1) property_roof_risk -> builds properties_roof_risk
2) job_value_model -> adds expected_roof_job_value
3) geo_aggregates -> builds geo_roof_summary
4) build_dallas_leads -> writes warranty_leads_dallas_ml
5) (optional) permit_anomalies -> QC table permits_anomalies
6) (optional) dallas_properties_for_clay -> export CSV for enrichment
7) (optional) LLM triage + enrichment -> enhance permits and leads with review flags
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional

import duckdb

from ml.config import DEFAULT_DB_PATH


def table_exists(db_path: str, name: str) -> bool:
    con = duckdb.connect(db_path)
    try:
        names = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        return name in names
    finally:
        con.close()


def run_step(script: Path, args: Iterable[str], name: str) -> None:
    cmd = [sys.executable, str(script), *args]
    logging.info("Running step %s: %s", name, " ".join(cmd))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).parent) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("pipeline_dallas.log", mode="a", encoding="utf-8"),
        ],
    )

    parser = argparse.ArgumentParser(description="Orchestrate the Dallas ML lead pipeline.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Run every step even if output tables already exist.",
    )
    parser.add_argument(
        "--run-anomalies",
        action="store_true",
        help="Also run permit anomaly detection (ml/permit_anomalies.py).",
    )
    parser.add_argument(
        "--export-clay",
        action="store_true",
        help="Export dallas_properties_for_clay.csv at the end.",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help=(
            "Run LLM-enhanced steps after base pipeline: "
            "llm_data_quality_triage, enrich_dallas_leads (with triage join), "
            "and lead_review_report."
        ),
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent

    steps: List[tuple[str, Path, List[str], Optional[str]]] = [
        ("property_roof_risk", project_root / "ml" / "property_roof_risk.py", ["--db", args.db_path], "properties_roof_risk"),
        ("job_value_model", project_root / "ml" / "job_value_model.py", ["--db", args.db_path], "properties_roof_risk"),
        ("geo_aggregates", project_root / "ml" / "geo_aggregates.py", ["--db", args.db_path], "geo_roof_summary"),
        ("build_dallas_leads", project_root / "ml" / "build_dallas_leads.py", ["--db", args.db_path], "warranty_leads_dallas_ml"),
    ]

    for name, script, script_args, output_table in steps:
        if output_table and table_exists(args.db_path, output_table) and not args.force:
            logging.info("Skipping %s (table %s already exists). Use --force to rebuild.", name, output_table)
            continue
        run_step(script, script_args, name)

    if args.run_anomalies:
        run_step(project_root / "ml" / "permit_anomalies.py", ["--db", args.db_path], "permit_anomalies")

    if args.export_clay:
        run_step(project_root / "ml" / "dallas_properties_for_clay.py", ["--db", args.db_path], "dallas_properties_for_clay")

    if args.with_llm:
        # 1) LLM triage on scored permits -> permits_dallas_scored_triaged
        run_step(
            project_root / "ml" / "scripts" / "llm_data_quality_triage.py",
            ["--db", args.db_path],
            "llm_data_quality_triage",
        )
        # 2) Re-enrich leads so they pick up triage flags from DuckDB.
        run_step(
            project_root / "ml" / "enrich_dallas_leads.py",
            ["--db", args.db_path],
            "enrich_dallas_leads_with_llm",
        )
        # 3) Build a human-friendly review CSV.
        run_step(
            project_root / "ml" / "scripts" / "lead_review_report.py",
            ["--db", args.db_path],
            "lead_review_report",
        )


if __name__ == "__main__":
    main()
