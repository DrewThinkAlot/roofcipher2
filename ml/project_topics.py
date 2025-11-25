"""
ml/project_topics.py

Topic modeling over Dallas permit work descriptions to identify project types.

Inputs:
- DuckDB table permits_dallas_scored (preferred) or permits_dallas_labeled.

Outputs:
- DuckDB table: project_topics (topic_id, top_terms, label)
- DuckDB updated table: permits_dallas_scored with topic_id column added
- CSVs (optional): data/project_topics.csv, data/dallas_permits_with_topics.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import duckdb
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from ml.common import DEFAULT_DB_PATH, ensure_dir, write_dataframe, table_exists


def load_permits(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    # Prefer the triaged table when available so LLM topic labels can be used downstream.
    if "permits_dallas_scored_triaged" in tables:
        return con.execute("SELECT * FROM permits_dallas_scored_triaged").fetchdf()
    if "permits_dallas_scored" in tables:
        return con.execute("SELECT * FROM permits_dallas_scored").fetchdf()
    if "permits_dallas_labeled" in tables:
        return con.execute("SELECT * FROM permits_dallas_labeled").fetchdf()
    return pd.DataFrame()


def label_topic(top_terms: List[str]) -> str:
    joined = " ".join(top_terms).lower()
    if "roof" in joined:
        return "roof / envelope"
    if any(k in joined for k in ["hvac", "mechanical", "rtu"]):
        return "mechanical / hvac"
    if any(k in joined for k in ["plumb", "sewer", "water"]):
        return "plumbing / utilities"
    if any(k in joined for k in ["elect", "panel", "light"]):
        return "electrical / lighting"
    if any(k in joined for k in ["sign", "facade"]):
        return "signage / facade"
    if any(k in joined for k in ["interior", "finish", "tenant"]):
        return "interior / tenant finish"
    if any(k in joined for k in ["shell", "new", "addition"]):
        return "new build / shell"
    return "general construction"


def main() -> None:
    parser = argparse.ArgumentParser(description="Topic modeling on Dallas permit descriptions.")
    parser.add_argument("--db", dest="db_path", default=DEFAULT_DB_PATH, help="Path to DuckDB file.")
    parser.add_argument("--topics", type=int, default=20, help="Number of topics (default: 20).")
    parser.add_argument("--write-csv", action="store_true", help="Write CSV outputs in data/.")
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    permits = load_permits(con)
    if permits.empty:
        print("No permit data found for topic modeling.")
        return

    full_permits = permits.copy()

    # Focus topics on roof-like, mostly-commercial permits so topics are
    # more meaningful for roof intelligence.
    roof_model = permits["is_roof_model"] if "is_roof_model" in permits.columns else pd.Series(
        0, index=permits.index
    )
    roof_heur = permits["is_roof"] if "is_roof" in permits.columns else pd.Series(0, index=permits.index)
    roof_prob = permits["roof_probability"] if "roof_probability" in permits.columns else pd.Series(
        0.0, index=permits.index
    )
    roof_mask = (
        (roof_model.fillna(0).astype(int) == 1)
        | (roof_heur.fillna(0).astype(int) == 1)
        | (roof_prob.fillna(0) >= 0.5)
    )

    is_comm = (
        (permits.get("square_feet", 0).fillna(0) >= 4000)
        | permits.get("permit_type", "").astype(str).str.contains("COMMERCIAL", case=False, na=False)
    )

    topic_permits = permits[roof_mask & is_comm]
    if topic_permits.empty:
        print("No roof-like commercial permits available for topic modeling.")
        return

    # Build richer text by combining description + permit type.
    desc = topic_permits.get("work_description", pd.Series([], dtype=str)).fillna("").astype(str)
    ptype = topic_permits.get("permit_type", "").fillna("").astype(str)
    text_series = (desc + " " + ptype).str.strip()
    text_series = text_series[text_series.str.len() > 0]
    if len(text_series) < args.topics:
        print(f"Not enough descriptions ({len(text_series)}) to fit {args.topics} topics.")
        return

    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf = vectorizer.fit_transform(text_series)

    nmf = NMF(n_components=args.topics, random_state=42)
    topic_matrix = nmf.fit_transform(tfidf)

    feature_names = vectorizer.get_feature_names_out()
    topic_rows = []
    for idx, comp in enumerate(nmf.components_):
        top_indices = comp.argsort()[::-1][:12]
        top_terms = [feature_names[i] for i in top_indices]
        topic_rows.append({"topic_id": idx, "top_terms": ", ".join(top_terms), "label": label_topic(top_terms)})

    topics_df = pd.DataFrame(topic_rows)
    write_dataframe(con, topics_df, "project_topics")
    print(f"Wrote {len(topics_df)} topics to DuckDB table project_topics.")

    # Optional: if LLM topic labels are present, also summarize them into a
    # simple topics table for inspection.
    if "project_topic_llm" in full_permits.columns:
        llm_topics = (
            full_permits.assign(project_topic_llm=full_permits["project_topic_llm"].fillna(""))
            .query("project_topic_llm != ''")
        )
        if not llm_topics.empty:
            summary = (
                llm_topics.groupby("project_topic_llm")
                .agg(num_permits=("permit_number", "count"))
                .reset_index()
                .rename(columns={"project_topic_llm": "label"})
            )
            write_dataframe(con, summary, "project_topics_llm")
            print(
                f"Wrote {len(summary)} LLM-derived topic labels to DuckDB table project_topics_llm."
            )

    # Map each permit to its dominant topic
    topic_assignments = np.argmax(topic_matrix, axis=1)
    permits_with_topics = full_permits.copy()
    permits_with_topics["topic_id"] = -1
    permits_with_topics.loc[text_series.index, "topic_id"] = topic_assignments

    write_dataframe(con, permits_with_topics, "permits_dallas_scored")
    con.close()
    print(f"Updated permits_dallas_scored with topic_id for {len(permits_with_topics)} rows.")

    if args.write_csv:
        ensure_dir(Path("data"))
        topics_df.to_csv(Path("data") / "project_topics.csv", index=False)
        permits_with_topics.to_csv(Path("data") / "dallas_permits_with_topics.csv", index=False)
        print("Wrote CSVs to data/project_topics.csv and data/dallas_permits_with_topics.csv")


if __name__ == "__main__":
    main()
