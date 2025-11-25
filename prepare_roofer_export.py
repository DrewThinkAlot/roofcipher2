"""
prepare_roofer_export.py

Build a roofer-facing export CSV from the internal `warranty_leads_nlp.csv`
dataset by:

1) Populating primary_contact_* fields from Clay-enriched person data
   when a row is marked as a target contact and has a work email.
2) Fixing `nlp_contact_note` so it highlights the primary contact when present
   and does not incorrectly state "No contacts with actionable details."
3) Dropping internal/debug columns and keeping a concise, opinionated schema
   suitable to hand directly to commercial roofers.

Typical usage:

    python prepare_roofer_export.py \\
        --input warranty_leads_nlp.csv \\
        --output warranty_leads_for_roofers.csv
"""

from __future__ import annotations

import argparse
from typing import Iterable, Optional

import pandas as pd


def _find_column(columns: Iterable[str], substrings: Iterable[str]) -> Optional[str]:
    """
    Find the first column name that contains all of the given substrings
    (case-insensitive). Returns None if no match is found.
    """
    lowered = [c.lower() for c in columns]
    for col, col_lower in zip(columns, lowered):
        if all(sub.lower() in col_lower for sub in substrings):
            return col
    return None


def populate_primary_contacts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Populate primary_contact_* fields using Clay-enriched columns:

    - If `is target contact?` == 'yes' (case-insensitive) AND `Work Email`
      is non-empty, then:
        primary_contact_name  = Firstname + ' ' + Lastname
        primary_contact_title = Jobtitle
        primary_contact_email = Work Email
        primary_contact_phone = ''  (left blank for now)

    - Otherwise, existing primary_contact_* values are left unchanged.
    """
    df = df.copy()

    cols = list(df.columns)
    first_col = _find_column(cols, ["firstname", "people"])
    last_col = _find_column(cols, ["lastname", "people"])
    title_col = _find_column(cols, ["jobtitle", "people"])
    email_col = _find_column(cols, ["work", "email"])
    target_col = _find_column(cols, ["is", "target", "contact"])

    # Ensure primary_contact_* columns exist and are string-compatible.
    for col in (
        "primary_contact_name",
        "primary_contact_title",
        "primary_contact_email",
        "primary_contact_phone",
    ):
        if col not in df.columns:
            df[col] = ""
        # Cast to object so we can safely assign strings into any existing column.
        df[col] = df[col].astype("object")

    if target_col is None or email_col is None:
        # Nothing to do if we don't have the key Clay columns.
        return df

    # Build mask of rows that should be treated as primary Clay targets.
    is_target_series = (
        df[target_col]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("yes")
    )
    email_series = df[email_col].fillna("").astype(str).str.strip()
    has_email = email_series.ne("")
    mask = is_target_series & has_email

    if not mask.any():
        return df

    # Build full name and title from Clay columns if available.
    if first_col is not None:
        first_series = df[first_col].fillna("").astype(str).str.strip()
    else:
        first_series = pd.Series([""] * len(df), index=df.index)

    if last_col is not None:
        last_series = df[last_col].fillna("").astype(str).str.strip()
    else:
        last_series = pd.Series([""] * len(df), index=df.index)

    full_name = (first_series + " " + last_series).str.strip()

    if title_col is not None:
        title_series = df[title_col].fillna("").astype(str).str.strip()
    else:
        title_series = pd.Series([""] * len(df), index=df.index)

    # Apply updates only where the mask is True.
    df.loc[mask, "primary_contact_name"] = full_name[mask]
    df.loc[mask, "primary_contact_title"] = title_series[mask]
    df.loc[mask, "primary_contact_email"] = email_series[mask]
    df.loc[mask, "primary_contact_phone"] = ""

    return df


def fix_nlp_contact_note(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure nlp_contact_note aligns with the primary_contact_* fields:

    - When primary_contact_email is non-empty:
        nlp_contact_note = 'Primary contact: {name}, {title}, {email}'
      (name/title may be blank if missing upstream).

    - When primary_contact_email is empty:
        If nlp_contact_note contains the generic 'no contacts with actionable details'
        message, clear it to an empty string to avoid misleading negatives.
    """
    df = df.copy()

    # If the column is missing, nothing to fix.
    if "nlp_contact_note" not in df.columns:
        return df

    if "primary_contact_email" not in df.columns:
        return df

    email_series = df["primary_contact_email"].fillna("").astype(str).str.strip()
    has_email = email_series.ne("")

    name_series = df.get("primary_contact_name", "").fillna("").astype(str).str.strip()
    title_series = (
        df.get("primary_contact_title", "").fillna("").astype(str).str.strip()
    )

    # Build the positive note text.
    positive_note = (
        "Primary contact: "
        + name_series
        + ", "
        + title_series
        + ", "
        + email_series
    )

    df.loc[has_email, "nlp_contact_note"] = positive_note[has_email]

    # For rows without a contact email, clear the generic "no contacts" note.
    note_series = df["nlp_contact_note"].fillna("").astype(str)
    generic_mask = note_series.str.lower().str.contains(
        "no contacts with actionable details"
    )
    df.loc[~has_email & generic_mask, "nlp_contact_note"] = ""

    return df


def build_roofer_export(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct a slim, roofer-facing DataFrame with a curated schema and
    friendlier column names. Does not mutate the input DataFrame.
    """
    cols = df.columns
    keep_cols: list[str] = []
    rename_map: dict[str, str] = {}

    def add(col: str, new_name: Optional[str] = None) -> None:
        if col in cols:
            keep_cols.append(col)
            if new_name and new_name != col:
                rename_map[col] = new_name

    # Core lead/owner fields.
    add("address")
    add("city")
    add("state_x", "state")
    add("built_year")
    add("roof_age")
    add("job_size")
    add("urgency")
    add("lead_score")
    add("owner_name")
    add("owner_category")
    add("owner_group_key")
    add("owner_group_size_x", "owner_group_size")
    add("num_properties")
    add("max_roof_age")
    add("lead_score_max")

    # Contact-related fields (after population).
    add("primary_contact_name")
    add("primary_contact_title")
    add("primary_contact_email")
    add("primary_contact_phone")
    add("is target contact?", "is_target_contact")
    add("Linkedinurl - People", "contact_linkedin")

    # Optional: include company domain from Clay.
    add("Domain", "domain")

    if not keep_cols:
        # Fall back to returning the original DataFrame if something went very wrong.
        return df

    export_df = df[keep_cols].rename(columns=rename_map)
    return export_df


def prepare_roofer_export(
    input_csv: str = "warranty_leads_nlp.csv",
    output_csv: str = "warranty_leads_for_roofers.csv",
) -> None:
    """
    High-level helper to generate the roofer-facing export CSV.

    This is safe and idempotent to re-run: it reads the internal NLP
    dataset, enriches primary contact fields and notes, and writes a
    slimmed-down CSV for sales use.
    """
    df = pd.read_csv(input_csv)

    df = populate_primary_contacts(df)
    df = fix_nlp_contact_note(df)
    export_df = build_roofer_export(df)

    export_df.to_csv(output_csv, index=False)
    print(f"Saved roofer-facing export to {output_csv} with {len(export_df)} rows.")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a roofer-facing export CSV from the internal "
            "warranty_leads_nlp.csv dataset."
        )
    )
    parser.add_argument(
        "--input",
        dest="input_csv",
        default="warranty_leads_nlp.csv",
        help="Path to internal NLP-enriched CSV (default: warranty_leads_nlp.csv).",
    )
    parser.add_argument(
        "--output",
        dest="output_csv",
        default="warranty_leads_for_roofers.csv",
        help="Output path for roofer-facing CSV (default: warranty_leads_for_roofers.csv).",
    )
    args = parser.parse_args(argv)

    prepare_roofer_export(input_csv=args.input_csv, output_csv=args.output_csv)


if __name__ == "__main__":
    main()
