"""
apollo_merge.py

LEGACY: superseded by the Clay-based enrichment pipeline.
This module is kept for reference and backwards compatibility only.

Utilities to join Apollo.io contact exports onto warranty_hunter leads.

Typical workflow (legacy):
1) Generate warranty_leads.csv via warranty_hunter.py.
2) Prepare an "owners for Apollo" CSV (one row per owner_group_key) and
   upload to Apollo as accounts/companies.
3) In Apollo, find contacts at those companies (facilities, property, asset
   management roles) and export them to apollo_contacts.csv using the schema
   documented below.
4) Run this script to merge the best contacts back into your leads file.
"""

from __future__ import annotations

import argparse
from typing import Optional

import pandas as pd


def add_owner_merge_key(
    df: pd.DataFrame, name_col: str = "owner_name", group_col: str = "owner_group_key"
) -> pd.DataFrame:
    """
    Add a normalized owner_merge_key column to a DataFrame.
    Prefers group_col when present; otherwise falls back to name_col.
    """
    df = df.copy()

    if group_col in df.columns:
        key_series = df[group_col].astype(str)
    elif name_col in df.columns:
        key_series = df[name_col].astype(str)
    else:
        raise KeyError(f"Neither {group_col!r} nor {name_col!r} found in columns.")

    df["owner_merge_key"] = key_series.str.upper().str.strip()
    return df


def prepare_contacts_for_merge(
    contacts: pd.DataFrame,
    name_col: str = "company_name",
    group_col: str = "owner_group_key",
    full_name_col: str = "contact_full_name",
    first_name_col: str = "first_name",
    last_name_col: str = "last_name",
    title_col: str = "contact_title",
    email_col: str = "contact_email",
    phone_col: str = "contact_phone",
) -> pd.DataFrame:
    """
    Normalize Apollo contact export into a compact table with:
    - owner_merge_key
    - up to 3 contacts per owner, each with name/title/email/phone.

    The expectation is that you either:
    - Export columns already named like the *_col arguments, or
    - Adjust the *_col arguments below when calling this function.
    """
    df = contacts.copy()

    # If contact_full_name is missing, synthesize from first/last name.
    if full_name_col not in df.columns:
        if first_name_col in df.columns or last_name_col in df.columns:
            first = df.get(first_name_col, "").fillna("").astype(str).str.strip()
            last = df.get(last_name_col, "").fillna("").astype(str).str.strip()
            df[full_name_col] = (first + " " + last).str.strip()
        else:
            raise KeyError(
                f"{full_name_col!r} not found, and no first/last name columns supplied."
            )

    # Ensure expected contact fields exist (fill with empty strings if missing).
    for col in (title_col, email_col, phone_col):
        if col not in df.columns:
            df[col] = ""

    # Build owner_merge_key using owner_group_key if available, otherwise company_name.
    df = add_owner_merge_key(df, name_col=name_col, group_col=group_col)

    # Keep only rows with a non-empty merge key.
    df = df[df["owner_merge_key"].notna() & (df["owner_merge_key"] != "")]

    # Optionally, drop rows without an email or phone if you want only dialable/rollable contacts.
    df = df[(df[email_col].notna() & (df[email_col] != "")) | (df[phone_col].notna() & (df[phone_col] != ""))]

    # Within each owner, keep the first three contacts. You can pre-filter in Apollo
    # by role/title (Facilities, Property Manager, etc.) so the "first three" are high quality.
    df = df.copy()
    df.sort_values(["owner_merge_key"], inplace=True)
    df["contact_rank"] = df.groupby("owner_merge_key").cumcount() + 1
    df = df[df["contact_rank"] <= 3]

    # Pivot to wide format: one row per owner_merge_key, columns like:
    # contact1_name, contact1_title, contact1_email, contact1_phone, ...
    wide = df.pivot(
        index="owner_merge_key",
        columns="contact_rank",
        values=[full_name_col, title_col, email_col, phone_col],
    )

    # Flatten MultiIndex columns.
    wide.columns = [
        f"{field.replace(full_name_col, 'contact_name').replace(title_col, 'contact_title').replace(email_col, 'contact_email').replace(phone_col, 'contact_phone')}{int(rank)}"
        for field, rank in wide.columns.to_flat_index()
    ]
    wide.reset_index(inplace=True)

    return wide


def merge_apollo_contacts(
    leads_path: str,
    contacts_path: str,
    output_path: str,
) -> None:
    """
    Merge Apollo contact export into the warranty leads table.

    - leads_path: path to warranty_leads.csv produced by warranty_hunter.py.
    - contacts_path: Apollo contact export CSV (see schema notes above).
    - output_path: path for enriched CSV (e.g., warranty_leads_enriched.csv).
    """
    leads = pd.read_csv(leads_path)
    contacts = pd.read_csv(contacts_path)

    leads = add_owner_merge_key(leads)
    contacts_wide = prepare_contacts_for_merge(contacts)

    merged = leads.merge(contacts_wide, on="owner_merge_key", how="left")
    merged.drop(columns=["owner_merge_key"], inplace=True)

    merged.to_csv(output_path, index=False)
    print(f"Saved enriched leads with Apollo contacts to {output_path}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Merge Apollo.io contact export into warranty_hunter leads."
    )
    parser.add_argument(
        "--leads",
        default="warranty_leads.csv",
        help="Path to warranty_leads.csv (default: warranty_leads.csv).",
    )
    parser.add_argument(
        "--contacts",
        default="apollo_contacts.csv",
        help="Path to Apollo contact export CSV (default: apollo_contacts.csv).",
    )
    parser.add_argument(
        "--output",
        default="warranty_leads_enriched.csv",
        help="Output CSV path for enriched leads (default: warranty_leads_enriched.csv).",
    )
    args = parser.parse_args(argv)

    merge_apollo_contacts(args.leads, args.contacts, args.output)


if __name__ == "__main__":
    main()
