"""
prepare_owners_for_apollo.py

LEGACY: superseded by the Clay-based enrichment pipeline.
This script is kept for reference and backwards compatibility only.

Generate a deduplicated owner list from warranty_leads.csv for Apollo.io.

Workflow (legacy):
1) Run warranty_hunter.py to produce warranty_leads.csv.
2) Run this script to create owners_for_apollo.csv with one row per owner_group_key.
3) Import owners_for_apollo.csv into Apollo as Accounts/Companies.
"""

from __future__ import annotations

import argparse
from typing import Optional

import pandas as pd


def prepare_owners(leads_path: str, output_path: str) -> None:
    leads = pd.read_csv(leads_path)

    if "owner_group_key" not in leads.columns:
        raise KeyError("Column 'owner_group_key' not found in leads CSV.")

    # Sort so that "first" is deterministic.
    sort_cols = [c for c in ("owner_group_key", "permit_address", "address") if c in leads.columns]
    if sort_cols:
        leads = leads.sort_values(sort_cols)

    agg_fields: dict[str, str] = {}
    for col in (
        "owner_name",
        "owner_category",
        "permit_address",
        "address",
        "city",
        "state",
        "zip",
        "owner_group_size",
    ):
        if col in leads.columns:
            agg_fields[col] = "first"

    owners = leads.groupby("owner_group_key", as_index=False).agg(agg_fields)

    # Representative address: prefer cleaned "address", fall back to "permit_address".
    if "address" in owners.columns:
        owners["representative_address"] = owners["address"]
    elif "permit_address" in owners.columns:
        owners["representative_address"] = owners["permit_address"]
    else:
        owners["representative_address"] = ""

    # Trim to a clean schema for Apollo.
    desired_cols = [
        "owner_group_key",        # keep this as a custom field in Apollo
        "owner_name",             # map to Company Name
        "owner_category",         # optional, for filtering
        "representative_address", # sample property address
        "city",
        "state",
        "zip",
        "owner_group_size",
    ]
    output_cols = [c for c in desired_cols if c in owners.columns]
    owners_out = owners[output_cols]

    owners_out.to_csv(output_path, index=False)
    print(f"Saved {len(owners_out)} unique owners to {output_path}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a deduplicated owner list from warranty_leads.csv for Apollo.io."
    )
    parser.add_argument(
        "--leads",
        default="warranty_leads.csv",
        help="Path to warranty_leads.csv (default: warranty_leads.csv).",
    )
    parser.add_argument(
        "--output",
        default="owners_for_apollo.csv",
        help="Output CSV path for owners list (default: owners_for_apollo.csv).",
    )
    args = parser.parse_args(argv)

    prepare_owners(args.leads, args.output)


if __name__ == "__main__":
    main()
