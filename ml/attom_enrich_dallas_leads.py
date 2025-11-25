"""
ml/attom_enrich_dallas_leads.py

Call the ATTOM Property API to enrich Dallas ML leads with
canonical address data, then write a CSV compatible with
ml/enrich_dallas_leads.py (manual_property_enrichment.csv).

Defaults are conservative:
- Only reads the top-100 leads CSV by default so you don't burn
  through a large number of API calls accidentally.

Typical usage:
    # 1) Ensure you have a top-100 file
    #    (already created as warranty_leads_dallas_top100_refreshed.csv)

    # 2) Export ATTOM API key
    $ set ATTOM_API_KEY=your_attom_key_here

    # 3) Run enrichment for those 100 rows
    $ python -m ml.attom_enrich_dallas_leads

    # 4) Merge enriched addresses back into leads
    $ python -m ml.enrich_dallas_leads --db warranty.duckdb
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import requests

from ml.common import ensure_dir


ATTOM_DEFAULT_BASE_URL = "https://api.gateway.attomdata.com/propertyapi/v1.0.0"


def extract_attom_address(record: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """Extract (address, city, state, zip) from an ATTOM property record."""
    addr = record.get("address") or {}
    line1 = addr.get("line1") or addr.get("oneLine") or ""
    city = addr.get("locality") or addr.get("city") or ""
    state = addr.get("region") or addr.get("state") or ""
    postal = addr.get("postal1") or addr.get("postalCode") or addr.get("zip") or ""
    return str(line1), str(city), str(state), str(postal)


def call_attom_property_address(
    api_key: str,
    base_url: str,
    address: str,
    postal_code: str,
) -> Tuple[str, str, str, str] | None:
    """
    Call ATTOM Property API by address+postalcode and return
    (address, city, state, zip) for the first match, or None on failure.
    """
    url = f"{base_url.rstrip('/')}/property/address"
    # ATTOM expects the API key in an `APIKey` header.
    headers = {"APIKey": api_key}
    # Docs show `address` and `postalCode` as the query parameter names.
    params = {"address": address, "postalCode": postal_code}

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=10)
    except Exception as exc:  # network/requests error
        logging.warning("ATTOM request failed for %s %s: %s", address, postal_code, exc)
        return None

    if resp.status_code != 200:
        logging.warning(
            "ATTOM non-200 (%s) for %s %s: %s",
            resp.status_code,
            address,
            postal_code,
            resp.text[:200],
        )
        return None

    try:
        data = resp.json()
    except ValueError:
        logging.warning("ATTOM returned non-JSON for %s %s", address, postal_code)
        return None

    props = data.get("property") or []
    if not props:
        logging.info("ATTOM returned no properties for %s %s", address, postal_code)
        return None

    return extract_attom_address(props[0])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Enrich Dallas leads with ATTOM Property API (address-only).")
    parser.add_argument(
        "--input-csv",
        dest="input_csv",
        default=Path("warranty_leads_dallas_top100_refreshed.csv"),
        help="Input leads CSV (default: top-100 refreshed).",
    )
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default=Path("data") / "manual_property_enrichment.csv",
        help="Where to write manual_property_enrichment CSV.",
    )
    parser.add_argument(
        "--api-key",
        dest="api_key",
        default=os.getenv("ATTOM_API_KEY"),
        help="ATTOM API key (or set ATTOM_API_KEY env var).",
    )
    parser.add_argument(
        "--base-url",
        dest="base_url",
        default=ATTOM_DEFAULT_BASE_URL,
        help="ATTOM base URL (override if needed).",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=100,
        help="Maximum number of ATTOM calls (safety cap).",
    )
    parser.add_argument(
        "--sleep-ms",
        type=int,
        default=250,
        help="Sleep between calls in milliseconds (to be gentle on API).",
    )
    args = parser.parse_args()

    if not args.api_key:
        logging.error("ATTOM API key is required. Pass --api-key or set ATTOM_API_KEY.")
        return

    input_path = Path(args.input_csv)
    if not input_path.exists():
        logging.error("Input CSV %s does not exist.", input_path)
        return

    leads = pd.read_csv(input_path)
    if "property_id" not in leads.columns:
        logging.error("Input CSV %s is missing property_id column.", input_path)
        return

    # Only enrich rows with a usable address + zip; ATTOM needs both.
    addr_series = leads.get("address")
    zip_series = leads.get("zip")
    if addr_series is None or zip_series is None:
        logging.error("Input CSV must contain address and zip columns for ATTOM lookups.")
        return

    mask = (
        addr_series.notna()
        & (addr_series.astype(str).str.strip() != "")
        & zip_series.notna()
        & (zip_series.astype(str).str.strip() != "")
    )
    candidates = leads[mask].copy()
    if candidates.empty:
        logging.warning("No rows with non-empty address+zip found in %s; nothing to call ATTOM with.", input_path)
        return

    candidates = candidates.head(args.max_records)
    logging.info("Will call ATTOM for up to %s rows (found %s with address+zip).", args.max_records, len(candidates))

    records: list[dict[str, Any]] = []
    for idx, row in candidates.iterrows():
        prop_id = row.get("property_id")
        address = str(row.get("address", "")).strip()
        postal = str(row.get("zip", "")).strip()
        if not address or not postal:
            continue

        logging.info("ATTOM lookup for property_id=%s (%s, %s)", prop_id, address, postal)
        result = call_attom_property_address(args.api_key, args.base_url, address, postal)
        if result is None:
            continue

        out_addr, out_city, out_state, out_zip = result
        records.append(
            {
                "property_id": prop_id,
                "address": out_addr or address,
                "city": out_city or row.get("city", ""),
                "state": out_state or "TX",
                "zip": out_zip or postal,
            }
        )

        # Be polite to the API.
        if args.sleep_ms > 0:
            time.sleep(args.sleep_ms / 1000.0)

    if not records:
        logging.warning("No ATTOM-enriched records produced; check input addresses and API key/plan.")
        return

    out_df = pd.DataFrame.from_records(records)
    output_path = Path(args.output_csv)
    ensure_dir(output_path.parent)

    # If a manual_property_enrichment already exists, append and de-duplicate on property_id.
    if output_path.exists():
        try:
            existing = pd.read_csv(output_path)
            combined = pd.concat([existing, out_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["property_id"], keep="last")
            combined.to_csv(output_path, index=False)
            logging.info(
                "Updated %s with %s ATTOM-enriched records (total %s).",
                output_path,
                len(out_df),
                len(combined),
            )
        except Exception:
            # Fall back to writing just the new records.
            out_df.to_csv(output_path, index=False)
            logging.info(
                "Wrote %s ATTOM-enriched records to %s (existing file unreadable).",
                len(out_df),
                output_path,
            )
    else:
        out_df.to_csv(output_path, index=False)
        logging.info("Wrote %s ATTOM-enriched records to %s.", len(out_df), output_path)


if __name__ == "__main__":
    main()
