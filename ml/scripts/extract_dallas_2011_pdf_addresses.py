"""
ml/scripts/extract_dallas_2011_pdf_addresses.py

Extract Dallas 2011 permit addresses from local PDF reports and write them
into data/manual_property_enrichment.csv so they can be consumed by
ml.enrich_dallas_leads.

Dependencies:
    pip install pdfplumber pandas

Typical usage:

    python -m ml.scripts.extract_dallas_2011_pdf_addresses \
        --leads-csv data/warranty_leads_dallas_top100_refreshed.csv \
        --pdf-dir data/dallas_permit_pdfs \
        --out-csv data/manual_property_enrichment.csv
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Iterable, List, Set

import pandas as pd

try:
    import pdfplumber  # type: ignore[import]
except ImportError:  # pragma: no cover - optional dependency
    pdfplumber = None

from ml.llm_utils import LLMNotConfiguredError, call_json_llm, is_configured, summarize_exception


def load_target_property_ids(leads_csv: Path) -> Set[str]:
    """Return the set of property_ids from the leads CSV."""
    if not leads_csv.exists():
        raise FileNotFoundError(f"Leads CSV not found: {leads_csv}")

    df = pd.read_csv(leads_csv, dtype={"property_id": "string"})
    if "property_id" not in df.columns:
        raise ValueError(f"Leads CSV {leads_csv} is missing 'property_id' column.")

    ids = (
        df["property_id"]
        .astype("string")
        .dropna()
        .map(lambda x: str(x).strip())
    )
    return {pid for pid in ids.tolist() if pid}


def load_manual_enrichment(out_csv: Path) -> pd.DataFrame:
    """Load existing manual_property_enrichment.csv if present."""
    cols = ["property_id", "address", "city", "state", "zip"]
    if out_csv.exists():
        df = pd.read_csv(out_csv, dtype={"property_id": "string", "zip": "string"})
        for col in cols:
            if col not in df.columns:
                df[col] = pd.NA
        df = df[cols]
    else:
        df = pd.DataFrame(columns=cols)

    df["property_id"] = df["property_id"].astype("string")
    df["zip"] = df["zip"].astype("string")
    return df


def ids_with_existing_addresses(manual_df: pd.DataFrame) -> Set[str]:
    """Return property_ids that already have a non-empty address."""
    addr = manual_df.get("address")
    if addr is None:
        return set()
    mask = (
        addr.notna()
        & (addr.astype(str).str.strip() != "")
        & (addr.astype(str).str.lower() != "nan")
    )
    return set(
        manual_df.loc[mask, "property_id"]
        .astype("string")
        .map(lambda x: str(x).strip())
        .tolist()
    )


# Lines in the July 2011 PDF look roughly like:
# "Backflow Commercial 1107081067 7/8/20117475 J J LEMMON RD 77-B FLATT, WILLIE ..."
# so we allow leading text, optional whitespace between date and address, and
# capture everything up to the Mapsco code (e.g., "77-B").
PERMIT_LINE_PATTERN = re.compile(
    r"(?P<permit>\d{10})\s+"
    r"(?P<issued>\d{1,2}/\d{1,2}/\d{4})\s*"
    r"(?P<address>.+?)\s+\d{1,3}-[A-Z0-9]+\b",
)


def parse_pdf_lines(
    lines: Iterable[str],
    target_ids: Set[str],
    skip_ids: Set[str],
) -> List[dict]:
    """Parse lines from a single PDF page and extract address rows."""
    rows: List[dict] = []

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        match = PERMIT_LINE_PATTERN.search(line)
        if not match:
            continue

        permit = match.group("permit").strip()
        if permit not in target_ids or permit in skip_ids:
            continue

        address = match.group("address").strip()
        if not address:
            continue

        rows.append(
            {
                "property_id": permit,
                "address": address,
                "city": "Dallas",
                "state": "TX",
                "zip": "",
            }
        )

    return rows


def parse_pdf_file(
    pdf_path: Path,
    target_ids: Set[str],
    skip_ids: Set[str],
    use_llm_fallback: bool = False,
) -> List[dict]:
    """Extract permit address rows from a single PDF file."""
    if pdfplumber is None:
        raise RuntimeError("pdfplumber is required. Install with: pip install pdfplumber")

    rows: List[dict] = []
    found_ids: Set[str] = set()

    with pdfplumber.open(pdf_path) as pdf:
        full_text_chunks: List[str] = []
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue
            full_text_chunks.append(text)
            page_lines = text.splitlines()
            page_rows = parse_pdf_lines(page_lines, target_ids, skip_ids)
            rows.extend(page_rows)
            for r in page_rows:
                found_ids.add(str(r.get("property_id", "")).strip())

    # Optional LLM fallback: for any target IDs we still have not found
    # in this PDF, ask the model to extract addresses.
    remaining_for_pdf = (target_ids - skip_ids) - found_ids
    if use_llm_fallback and remaining_for_pdf and full_text_chunks and is_configured():
        try:
            llm_rows = llm_extract_addresses_from_text(
                "\n".join(full_text_chunks),
                remaining_for_pdf,
                context_hint=f"PDF file: {pdf_path.name}",
            )
            rows.extend(llm_rows)
        except Exception as exc:
            # Fail-soft: log and continue with regex-only extraction.
            print(f"LLM fallback failed for {pdf_path}: {summarize_exception(exc)}")

    return rows


def parse_all_pdfs(
    pdf_dir: Path,
    target_ids: Set[str],
    skip_ids: Set[str],
    use_llm_fallback: bool = False,
) -> pd.DataFrame:
    """Walk all PDFs in pdf_dir and return extracted rows as a DataFrame."""
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    all_rows: List[dict] = []
    for entry in sorted(pdf_dir.iterdir()):
        if entry.is_file() and entry.suffix.lower() == ".pdf":
            rows = parse_pdf_file(entry, target_ids, skip_ids, use_llm_fallback=use_llm_fallback)
            all_rows.extend(rows)

    if not all_rows:
        return pd.DataFrame(columns=["property_id", "address", "city", "state", "zip"])

    df = pd.DataFrame(all_rows)
    df["property_id"] = df["property_id"].astype("string")
    df["zip"] = df["zip"].astype("string")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Dallas 2011 permit addresses from PDF reports into manual_property_enrichment.csv."
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        default="warranty.duckdb",
        help="DuckDB path (reserved for future use; not required for PDF parsing).",
    )
    parser.add_argument(
        "--leads-csv",
        dest="leads_csv",
        default=Path("data") / "warranty_leads_dallas_top100_refreshed.csv",
        help="CSV with target property_id values (default: data/warranty_leads_dallas_top100_refreshed.csv).",
    )
    parser.add_argument(
        "--pdf-dir",
        dest="pdf_dir",
        default=Path("data") / "dallas_permit_pdfs",
        help="Directory containing Dallas permit PDF files.",
    )
    parser.add_argument(
        "--use-llm-fallback",
        action="store_true",
        help=(
            "Use an LLM to attempt address extraction when regex parsing fails "
            "for a target permit ID (requires OPENAI_API_KEY and openai package)."
        ),
    )
    parser.add_argument(
        "--out-csv",
        dest="out_csv",
        default=Path("data") / "manual_property_enrichment.csv",
        help="Output CSV path for manual property enrichment.",
    )
    args = parser.parse_args()

    leads_path = Path(args.leads_csv)
    pdf_dir = Path(args.pdf_dir)
    out_csv = Path(args.out_csv)

    target_ids = load_target_property_ids(leads_path)
    print(f"Loaded {len(target_ids)} target property_ids from {leads_path}")

    manual_df = load_manual_enrichment(out_csv)
    existing_ids = ids_with_existing_addresses(manual_df)
    already_enriched = existing_ids & target_ids
    print(f"{len(already_enriched)} target IDs already have manual addresses.")

    remaining_ids = target_ids - existing_ids
    print(f"{len(remaining_ids)} target IDs still need addresses from PDFs.")

    if not remaining_ids:
        print("No remaining IDs to enrich from PDFs. Nothing to do.")
        return

    pdf_df = parse_all_pdfs(pdf_dir, remaining_ids, existing_ids, use_llm_fallback=args.use_llm_fallback)
    print(f"Extracted {len(pdf_df)} address rows from PDFs.")

    if pdf_df.empty:
        print("No new addresses found in PDFs. Exiting without modifying manual enrichment CSV.")
        return

    # Merge new rows into manual enrichment
    combined = pd.concat([manual_df, pdf_df], ignore_index=True)
    combined = (
        combined.sort_values(by=["property_id"])
        .drop_duplicates(subset=["property_id"], keep="last")
        .reset_index(drop=True)
    )

    out_dir = out_csv.parent
    if out_dir and not out_dir.exists():
        os.makedirs(out_dir, exist_ok=True)

    combined.to_csv(out_csv, index=False)

    # Summary of remaining gaps
    combined_ids_with_addr = ids_with_existing_addresses(combined)
    still_missing = target_ids - combined_ids_with_addr

    print(f"Saved updated manual enrichment to {out_csv}")
    print(f"Total property_ids in manual enrichment: {combined.shape[0]}")
    print(f"After PDF pass, {len(still_missing)} target IDs still have no address.")


if __name__ == "__main__":
    main()


def llm_extract_addresses_from_text(
    pdf_text: str,
    permit_ids: Set[str],
    context_hint: str | None = None,
) -> List[dict]:
    """
    Use an LLM to extract addresses for the given permit IDs from raw PDF text.

    Returns a list of dicts with keys: property_id, address, city, state, zip.
    """
    if not is_configured():
        raise LLMNotConfiguredError("LLM not configured; cannot use LLM PDF fallback.")

    if not permit_ids or not pdf_text.strip():
        return []

    ids_sorted = sorted(permit_ids)
    hint = f" ({context_hint})" if context_hint else ""

    system_prompt = (
        "You are helping extract Dallas 2011 building permit mailing addresses from OCR'd PDF text.\n"
        "Given raw text for a PDF report and a list of target permit numbers, you must find the\n"
        "best mailing address for each target permit. Assume city is Dallas and state is TX when\n"
        "not explicitly present. Use ZIP codes from the text when you can find them; otherwise, leave\n"
        "zip as an empty string.\n"
    )

    user_prompt = (
        f"PDF text{hint}:\n\n"
        f"{pdf_text[:15000]}\n\n"  # safety: truncate very long pages
        "Target permit numbers:\n"
        + ", ".join(ids_sorted)
        + "\n\n"
        "Return a JSON object with a single key 'rows', whose value is a list of objects:\n"
        '{ "property_id": "...", "address": "...", "city": "Dallas", "state": "TX", "zip": "" }\n'
        "Only include rows for permit numbers you can confidently match in the text."
    )

    resp = call_json_llm(system_prompt, user_prompt)
    raw_rows = resp.get("rows") or []
    results: List[dict] = []
    for item in raw_rows:
        pid = str(item.get("property_id", "")).strip()
        if not pid or pid not in permit_ids:
            continue
        addr = str(item.get("address", "")).strip()
        if not addr:
            continue
        results.append(
            {
                "property_id": pid,
                "address": addr,
                "city": str(item.get("city", "Dallas") or "Dallas"),
                "state": str(item.get("state", "TX") or "TX"),
                "zip": str(item.get("zip", "") or ""),
            }
        )
    return results
