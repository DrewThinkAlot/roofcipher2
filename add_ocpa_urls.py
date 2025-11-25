"""
add_ocpa_urls.py

Helper to add an ocpa_url column to an owners CSV (historically
owners_for_apollo.csv). You can also adapt this to owners_for_clay.csv
if you prefer to drive OCPA enrichment from the Clay-oriented owner export.

This does NOT try to guess parcel-specific URLs for you (the OCPA site
is a JavaScript app and the URL patterns are not trivial to infer
without manual inspection). The goal here is to wire in the column so
you can:

- Manually paste in parcel detail URLs for high-value owners, or
- Later add your own logic to generate those URLs.

The ocpa_owner_spider.py script will only attempt to scrape rows where
ocpa_url is non-empty.
"""

from __future__ import annotations

import csv
from pathlib import Path


def main() -> None:
    path = Path("owners_for_apollo.csv")
    text = path.read_text(encoding="utf-8")

    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    if "ocpa_url" not in fieldnames:
        fieldnames.append("ocpa_url")

    for row in rows:
        if "ocpa_url" not in row or row["ocpa_url"] is None:
            row["ocpa_url"] = ""

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()
