"""
add_search_urls.py

LEGACY: helper for the legacy Apollo/open-source contact enrichment path.
Superseded by the Clay-based enrichment pipeline but kept for reference.

One-off helper to add a search_url column to owners_for_apollo.csv
for well-known national / regional owners where the website is
unambiguous. Other rows are left with an empty search_url for you
to fill in or enrich via other tools.
"""

from __future__ import annotations

import csv
from pathlib import Path


MAPPING: dict[str, str] = {
    "CINTAS": "https://www.cintas.com/",
    "GOYA FOODS": "https://www.goya.com/",
    "FRITO LAY": "https://www.fritolay.com/",
    "FLORIDA COCA COLA BOTTLING": "https://www.coca-cola.com/",
    "GREYHOUND LINES": "https://www.greyhound.com/",
    "TARGET": "https://www.target.com/",
    "WAL MART STORES EAST": "https://www.walmart.com/",
    "SALVATION ARMY": "https://www.salvationarmyusa.org/",
    "ORLANDO HEALTH": "https://www.orlandohealth.com/",
    "ORLANDO REGIONAL HEALTHCARE SYSTEM": "https://www.orlandohealth.com/",
    "CITY OF ORLANDO": "https://www.orlando.gov/",
    "ORANGE COUNTY BCC": "https://www.orangecountyfl.net/",
    "TRINITY BROADCASTING OF FLORIDA": "https://www.tbn.org/",
    "PROLOGIS EXCHANGE BELTWAY BLDG": "https://www.prologis.com/",
    "UNITED DOMINION REALTY TRUST": "https://www.udr.com/",
    "CAMDEN OPERATING L P": "https://www.camdenliving.com/",
    "WEINGARTEN NOSTAT": "https://www.weingarten.com/",
    "DR PHILLIPS": "https://www.drphillips.org/",
    "MCLANE FOODSERVICE": "https://www.mclaneco.com/",
    "SUDDATH RELOCATION SYSTMS OF ORL IN": "https://suddath.com/",
    "COALITION FOR THE HOMELESS OF ORLAN": "https://www.centralfloridahomeless.org/",
    "FIRST UNITED METHODIST CHURCH": "https://fumcorlando.org/",
    "DIOCESE OF ORLANDO": "https://www.orlandodiocese.org/",
    "FLORIDA CONFERENCE ASSN OF SEVENTH": "https://floridaconference.com/",
}


def main() -> None:
    path = Path("owners_for_apollo.csv")
    text = path.read_text(encoding="utf-8")

    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    if "search_url" not in fieldnames:
        fieldnames.append("search_url")

    for row in rows:
        key = (row.get("owner_group_key") or "").strip()
        if "search_url" not in row or row["search_url"] is None:
            row["search_url"] = ""
        if key in MAPPING and not row["search_url"]:
            row["search_url"] = MAPPING[key]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()
