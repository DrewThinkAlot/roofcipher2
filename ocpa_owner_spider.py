"""
ocpa_owner_spider.py

Scrapy spider template for enriching owners from the
Orange County Property Appraiser (OCPA) site.

Important notes:
- The OCPA site is a JavaScript (Angular) app. To scrape the
  rendered parcel detail pages reliably you should use
  scrapy-playwright so JavaScript executes.
- This spider assumes you already have, for each owner, a
  direct OCPA parcel URL (e.g. a "Property Details" page)
  stored in your owners CSV. That keeps all the fragile
  "search UI" logic out of the spider and makes it easy to
  swap in a different URL generation method later.

Expected input CSV (owners_for_apollo.csv or similar) with columns:
- owner_group_key
- owner_name
- ocpa_url          (URL of the parcel detail page on ocpafl.org)

Example usage:

    pip install scrapy scrapy-playwright
    playwright install chromium

    scrapy runspider ocpa_owner_spider.py \
        -a owners_csv=owners_for_apollo.csv \
        -a url_column=ocpa_url \
        -o ocpa_owners_enriched.csv

The output CSV will contain, per row:
- owner_group_key
- owner_name
- ocpa_url
- ocpa_parcel_number
- ocpa_owner_name
- ocpa_mailing_address
- ocpa_site_address

Selectors for the OCPA parcel detail page are implemented using
label-based XPaths (look for cells/rows containing text like
"Owner" or "Mailing Address"). You may need to tweak these
to match the current markup of the OCPA site.
"""

from __future__ import annotations

import csv
from typing import Iterable

import scrapy

try:
    from scrapy_playwright.page import PageMethod  # type: ignore[import]
except ImportError:  # pragma: no cover - optional dependency
    PageMethod = None


class OcpaOwnerSpider(scrapy.Spider):
    name = "ocpa_owner"

    custom_settings = {
        # Enable scrapy-playwright for JS rendering when run with `scrapy runspider`.
        "DOWNLOAD_HANDLERS": {
            "http": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
            "https": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
        },
        "TWISTED_REACTOR": "twisted.internet.asyncioreactor.AsyncioSelectorReactor",
        "PLAYWRIGHT_BROWSER_TYPE": "chromium",
        "PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT": 60000,
    }

    def __init__(
        self,
        owners_csv: str = "owners_for_apollo.csv",
        url_column: str = "ocpa_url",
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.owners_csv = owners_csv
        self.url_column = url_column

    def start_requests(self) -> Iterable[scrapy.Request]:
        """
        Yield one request per owner row that has a non-empty ocpa_url.
        """
        with open(self.owners_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                owner_key = (row.get("owner_group_key") or "").strip()
                owner_name = (row.get("owner_name") or "").strip()
                url = (row.get(self.url_column) or "").strip()

                if not url:
                    continue

                meta = {
                    "owner_group_key": owner_key,
                    "owner_name": owner_name,
                    "ocpa_url": url,
                    "playwright": True,
                }

                if PageMethod is not None:
                    meta["playwright_page_methods"] = [
                        PageMethod("wait_for_load_state", "networkidle")
                    ]

                yield scrapy.Request(url=url, callback=self.parse_parcel, meta=meta)

    def parse_parcel(self, response: scrapy.http.Response):
        """
        Parse a single OCPA parcel detail page.

        The selectors here are intentionally defensive and based on
        label text, not CSS classes, so that small markup changes are
        less likely to break the spider. You may need to tweak the
        XPaths based on the current OCPA HTML structure.
        """
        owner_group_key = response.meta.get("owner_group_key", "")
        owner_name = response.meta.get("owner_name", "")
        ocpa_url = response.meta.get("ocpa_url", response.url)

        def extract_labeled_cell(label_substring: str) -> str:
            """
            Find a table row where one cell contains the label text,
            and return text from the last cell in that row.
            """
            xpath = (
                "//tr[td[contains(normalize-space(.), $label)] "
                "or th[contains(normalize-space(.), $label)]]"
                "/td[last()]//text()"
            )
            texts = response.xpath(xpath, label=label_substring).getall()
            return " ".join(t.strip() for t in texts if t.strip())

        parcel_number = extract_labeled_cell("Parcel")
        ocpa_owner_name = extract_labeled_cell("Owner")
        mailing_address = extract_labeled_cell("Mailing Address")
        site_address = extract_labeled_cell("Situs") or extract_labeled_cell("Property Address")

        yield {
            "owner_group_key": owner_group_key,
            "owner_name": owner_name,
            "ocpa_url": ocpa_url,
            "ocpa_parcel_number": parcel_number,
            "ocpa_owner_name": ocpa_owner_name,
            "ocpa_mailing_address": mailing_address,
            "ocpa_site_address": site_address,
        }

