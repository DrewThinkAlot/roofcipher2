"""
owners_contacts_spider.py

LEGACY: superseded by the Clay-based enrichment pipeline.
This Scrapy spider is kept as an example/template for open-source-only
enrichment experiments and backwards compatibility.

Simple Scrapy spider that turns an owners CSV into a contacts CSV suitable
for duckdb_enrichment.py. This is a template you can adapt to whatever
public data source you want to crawl.

Expected input CSV (owners_for_apollo.csv or similar) with columns such as:
- owner_group_key
- owner_name
- search_url (optional, direct link to a page about the owner)

You can either supply a column that already holds a URL for each owner
or a url_template argument that will be formatted with:
  {owner_name}  raw name
  {owner_query} URL-encoded name

Example usage with a template search URL:
  scrapy runspider owners_contacts_spider.py \
      -a owners_csv=owners_for_apollo.csv \
      -a url_template="https://example.com/search?q={owner_query}" \
      -o contacts_open_source.csv

Example usage when your CSV already has a search_url column:
  scrapy runspider owners_contacts_spider.py \
      -a owners_csv=owners_for_apollo.csv \
      -a search_url_column=search_url \
      -o contacts_open_source.csv
"""

from __future__ import annotations

import csv
import re
import urllib.parse

import scrapy


class OwnerContactsSpider(scrapy.Spider):
    name = "owner_contacts"

    def __init__(
        self,
        owners_csv: str = "owners_for_apollo.csv",
        url_template: str | None = None,
        search_url_column: str | None = None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.owners_csv = owners_csv
        self.url_template = url_template
        self.search_url_column = search_url_column
        self._visited_urls: set[str] = set()

    def start_requests(self):
        with open(self.owners_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                owner_key = (row.get("owner_group_key") or "").strip()
                owner_name = (row.get("owner_name") or "").strip()
                if not owner_key and not owner_name:
                    continue

                if self.search_url_column and row.get(self.search_url_column):
                    url = row[self.search_url_column]
                elif self.url_template:
                    query = urllib.parse.quote_plus(owner_name)
                    url = self.url_template.format(owner_name=owner_name, owner_query=query)
                else:
                    continue

                if not url:
                    continue

                self._visited_urls.add(url)

                yield scrapy.Request(
                    url=url,
                    callback=self.parse,
                    cb_kwargs={
                        "owner_group_key": owner_key,
                        "company_name": owner_name,
                    },
                )

    def parse(self, response, owner_group_key: str, company_name: str):
        # Extract any contacts on the main page.
        yield from self.extract_contacts(response, owner_group_key, company_name)

        # Also follow obvious "Contact" pages on the same domain.
        base = urllib.parse.urlparse(response.url)
        contact_links = response.css("a::attr(href)").getall()
        for href in contact_links:
            if not href:
                continue
            text = "".join(
                response.css(f'a[href="{href}"]::text').getall()
            ).strip().lower()
            if "contact" not in text and "contact" not in href.lower():
                continue

            full_url = urllib.parse.urljoin(response.url, href)
            parts = urllib.parse.urlparse(full_url)
            if parts.netloc != base.netloc:
                continue
            if full_url in self._visited_urls:
                continue

            self._visited_urls.add(full_url)

            yield scrapy.Request(
                url=full_url,
                callback=self.parse_contact_page,
                cb_kwargs={
                    "owner_group_key": owner_group_key,
                    "company_name": company_name,
                },
            )

    def parse_contact_page(self, response, owner_group_key: str, company_name: str):
        yield from self.extract_contacts(response, owner_group_key, company_name)

    def extract_contacts(self, response, owner_group_key: str, company_name: str):
        def clean_phone(raw: str | None) -> str | None:
            if not raw:
                return None
            s = raw.strip()
            # Strip everything except digits and plus
            digits = re.sub(r"[^\d]", "", s)
            # Basic sanity: require at least 10 digits and not an absurd length
            if len(digits) < 10 or len(digits) > 15:
                return None
            return s

        email = None
        mailto_link = response.css('a[href^="mailto:"]::attr(href)').get()
        if mailto_link:
            email = mailto_link.split("mailto:", 1)[-1].split("?", 1)[0].strip()

        phone = None
        tel_link = response.css('a[href^="tel:"]::attr(href)').get()
        if tel_link:
            phone = tel_link.split("tel:", 1)[-1].strip()
        else:
            match = re.search(r"(\+?\d[\d\-\s().]{7,}\d)", response.text)
            if match:
                phone = match.group(1).strip()

        phone = clean_phone(phone)

        if email or phone:
            yield {
                "owner_group_key": owner_group_key,
                "company_name": company_name,
                "contact_name": "",
                "contact_title": "",
                "contact_email": email or "",
                "contact_phone": phone or "",
            }
