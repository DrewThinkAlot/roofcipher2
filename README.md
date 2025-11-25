## Warranty Leads / Orlando Warranty Hunter

This project generates commercial roofing leads from City of Orlando
permit data using Python and DuckDB, with optional owner-level enrichment
via Clay and OCPA.

### Core workflow (Clay-first)

1. **Build base leads**

   Fetch permits from the City of Orlando Socrata API, identify likely
   expiring commercial roofs, and write both a CSV and a DuckDB table:

   ```bash
   python pipeline_orlando.py build-base
   # outputs:
   # - warranty_leads.csv
   # - DuckDB table warranty_leads in warranty.duckdb
   ```

2. **Export owners for Clay**

   Aggregate the property-level leads into one row per owner_group_key and
   export `owners_for_clay.csv`:

   ```bash
   python pipeline_orlando.py export-owners-for-clay
   # outputs:
   # - owners_for_clay.csv
   # - DuckDB table owners_for_clay (optional)
   ```

   Schema (per row):

   - `owner_group_key` – normalized owner key used for joins
   - `owner_name` – representative owner name
   - `num_properties` – count of expiring-roof properties in the group
   - `sample_address` – example address from the group
   - `city`, `state`
   - `max_roof_age`, `avg_roof_age`
   - `lead_score_max`
   - `owner_group_size`

3. **Enrich in Clay (manual step)**

   - Upload `owners_for_clay.csv` into Clay.
   - Preserve `owner_group_key` exactly (no transforms).
   - Use Clay to find 1–3 decision makers per owner (Facilities / Property /
     Asset Manager / Maintenance Director / Owner/Principal) and enrich them
     with email + phone.
   - Export a file named `clay_contacts_enriched.csv` with at least:
     - `owner_group_key`
     - `contact_name_1`, `contact_title_1`, `contact_email_1`, `contact_phone_1`
     - `contact_name_2`, `contact_title_2`, `contact_email_2`, `contact_phone_2`
     - `contact_name_3`, `contact_title_3`, `contact_email_3`, `contact_phone_3`
     - (any extra columns are fine; they will be passed through)

   There is a concrete template in `clay_contacts_enriched_example.csv`
   you can use as a reference when mapping fields in Clay.

4. **Merge Clay contacts back into leads**

   Join Clay contacts onto the property-level leads in DuckDB by
   `owner_group_key` and export an enriched CSV:

   ```bash
   python pipeline_orlando.py merge-clay
   # outputs:
   # - warranty_leads_enriched.csv
   # - DuckDB table warranty_leads_enriched
   ```

5. **Optional: OCPA enrichment**

   After scraping OCPA into `ocpa_owners_enriched.csv`, you can merge those
   fields on top of either the base leads or the Clay-enriched leads (the
   pipeline auto-detects and prefers `warranty_leads_enriched` when present):

   ```bash
   python pipeline_orlando.py merge-ocpa
   # outputs:
   # - warranty_leads_ocpa.csv
   # - DuckDB table warranty_leads_ocpa
   ```

6. **Optional: NLP enrichment**

   If `spacy_enrich.py` and a spaCy model are available, you can run the NLP
   layer to pick primary contacts / summaries:

   ```bash
   python pipeline_orlando.py nlp
   # outputs:
   # - warranty_leads_nlp.csv
   # - DuckDB table warranty_leads_nlp
   ```

### Legacy enrichment paths

The following scripts are **legacy** and superseded by the Clay-based
workflow, but are kept for reference and experiments:

- `prepare_owners_for_apollo.py`
- `apollo_merge.py`
- `duckdb_enrichment.py`
- `owners_contacts_spider.py`
- `add_search_urls.py`

These all revolve around Apollo.io or open-source-only contact enrichment
via `contacts_open_source.csv`. The recommended, supported path for contacts
is now the Clay-based workflow described above.

## Dallas ML pipeline

Dallas uses an ML-heavy flow driven by DuckDB tables and the scripts under
`ml/`. Run everything with one command:

```bash
python pipeline_dallas.py --db warranty.duckdb
# adds --run-anomalies to score odd permits
# adds --export-clay to write dallas_properties_for_clay.csv
# adds --with-llm to run LLM-powered triage and lead review
```

Key steps performed:
1. `ml/property_roof_risk.py` builds `properties_roof_risk` (age/risk per property).
2. `ml/job_value_model.py` fits/updates `expected_roof_job_value` and logs metrics.
3. `ml/geo_aggregates.py` builds ZIP-level scores (`geo_roof_summary`).
4. `ml/build_dallas_leads.py` writes `warranty_leads_dallas_ml.csv` + DuckDB table.
5. Optional QC: `ml/permit_anomalies.py` populates `permits_anomalies`.
6. Optional export: `ml/dallas_properties_for_clay.py` for Clay enrichment.
7. Optional LLM layer (when `--with-llm` is set):
   - `ml/scripts/llm_data_quality_triage.py` annotates permits with
     `needs_review`, `needs_review_reason`, `roof_label_llm`,
     `project_topic_llm`, `llm_triage_confidence` in
     `permits_dallas_scored_triaged`.
   - `ml/enrich_dallas_leads.py` is rerun to join triage flags onto
     `warranty_leads_dallas_ml_enriched` at the `property_id` level.
   - `ml/scripts/lead_review_report.py` writes
     `data/lead_review_report.csv` with per-lead review flags.

### Enabling LLM-powered enhancements (Dallas)

LLM features are **optional** and disabled by default. To enable them:

1. Install the OpenAI client:

   ```bash
   pip install openai
   ```

2. Set environment variables for your model and key (example):

   ```bash
   # PowerShell
   $env:OPENAI_API_KEY = "<your_api_key>"
   $env:OPENAI_MODEL = "gpt-5-mini"  # or your preferred model name
   ```

3. Run the Dallas pipeline with the LLM flag:

   ```bash
   python pipeline_dallas.py --db warranty.duckdb --with-llm
   ```

This will keep all core numeric modeling the same, while adding:

- LLM-based PDF address fallback in
  `ml/scripts/extract_dallas_2011_pdf_addresses.py` when
  `--use-llm-fallback` is passed.
- LLM-based data-quality triage and richer text semantics for permits,
  surfaced on both the permit tables and the final Dallas lead CSVs.

### Add DCAD valuations

1. Download the DCAD “Certified Data Files with Supplemental Changes” ZIPs (e.g., `DCAD2025_CURRENT.ZIP`).
2. Run the ingestion script with the downloaded paths:

```bash
python -m ml.ingest_dcad --db warranty.duckdb \
  --zip ~/Downloads/DCAD2023_CURRENT.ZIP \
  --zip ~/Downloads/DCAD2024_CURRENT.ZIP \
  --zip ~/Downloads/DCAD2025_CURRENT.ZIP
```

This creates a `dcad_properties` DuckDB table and updates `properties_roof_risk`
with `dcad_*` columns plus appraisal-derived `expected_roof_job_value`.
After ingestion, rerun `python -m ml.build_dallas_leads --db warranty.duckdb`
or `pipeline_dallas.py --force` to refresh `warranty_leads_dallas_ml.csv`.

### Success metrics to track
- Roof classifier precision/recall on hold-out (`reports/roof_model_report.json`).
- % of leads in target roof-age band (12–25 yrs).
- Median/mean `expected_roof_job_value` of top-N leads.
- Manual feedback (good/bad/closed-won) keyed by `property_id` or `permit_number`.

### Clay enrichment for Dallas
1) Run `python ml/dallas_properties_for_clay.py --db warranty.duckdb`.
2) Upload `dallas_properties_for_clay.csv` to Clay; keep `property_id` intact.
3) Export enriched contacts keyed by `property_id` and merge back (custom script or
   DuckDB join) to align with `warranty_leads_dallas_ml`.

## Tooling

- `make dallas-ml` — run the Dallas ML pipeline (env override: `DB`).
- `make train-roof-model` — retrain the roof classifier.
- `make test` — run pytest for core helpers.

### QC and permit refresh helpers

- `python -m ml.address_coverage_report --db warranty.duckdb`  
  Summarizes address / normalized_address / DCAD / job-value coverage for
  key Dallas tables and writes `data/address_coverage_report.csv`.

- `python -m ml.refresh_dallas_permits --db warranty.duckdb --min-year 2011`  
  Pulls fresh Dallas permits from Socrata and rebuilds the
  `permits_dallas_all` table using the shared normalization layer.
