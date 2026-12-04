# WordPress Collector

Collected 2026-11-12 by [`../scripts/wordpress.py`](../scripts/wordpress.py) and [`../scripts/wordpress-print.mjs`](../scripts/wordpress-print.mjs).

- **Window:** 2026-04-29 through 2026-11-11 (via each site's `/wp-json/wp/v2/posts` API).
- **Rule:** Print every post to PDF (headless Chromium) and download every linked PDF/Office document (deduplicated per URL per site).
- **Collected (272 files):**
  - `wilson.seattle.gov` (Mayor): 68 posts, 30 linked PDFs
  - `council.seattle.gov` (City Council): 109 posts, 35 linked PDFs
  - `greenspace.seattle.gov` (OSE): 23 posts, 7 linked PDFs
- **Failures / exclusions:** 3 document links failed (1 Sound Transit HTTP 500, 1 internal SharePoint sign-in, 1 removed Legistar file); 8 unlinked media-library PDFs excluded.
- **Post-collection removals:** 5 scanned PDFs with no extractable text were removed from `corpus/` (records retained in `records.jsonl`).
