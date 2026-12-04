# Legistar Bills Collector

Collected 2026-11-12 by [`../scripts/legistar-bills.py`](../scripts/legistar-bills.py) and [`../scripts/legistar-bills-print.mjs`](../scripts/legistar-bills-print.mjs).

- **Source:** Seattle Legistar (`seattle.legistar.com`, `webapi.legistar.com/v1/seattle`, `legistar2.granicus.com`).
- **Rule:** For five named Council bills, collect every API attachment (original uploads), every Legislation Text version PDF, and a Chromium print of each bill page.
- **Collected (86 files, 0 failures):**
  - CB 121240 (Ord. 127481, FEPP levy plan): 30 attachments, 1 version text, 1 page print
  - CB 121253 (Ord. 127496, 2026 mid-year supplemental): 24 attachments, 3 version texts, 1 page print
  - CB 121116 (Ord. 127362, 2026 budget): 11 attachments, 1 version text, 1 page print
  - CB 121337 (2026 year-end supplemental): 7 attachments, 1 version text, 1 page print
  - CB 121320 (2026 year-end bill): 2 attachments, 1 version text, 1 page print
- **Post-collection removals:** 4 files removed from `corpus/` (3 scanned affidavits with no extractable text and 1 `.xlsx` unsupported by r3trace), leaving 82 files (records retained in `records.jsonl`).
