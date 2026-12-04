# School District Collector

Collected 2026-11-12 by [`../scripts/school-district.py`](../scripts/school-district.py) and [`../scripts/school-district-print.mjs`](../scripts/school-district-print.mjs).

- **Sources:** Seattle Public Schools (`www.seattleschools.org`), Diligent board portal, and SharePoint meeting archive.
- **Window:** 2026-04-29 through 2026-11-11.
- **Collected (374 files initially):**
  - **News (78):** All English news posts printed to PDF (10 translated copies excluded).
  - **Board portal (175):** Agendas, packets, minutes, and linked documents across 18 meetings (Aug 26 – Nov 9).
  - **Pre-portal archive (119):** 12 meeting page prints and 107 linked SharePoint files (Apr 29 – Aug 19).
  - **Named items (2):** 2026–27 budget book PDF and Culinary Services page print.
- **Failures / exclusions:** 2 SharePoint student-art images returned HTTP 502; 8 page prints had blocked Vimeo embeds (page text intact).
- **Post-collection removals:** 2 files over 100 MB removed (`removed.jsonl`), plus 1 `.jpg` and 1 80.9 MB PDF removed from `corpus/` (leaving 370 files; records retained in `records.jsonl`).
