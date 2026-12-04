"""Collector `legistar-meetings`: Seattle City Council minutes and Select Budget Committee documents.

Rule, applied to the Legistar Web API for seattle.legistar.com (files on legistar2.granicus.com):
  (a) every event dated 2026-04-29 through 2026-11-11: its posted minutes file (EventMinutesFile);
  (b) every attachment of every agenda item of every Select Budget Committee event in that window,
      plus all attachments of CF 314555, Inf 3021 and Inf 2956; attachments of the five bills that
      collector `legistar-bills` covers are skipped.

Run (resumable; files already saved with the recorded size and sha256 are not fetched again):
  uv run --no-project --with requests python -I legistar-meetings.py [phase ...]
Phases: list, items (budget-session listings only), minutes, budget, named, all (default); verify alone checks saved files
(needs `--with pypdf`).
"""

import hashlib
import json
import logging
import re
import sys
import time
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urlparse

import requests

WINDOW_START = "2026-04-29"
WINDOW_END = "2026-11-11"
API = "https://webapi.legistar.com/v1/seattle"
PAGE_SIZE = 100
MIN_SECONDS_BETWEEN_REQUESTS = 1.6
RETRY_PAUSE_SECONDS = 15
MAX_ATTEMPTS = 3
TIMEOUT_SECONDS = 180
SLUG_MAX = 60
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
SELECT_BUDGET_BODY = "Select Budget Committee"
SKIPPED_BILLS = {"CB 121240", "CB 121253", "CB 121116", "CB 121337", "CB 121320"}
NAMED_MATTERS = {
    "CF 314555": "budget book",
    "Inf 3021": "balancing package",
    "Inf 2956": "budget office presentation",
}
BLOCK_STATUSES = {403, 429}
RETRY_STATUSES = {500, 502, 503, 504}
MAGIC = {".pdf": b"%PDF", ".docx": b"PK", ".xlsx": b"PK", ".pptx": b"PK"}

FULL = Path(__file__).resolve().parents[2]
MEETINGS_DIR = FULL / "corpus/city-council/meetings"
BUDGET_DIR = FULL / "corpus/city-council/budget"
OUT = FULL / "_collect/legistar-meetings"
API_DIR = OUT / "api"
RECORDS = OUT / "records.jsonl"
REQUESTS_LOG = OUT / "requests.tsv"
FAILURES = OUT / "failures.jsonl"
INVENTORY = OUT / "inventory.json"

log = logging.getLogger("legistar-meetings")
session = requests.Session()
session.headers["User-Agent"] = USER_AGENT
last_request_at: dict[str, float] = {}
blocked_hosts: dict[str, str] = {}
saved_this_run: dict[str, str] = {}
budget_names_taken: set[str] = set()


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_request(url: str, status: str, size: int) -> None:
    with REQUESTS_LOG.open("a") as f:
        f.write(f"{utc_now()}\t{url}\t{status}\t{size}\n")


def record_failure(url: str, reason: str, context: dict) -> None:
    with FAILURES.open("a") as f:
        f.write(
            json.dumps({"time": utc_now(), "url": url, "reason": reason, **context})
            + "\n"
        )
    log.warning("failed %s: %s", url, reason)


def get(url: str) -> requests.Response | None:
    """One polite GET: one request at a time, MIN_SECONDS_BETWEEN_REQUESTS per host, logged."""
    host = urlparse(url).hostname
    if host in blocked_hosts:
        return None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        wait = (
            last_request_at.get(host, 0)
            + MIN_SECONDS_BETWEEN_REQUESTS
            - time.monotonic()
        )
        if wait > 0:
            time.sleep(wait)
        try:
            response = session.get(url, timeout=TIMEOUT_SECONDS)
        except requests.RequestException as error:
            last_request_at[host] = time.monotonic()
            log_request(url, f"error:{type(error).__name__}", 0)
            log.warning("attempt %d of %s raised %s", attempt, url, error)
            time.sleep(RETRY_PAUSE_SECONDS)
            continue
        last_request_at[host] = time.monotonic()
        log_request(url, str(response.status_code), len(response.content))
        if response.status_code in BLOCK_STATUSES or looks_like_bot_check(response):
            blocked_hosts[host] = f"{response.status_code} on {url}"
            log.error(
                "host %s blocked us (%s); stopping that part",
                host,
                response.status_code,
            )
            return response
        if response.status_code in RETRY_STATUSES and attempt < MAX_ATTEMPTS:
            time.sleep(RETRY_PAUSE_SECONDS)
            continue
        return response
    return None


def looks_like_bot_check(response: requests.Response) -> bool:
    if "html" not in response.headers.get("Content-Type", ""):
        return False
    text = response.text[:5000].lower()
    return "captcha" in text or "are you a robot" in text or "access denied" in text


def api_json(path: str, cache_name: str):
    """GET an API path, keeping the raw response in api/; a cached response is reused on resume."""
    cache = API_DIR / cache_name
    url = f"{API}/{path}"
    if cache.exists():
        return json.loads(cache.read_bytes()), url
    response = get(url)
    if response is None or response.status_code != 200:
        status = "blocked or no response" if response is None else response.status_code
        record_failure(url, f"API status {status}", {"phase": "api"})
        return None, url
    cache.write_bytes(response.content)
    return response.json(), url


def odata(path: str, **params: str) -> str:
    query = "&".join(
        f"${key}={quote(value, safe=chr(39) + ',')}" for key, value in params.items()
    )
    return f"{path}?{query}"


def slugify(text: str, limit: int = SLUG_MAX) -> str:
    text = re.sub(r"['\u2019]", "", text)
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    if len(slug) > limit:
        slug = slug[:limit].rsplit("-", 1)[0]
    return slug


def extension(url: str) -> str:
    return Path(urlparse(url).path).suffix.lower()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_records() -> dict[str, dict]:
    if not RECORDS.exists():
        return {}
    records = [
        json.loads(line) for line in RECORDS.read_text().splitlines() if line.strip()
    ]
    return {record["source_url"]: record for record in records}


def write_records(records: dict[str, dict]) -> None:
    tmp = RECORDS.with_suffix(".tmp")
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values())
    )
    tmp.replace(RECORDS)


def file_matches(record: dict) -> bool:
    path = FULL / record["file"]
    if not path.exists() or path.stat().st_size != record["bytes"]:
        return False
    return sha256(path.read_bytes()) == record["sha256"]


def download(url: str, dest: Path, meta: dict, records: dict[str, dict]) -> dict | None:
    """Save url to dest byte-for-byte and record it.

    A file already saved with the recorded size and sha256 is not fetched again; if the naming rule
    now gives it another name, it is moved there.
    """
    existing = records.get(url)
    if existing and file_matches(existing):
        return update_saved(existing, dest, meta, records)
    response = get(url)
    if response is None or response.status_code != 200:
        status = "blocked or no response" if response is None else response.status_code
        record_failure(url, f"status {status}", meta)
        return None
    data = response.content
    expected_length = response.headers.get("Content-Length")
    if expected_length and int(expected_length) != len(data):
        record_failure(url, f"truncated: {len(data)} of {expected_length} bytes", meta)
        return None
    magic = MAGIC.get(dest.suffix)
    if magic and not data.startswith(magic):
        record_failure(
            url, f"content is not {dest.suffix} (starts {data[:20]!r})", meta
        )
        return None
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    record = {
        "file": str(dest.relative_to(FULL)),
        **meta,
        "source_url": url,
        "bytes": len(data),
        "sha256": sha256(data),
        "fetched_at": utc_now(),
    }
    records[url] = record
    write_records(records)
    log.info("saved %s (%d bytes)", record["file"], len(data))
    return record


def update_saved(
    record: dict, dest: Path, meta: dict, records: dict[str, dict]
) -> dict:
    current = FULL / record["file"]
    if current != dest:
        if dest.exists():
            log.error("cannot move %s: %s exists", record["file"], dest.name)
            return record
        current.rename(dest)
        log.info("moved %s -> %s", record["file"], dest.name)
    kept = {key: record[key] for key in ("source_url", "bytes", "sha256", "fetched_at")}
    updated = {"file": str(dest.relative_to(FULL)), **meta, **kept}
    if updated != record:
        records[record["source_url"]] = updated
        write_records(records)
    return updated


def list_events() -> list[dict]:
    api_json("bodies", "bodies.json")
    date_filter = (
        f"EventDate ge datetime'{WINDOW_START}' and EventDate le datetime'{WINDOW_END}'"
    )
    events: list[dict] = []
    skip = 0
    while True:
        path = odata(
            "events",
            filter=date_filter,
            orderby="EventDate,EventId",
            top=str(PAGE_SIZE),
            skip=str(skip),
        )
        page, _ = api_json(path, f"events_skip{skip:04d}.json")
        if page is None:
            raise SystemExit("event listing failed; see failures.jsonl")
        events.extend(page)
        if len(page) < PAGE_SIZE:
            return events
        skip += PAGE_SIZE


def events_found_on(skip: int) -> str:
    date_filter = (
        f"EventDate ge datetime'{WINDOW_START}' and EventDate le datetime'{WINDOW_END}'"
    )
    return f"{API}/" + odata(
        "events",
        filter=date_filter,
        orderby="EventDate,EventId",
        top=str(PAGE_SIZE),
        skip=str(skip),
    )


def minutes_names(events: list[dict]) -> dict[int, str]:
    """File name per event with posted minutes: YYYY-MM-DD_<body-slug>_minutes.<ext>, unique in the folder."""
    names: dict[int, str] = {}
    taken: dict[str, list[int]] = {}
    for event in events:
        if not event["EventMinutesFile"]:
            continue
        name = f"{event['EventDate'][:10]}_{slugify(event['EventBodyName'])}_minutes{extension(event['EventMinutesFile'])}"
        names[event["EventId"]] = name
        taken.setdefault(name, []).append(event["EventId"])
    by_id = {event["EventId"]: event for event in events}
    for event_ids in (ids for ids in taken.values() if len(ids) > 1):
        for event_id in event_ids:
            event = by_id[event_id]
            suffix = f"-{event_id}"
            body_slug = slugify(event["EventBodyName"], SLUG_MAX - len(suffix)) + suffix
            names[event_id] = (
                f"{event['EventDate'][:10]}_{body_slug}_minutes{extension(event['EventMinutesFile'])}"
            )
    return names


def collect_minutes(events: list[dict], records: dict[str, dict]) -> None:
    names = minutes_names(events)
    for index, event in enumerate(events):
        url = event["EventMinutesFile"]
        if not url:
            continue
        date = event["EventDate"][:10]
        meta = {
            "title": f"Minutes: {event['EventBodyName'].strip()}, {date}",
            "date": date,
            "date_kind": "meeting",
            "found_on": events_found_on(index - index % PAGE_SIZE),
            "kind": "minutes",
            "body": event["EventBodyName"].strip(),
            "event_id": event["EventId"],
            "matter_file": None,
        }
        download(url, MEETINGS_DIR / names[event["EventId"]], meta, records)


def budget_path(date: str, label: str, ext: str) -> Path:
    """YYYY-MM-DD_<slug>.<ext>, unique among this run's budget files."""
    slug = slugify(label)
    counter = 2
    while f"{date}_{slug}{ext}" in budget_names_taken:
        suffix = f"-{counter}"
        slug = slugify(label, SLUG_MAX - len(suffix)) + suffix
        counter += 1
    budget_names_taken.add(f"{date}_{slug}{ext}")
    return BUDGET_DIR / f"{date}_{slug}{ext}"


def letters_only(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", slugify(text))


def document_label(matter_file: str | None, name: str, heading: str) -> tuple[str, str]:
    """Slug label and record title from the matter file, the attachment name and the item or matter title."""
    if heading and letters_only(heading) not in letters_only(name):
        return (
            f"{matter_file or ''} {name} {heading}",
            f"{matter_file}, {heading}: {name}",
        )
    return (
        f"{matter_file or ''} {name}",
        f"{matter_file}: {name}" if matter_file else name,
    )


def matter_attachments(matter_id: int) -> tuple[list[dict] | None, str]:
    return api_json(
        f"matters/{matter_id}/attachments", f"matter_{matter_id}_attachments.json"
    )


def budget_sessions(events: list[dict]) -> list[dict]:
    return [e for e in events if e["EventBodyName"].strip() == SELECT_BUDGET_BODY]


def event_items(event: dict):
    path = (
        f"events/{event['EventId']}/eventitems?AgendaNote=1&MinutesNote=1&Attachments=1"
    )
    return api_json(path, f"eventitems_{event['EventId']}.json")


def collect_budget(
    events: list[dict], records: dict[str, dict], inventory: dict
) -> None:
    """Every attachment of every agenda item of every held Select Budget Committee event in the window."""
    inventory["budget_sessions"] = []
    for event in budget_sessions(events):
        date = event["EventDate"][:10]
        items, found_on = event_items(event)
        session = {
            "event_id": event["EventId"],
            "date": date,
            "status": event["EventAgendaStatusName"],
            "items": [],
        }
        inventory["budget_sessions"].append(session)
        if items is None:
            session["error"] = "eventitems request failed"
            continue
        for item in items:
            session["items"].append(collect_item(item, event, date, found_on, records))
        session["attachments_listed"] = sum(
            len(i["attachments"]) for i in session["items"]
        )
        INVENTORY.write_text(json.dumps(inventory, indent=1))


def collect_item(
    item: dict, event: dict, date: str, found_on: str, records: dict[str, dict]
) -> dict:
    matter_file = item.get("EventItemMatterFile")
    attachments = item.get("EventItemMatterAttachments") or []
    entry = {
        "item_id": item["EventItemId"],
        "agenda_sequence": item.get("EventItemAgendaSequence"),
        "agenda_number": item.get("EventItemAgendaNumber"),
        "title": (item.get("EventItemTitle") or "")[:300],
        "matter_id": item.get("EventItemMatterId"),
        "matter_file": matter_file,
        "attachments_listed": len(attachments),
        "attachments": [],
    }
    if item.get("EventItemMatterId") and not attachments:
        matter_list, matter_url = matter_attachments(item["EventItemMatterId"])
        entry["matter_attachments_checked"] = matter_url
        if matter_list:
            attachments, found_on = matter_list, matter_url
            entry["attachments_from_matter"] = len(matter_list)
    for attachment in attachments:
        entry["attachments"].append(
            collect_attachment(attachment, item, event, date, found_on, records)
        )
    return entry


def collect_attachment(
    attachment: dict, item: dict, event: dict, date: str, found_on: str, records: dict
) -> dict:
    url = attachment["MatterAttachmentHyperlink"]
    matter_file = item.get("EventItemMatterFile")
    name = (attachment.get("MatterAttachmentName") or "").strip()
    result = {
        "attachment_id": attachment.get("MatterAttachmentId"),
        "name": name,
        "url": url,
    }
    if matter_file in SKIPPED_BILLS:
        result["action"] = "skipped: bill covered by legistar-bills"
        return result
    if event["EventAgendaStatusName"] == "Cancelled":
        result["action"] = "not saved: meeting cancelled"
        return result
    if matter_file in NAMED_MATTERS:
        result["action"] = "named document: saved in the named phase"
        return result
    if url in saved_this_run:
        result["action"] = "duplicate of " + saved_this_run[url]
        return result
    label, title = document_label(
        matter_file, name, (item.get("EventItemTitle") or "").strip()
    )
    dest = budget_path(date, label, extension(url))
    meta = {
        "title": title,
        "date": date,
        "date_kind": "meeting",
        "found_on": found_on,
        "kind": "agenda item attachment",
        "body": SELECT_BUDGET_BODY,
        "event_id": event["EventId"],
        "matter_file": matter_file,
    }
    saved = download(url, dest, meta, records)
    if saved:
        saved_this_run[url] = saved["file"]
    result["action"] = "saved " + saved["file"] if saved else "failed"
    return result


def first_hearings(events: list[dict]) -> dict[str, dict]:
    """Matter file -> the first held Select Budget Committee session in the window whose agenda lists it."""
    hearings: dict[str, dict] = {}
    for event in budget_sessions(events):
        if event["EventAgendaStatusName"] == "Cancelled":
            continue
        items, _ = event_items(event)
        for item in items or []:
            hearing = {"date": event["EventDate"][:10], "event_id": event["EventId"]}
            hearings.setdefault(item.get("EventItemMatterFile"), hearing)
    return hearings


def collect_named(
    events: list[dict], records: dict[str, dict], inventory: dict
) -> None:
    """CF 314555, Inf 3021 and Inf 2956: every attachment.

    Dated by the session that heard the matter (the date printed on Inf 2956 and Inf 3021); a matter
    no session heard (CF 314555, whose book prints no date) gets the matter's intro date in Legistar.
    """
    hearings = first_hearings(events)
    inventory["named"] = []
    for matter_file, kind in NAMED_MATTERS.items():
        path = odata("matters", filter=f"MatterFile eq '{matter_file}'")
        matters, _ = api_json(path, f"matter_{slugify(matter_file)}.json")
        entry = {"matter_file": matter_file, "attachments": []}
        inventory["named"].append(entry)
        if not matters:
            entry["error"] = "matter not found"
            continue
        matter = matters[0]
        hearing = hearings.get(matter_file)
        date = (
            hearing["date"]
            if hearing
            else (matter["MatterIntroDate"] or "")[:10] or None
        )
        entry.update(
            matter_id=matter["MatterId"],
            title=matter["MatterTitle"],
            intro_date=matter["MatterIntroDate"],
            date=date,
            date_from="session that heard it" if hearing else "matter intro date",
        )
        attachments, found_on = matter_attachments(matter["MatterId"])
        for attachment in attachments or []:
            url = attachment["MatterAttachmentHyperlink"]
            name = attachment["MatterAttachmentName"].strip()
            label, title = document_label(
                matter_file, name, matter["MatterTitle"].strip()
            )
            meta = {
                "title": title,
                "date": date,
                "date_kind": "published",
                "found_on": found_on,
                "kind": kind,
                "body": SELECT_BUDGET_BODY
                if hearing
                else (matter.get("MatterBodyName") or "").strip(),
                "event_id": hearing["event_id"] if hearing else None,
                "matter_file": matter_file,
            }
            saved = download(
                url, budget_path(date, label, extension(url)), meta, records
            )
            entry["attachments"].append(
                {
                    "name": name,
                    "url": url,
                    "action": "saved " + saved["file"] if saved else "failed",
                }
            )
        INVENTORY.write_text(json.dumps(inventory, indent=1))


def verify(records: dict[str, dict]) -> bool:
    """Every record's file exists with its size and sha256; PDFs open; Office files open as zips."""
    import zipfile

    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    problems = []
    pages = {}
    for record in records.values():
        path = FULL / record["file"]
        if not path.exists():
            problems.append(f"missing {record['file']}")
            continue
        data = path.read_bytes()
        if len(data) != record["bytes"] or sha256(data) != record["sha256"]:
            problems.append(f"size or sha256 differs: {record['file']}")
        if path.suffix == ".pdf":
            try:
                pages[record["file"]] = len(PdfReader(path).pages)
            except (PdfReadError, OSError, ValueError) as error:
                problems.append(f"pdf does not open: {record['file']}: {error}")
        elif path.suffix in {".docx", ".xlsx", ".pptx"}:
            try:
                with zipfile.ZipFile(path) as archive:
                    archive.testzip()
            except zipfile.BadZipFile as error:
                problems.append(f"zip does not open: {record['file']}: {error}")
    on_disk = {
        str(p.relative_to(FULL))
        for d in (MEETINGS_DIR, BUDGET_DIR)
        for p in d.iterdir()
    }
    recorded = {r["file"] for r in records.values()}
    problems += [f"file without record: {name}" for name in sorted(on_disk - recorded)]
    (OUT / "pages.json").write_text(json.dumps(pages, indent=1, sort_keys=True))
    for problem in problems:
        log.error(problem)
    log.info(
        "verified %d records, %d PDFs (%d pages), %d problems",
        len(records),
        len(pages),
        sum(pages.values()),
        len(problems),
    )
    return not problems


def main(phases: list[str]) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    for directory in (MEETINGS_DIR, BUDGET_DIR, API_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    if not REQUESTS_LOG.exists():
        REQUESTS_LOG.write_text("time_utc\turl\tstatus\tbytes\n")
    records = load_records()
    if phases == ["verify"]:
        raise SystemExit(0 if verify(records) else 1)
    inventory = json.loads(INVENTORY.read_text()) if INVENTORY.exists() else {}
    events = list_events()
    inventory["events_in_window"] = len(events)
    log.info("%d events in window", len(events))
    if "items" in phases:
        for event in budget_sessions(events):
            event_items(event)
    if "all" in phases or "minutes" in phases:
        collect_minutes(events, records)
    if "all" in phases or "budget" in phases:
        collect_budget(events, records, inventory)
    if "all" in phases or "named" in phases:
        collect_named(events, records, inventory)
    inventory["blocked_hosts"] = blocked_hosts
    INVENTORY.write_text(json.dumps(inventory, indent=1))
    log.info(
        "done: %d records, blocked hosts: %s", len(records), blocked_hosts or "none"
    )


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
