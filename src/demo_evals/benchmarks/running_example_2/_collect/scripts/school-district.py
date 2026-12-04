"""Collector `school-district`: Seattle Public Schools records, 2026-04-29 .. 2026-11-11.

Run with:
uv run --no-project --with requests --with beautifulsoup4 --with pypdf --with cryptography python -I school-district.py CMD

Commands, in order: news-list, board-list, budget, board-download, print-jobs, (node print), print-ingest, verify.
Every HTTP request is appended to requests.tsv. Downloads are resumable: a file already recorded with
matching size and sha256 is skipped.
"""

import datetime as dt
import hashlib
import json
import re
import sys
import time
import unicodedata
import zipfile
from email.message import Message
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

FULL = Path(__file__).resolve().parents[2]
CORPUS = FULL / "corpus" / "school-district"
COLLECT = FULL / "_collect" / "school-district"
RAW = COLLECT / "raw"
REQUESTS_LOG = COLLECT / "requests.tsv"
RECORDS = COLLECT / "records.jsonl"
FAILURES = COLLECT / "failures.jsonl"
NEWS_INDEX = COLLECT / "news-index.json"
BOARD_INDEX = COLLECT / "board-index.json"
PRINT_JOBS = COLLECT / "print-jobs.json"
PRINT_RESULTS = COLLECT / "print-results.jsonl"

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
MIN_GAP_SECONDS = 1.6
TIMEOUT_SECONDS = 300
CHUNK_BYTES = 1 << 20
BLOCK_STATUSES = {403, 429}
BOT_CHECK_MARKERS = ("captcha", "cf-challenge", "are you a robot", "access denied")
SLUG_MAX = 60
LARGE_FILE_BYTES = 100 * 1000 * 1000

WINDOW_START = dt.date(2026, 4, 29)
WINDOW_END = dt.date(2026, 11, 11)
NEWS_LISTING = "https://www.seattleschools.org/news/"
NEWS_LAST_PAGE_GUARD = 60
PORTAL = "https://seattlepublicschools.community.diligentoneplatform.com"
BUDGET_PAGE = "https://www.seattleschools.org/departments/budget/adopted-budget/"
BUDGET_BOOK = "https://www.seattleschools.org/wp-content/uploads/2026/07/26-27-Budget-Book-Online.pdf?ver=1783464058"
CULINARY_PAGE = "https://www.seattleschools.org/departments/culinary-services/"

AGENDA_TYPE = 1
HTML_DOCUMENT_TYPES = {1, 5, 9, 11, 55, 56}
PDF_DOCUMENT_TYPES = {4, 8, 10, 12}
ADOPTED_MINUTES_PDF_TYPES = {53, 54}
EXTENSIONS = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    "application/msword": "doc",
    "application/vnd.ms-excel": "xls",
    "text/html": "html",
}

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT
last_request_at: dict[str, float] = {}


class Blocked(Exception):
    pass


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_request(method: str, url: str, status, size) -> None:
    new = not REQUESTS_LOG.exists()
    with REQUESTS_LOG.open("a") as log:
        if new:
            log.write("utc_time\tmethod\turl\tstatus\tbytes\tclient\n")
        log.write(f"{utc_now()}\t{method}\t{url}\t{status}\t{size}\tpython-requests\n")


def wait_for_host(url: str) -> None:
    host = urlparse(url).netloc
    if host in last_request_at:
        gap = time.monotonic() - last_request_at[host]
        if gap < MIN_GAP_SECONDS:
            time.sleep(MIN_GAP_SECONDS - gap)
    else:
        time.sleep(MIN_GAP_SECONDS)
    last_request_at[host] = time.monotonic()


def check_block(response: requests.Response, url: str) -> None:
    if response.status_code in BLOCK_STATUSES:
        raise Blocked(f"HTTP {response.status_code} {url}")


def fetch(url: str, **kwargs) -> requests.Response:
    """GET one URL, politely, logging it (and each redirect hop) to requests.tsv."""
    wait_for_host(url)
    try:
        response = session.get(url, timeout=TIMEOUT_SECONDS, **kwargs)
    except requests.RequestException as error:
        log_request("GET", url, f"error:{type(error).__name__}", 0)
        raise
    last_request_at[urlparse(url).netloc] = time.monotonic()
    for hop in response.history:
        log_request("GET", hop.url, hop.status_code, len(hop.content))
    log_request("GET", response.url, response.status_code, len(response.content))
    check_block(response, url)
    return response


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slugify(text: str) -> str:
    ascii_text = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    )
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-") or "document"
    if len(slug) > SLUG_MAX:
        slug = slug[:SLUG_MAX].rsplit("-", 1)[0]
    return slug


def unique_slug(slug: str, taken: set[str]) -> str:
    candidate, number = slug, 2
    while candidate in taken:
        suffix = f"-{number}"
        candidate = slug[: SLUG_MAX - len(suffix)].rstrip("-") + suffix
        number += 1
    taken.add(candidate)
    return candidate


# ---------------------------------------------------------------- records


def load_records() -> dict[str, dict]:
    if not RECORDS.exists():
        return {}
    records = {}
    for line in RECORDS.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            records[record["file"]] = record
    return records


def save_record(record: dict) -> None:
    records = load_records()
    records[record["file"]] = record
    RECORDS.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values())
    )


def record_failure(part: str, url: str, reason: str, **extra) -> None:
    with FAILURES.open("a") as handle:
        handle.write(
            json.dumps(
                {"part": part, "url": url, "reason": reason, "at": utc_now(), **extra}
            )
            + "\n"
        )
    print("FAIL", part, url, reason)


def already_saved(
    records: dict[str, dict], source_url: str, meeting: str | None = None
) -> dict | None:
    """A record for this source whose file is on disk with the recorded size and sha256."""
    for record in records.values():
        if record["source_url"] != source_url or record.get("meeting") != meeting:
            continue
        path = FULL / record["file"]
        if (
            path.exists()
            and path.stat().st_size == record["bytes"]
            and sha256_of(path) == record["sha256"]
        ):
            return record
    return None


def filename_from(response: requests.Response) -> str | None:
    disposition = response.headers.get("content-disposition")
    if not disposition:
        return None
    message = Message()
    message["content-disposition"] = disposition
    name = message.get_filename()
    return unquote(name) if name else None


def extension_for(response: requests.Response, original_name: str | None) -> str:
    if original_name and "." in original_name:
        return original_name.rsplit(".", 1)[1].lower()
    content_type = (
        response.headers.get("content-type", "").split(";")[0].strip().lower()
    )
    if content_type in EXTENSIONS:
        return EXTENSIONS[content_type]
    path_suffix = Path(urlparse(response.url).path).suffix.lstrip(".").lower()
    return path_suffix or "bin"


def download(url: str, folder: Path, stem: str) -> dict:
    """Stream url into folder/stem.<ext>, byte-for-byte. Returns facts about the saved file."""
    wait_for_host(url)
    try:
        response = session.get(url, timeout=TIMEOUT_SECONDS, stream=True)
    except requests.RequestException as error:
        log_request("GET", url, f"error:{type(error).__name__}", 0)
        raise
    for hop in response.history:
        log_request("GET", hop.url, hop.status_code, len(hop.content))
    if response.status_code != 200:
        body = response.content
        last_request_at[urlparse(url).netloc] = time.monotonic()
        log_request("GET", response.url, response.status_code, len(body))
        check_block(response, url)
        raise RuntimeError(f"HTTP {response.status_code}")
    original_name = filename_from(response)
    extension = extension_for(response, original_name)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{stem}.{extension}"
    partial = folder / f".{stem}.{extension}.part"
    size = 0
    try:
        with partial.open("wb") as handle:
            for chunk in response.iter_content(CHUNK_BYTES):
                handle.write(chunk)
                size += len(chunk)
    except requests.RequestException as error:
        log_request("GET", response.url, f"error:{type(error).__name__}", size)
        partial.unlink(missing_ok=True)
        raise
    last_request_at[urlparse(url).netloc] = time.monotonic()
    log_request("GET", response.url, response.status_code, size)
    content_type = response.headers.get("content-type", "")
    if content_type.startswith("text/html"):
        head = partial.read_bytes()[:20000].decode("utf-8", "replace").lower()
        if any(marker in head for marker in BOT_CHECK_MARKERS):
            partial.unlink()
            raise Blocked(f"bot check page at {url}")
    partial.replace(target)
    return {
        "path": target,
        "bytes": size,
        "sha256": sha256_of(target),
        "content_type": content_type,
        "original_filename": original_name,
        "final_url": response.url,
    }


def make_record(saved: dict, **fields) -> dict:
    return {
        "file": str(saved["path"].relative_to(FULL)),
        "title": fields["title"],
        "date": fields["date"],
        "date_kind": fields["date_kind"],
        "source_url": fields["source_url"],
        "found_on": fields["found_on"],
        "kind": fields["kind"],
        "meeting": fields.get("meeting"),
        "bytes": saved["bytes"],
        "sha256": saved["sha256"],
        "fetched_at": utc_now(),
        "content_type": saved.get("content_type"),
        "original_filename": saved.get("original_filename"),
    }


# ---------------------------------------------------------------- news


def parse_news_listing(html: str) -> list[dict]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    posts = []
    for item in soup.select("div.sps-news-list div.post-item"):
        link = item.select_one("h2.post-item-title a")
        date_text = (
            item.select_one("small").get_text(strip=True).removeprefix("Date:").strip()
        )
        posts.append(
            {
                "post_id": item["id"].removeprefix("post-item-"),
                "title": link.get_text(" ", strip=True),
                "url": link["href"],
                "date": dt.datetime.strptime(date_text, "%B %d, %Y").date().isoformat(),
            }
        )
    return posts


def news_page_url(page: int) -> str:
    return NEWS_LISTING if page == 1 else f"{NEWS_LISTING}page/{page}/"


def in_window(date: str) -> bool:
    return WINDOW_START.isoformat() <= date <= WINDOW_END.isoformat()


def cmd_news_list() -> None:
    """Page the news listing until a whole page is older than the window."""
    by_id: dict[str, dict] = {}
    for page in range(1, NEWS_LAST_PAGE_GUARD):
        url = news_page_url(page)
        response = fetch(url)
        if response.status_code != 200:
            print("stop: status", response.status_code, url)
            break
        (RAW / f"news-page-{page:02d}.html").write_bytes(response.content)
        posts = parse_news_listing(response.text)
        print(
            page,
            len(posts),
            posts[0]["date"] if posts else None,
            posts[-1]["date"] if posts else None,
        )
        for post in posts:
            post["found_on"] = url
            by_id.setdefault(post["post_id"], post)
        if not posts or all(post["date"] < WINDOW_START.isoformat() for post in posts):
            break
    NEWS_INDEX.write_text(json.dumps(list(by_id.values()), indent=1))
    print(
        "posts seen",
        len(by_id),
        "in window",
        sum(in_window(p["date"]) for p in by_id.values()),
    )


# ---------------------------------------------------------------- board portal


def meeting_page_url(meeting_id: int) -> str:
    return f"{PORTAL}/Portal/MeetingInformation.aspx?Org=Cal&Id={meeting_id}"


def meeting_outputs(documents: list[dict]) -> list[dict]:
    """The agenda/minutes downloads the meeting page offers, as its script builds them."""
    outputs = []
    for doc in documents:
        label = "Agenda" if doc["Type"] == AGENDA_TYPE else "Minutes"
        facts = {
            "document_id": doc["Id"],
            "document_type": doc["DocumentType"],
            "is_public": doc["IsPublic"],
        }
        if doc["PublicReleaseDelayDateString"]:
            outputs.append(
                {
                    "skip": f"public release delayed to {doc['PublicReleaseDelayDateString']}",
                    **facts,
                }
            )
        elif (
            doc["DocumentType"] in HTML_DOCUMENT_TYPES
            and doc["Format"].lower() != "html"
        ):
            url = f"{PORTAL}/document/{doc['Id']}/?printPdf=true"
            outputs.append(
                {
                    "title": f"{label}: {doc['Name']}",
                    "url": url,
                    "slug": label.lower(),
                    **facts,
                }
            )
        elif doc["DocumentType"] in PDF_DOCUMENT_TYPES:
            url = f"{PORTAL}/document/{doc['Id']}/"
            outputs.append(
                {
                    "title": f"{label} Packet: {doc['Name']}",
                    "url": url,
                    "slug": f"{label} packet",
                    **facts,
                }
            )
        elif doc["DocumentType"] in ADOPTED_MINUTES_PDF_TYPES:
            url = f"{PORTAL}/document/{doc['Id']}/"
            outputs.append(
                {
                    "title": f"Adopted Minutes: {doc['Name']}",
                    "url": url,
                    "slug": "adopted minutes",
                    **facts,
                }
            )
        else:
            outputs.append(
                {"skip": f"unhandled document type {doc['DocumentType']}", **facts}
            )
    return outputs


def agenda_links(html: str) -> list[dict]:
    from bs4 import BeautifulSoup

    links = []
    for anchor in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        links.append(
            {"title": anchor.get_text(" ", strip=True), "href": anchor["href"].strip()}
        )
    return links


def cmd_board_list() -> None:
    url = f"{PORTAL}/Services/MeetingsService.svc/meetings?from={WINDOW_START}&to={WINDOW_END}&loadall=true"
    response = fetch(url)
    (RAW / "board-meetings-window.json").write_bytes(response.content)
    meetings = sorted(response.json(), key=lambda m: m["MeetingDateTime"])
    index = []
    for meeting in meetings:
        if not in_window(meeting["MeetingDate"]):
            continue
        docs_url = f"{PORTAL}/Services/MeetingsService.svc/meetings/{meeting['Id']}/meetingDocuments"
        docs_response = fetch(docs_url)
        (RAW / f"board-meeting-{meeting['Id']}-documents.json").write_bytes(
            docs_response.content
        )
        documents = docs_response.json()["Documents"]
        links = []
        for doc in documents:
            if doc["Html"]:
                (
                    RAW / f"board-meeting-{meeting['Id']}-doc-{doc['Id']}.html"
                ).write_text(doc["Html"])
                for link in agenda_links(doc["Html"]):
                    link["in_document"] = doc["Id"]
                    links.append(link)
        index.append(
            {
                "id": meeting["Id"],
                "name": meeting["Name"],
                "type": meeting["MeetingTypeName"],
                "date": meeting["MeetingDate"],
                "time": meeting["MeetingTime"],
                "published": meeting["Published"],
                "page": meeting_page_url(meeting["Id"]),
                "outputs": meeting_outputs(documents),
                "links": links,
            }
        )
        print(
            meeting["MeetingDate"],
            meeting["Name"],
            len(documents),
            "outputs,",
            len(links),
            "links",
        )
    BOARD_INDEX.write_text(json.dumps(index, indent=1))


def meeting_folder(meeting: dict, taken: set[str]) -> str:
    name = re.sub(r"\s*-\s*[A-Z][a-z]{2} \d{2} \d{4}$", "", meeting["name"])
    same_day = {
        folder.split("_", 1)[1]
        for folder in taken
        if folder.startswith(f"{meeting['date']}_")
    }
    folder = f"{meeting['date']}_{unique_slug(slugify(name), same_day)}"
    taken.add(folder)
    return folder


def is_document_link(href: str) -> bool:
    host = urlparse(href).netloc
    if href.startswith("/document/") or (
        host == urlparse(PORTAL).netloc and "/document/" in href
    ):
        return True
    if host.endswith("sharepoint.com"):
        return True
    return bool(
        re.search(
            r"\.(pdf|docx?|xlsx?|pptx?)(\?|$)", urlparse(href).path + "?", re.IGNORECASE
        )
    )


def board_items(meeting: dict) -> list[dict]:
    """Every document the meeting page links: its agenda/minutes outputs, then each attachment once."""
    items = [o for o in meeting["outputs"] if "url" in o]
    seen = set()
    for link in meeting["links"]:
        href = link["href"]
        if not is_document_link(href) or href in seen:
            continue
        seen.add(href)
        url = PORTAL + href if href.startswith("/") else href
        items.append(
            {
                "title": link["title"],
                "url": url,
                "slug": link["title"],
                "linked_as": href,
            }
        )
    return items


def board_plan() -> list[dict]:
    """Fixed folder and file stem for each board item, so reruns name files the same way."""
    meetings = json.loads(BOARD_INDEX.read_text())
    folders_taken: set[str] = set()
    plan = []
    for meeting in meetings:
        folder = meeting_folder(meeting, folders_taken)
        stems_taken: set[str] = set()
        for item in board_items(meeting):
            stem = (
                f"{meeting['date']}_{unique_slug(slugify(item['slug']), stems_taken)}"
            )
            plan.append(
                {
                    **item,
                    "meeting": meeting["name"],
                    "meeting_date": meeting["date"],
                    "meeting_page": meeting["page"],
                    "folder": folder,
                    "stem": stem,
                }
            )
    return plan


def cmd_board_download(limit: str = "0") -> None:
    plan = board_plan()
    (COLLECT / "board-plan.json").write_text(json.dumps(plan, indent=1))
    records = load_records()
    done = 0
    for item in plan:
        source_url = item["url"]
        if already_saved(records, source_url, item["meeting"]):
            continue
        if int(limit) and done >= int(limit):
            break
        try:
            saved = download(
                item["url"], CORPUS / "board" / item["folder"], item["stem"]
            )
        except Blocked as error:
            record_failure(
                "board", item["url"], f"blocked: {error}", meeting=item["meeting"]
            )
            print("stopping board part: blocked")
            return
        except (requests.RequestException, RuntimeError) as error:
            record_failure(
                "board",
                item["url"],
                str(error),
                meeting=item["meeting"],
                title=item["title"],
            )
            continue
        record = make_record(
            saved,
            title=item["title"],
            date=item["meeting_date"],
            date_kind="meeting",
            source_url=source_url,
            found_on=item["meeting_page"],
            kind="board document",
            meeting=item["meeting"],
        )
        save_record(record)
        records[record["file"]] = record
        done += 1
        print(f"{saved['bytes']:>11} {record['file']}")


# ---------------------------------------------------------------- budget book


BUDGET_TITLE = (
    "Seattle Public Schools 2026-27 Recommended Budget (budget book; the file the site links as"
    " 'Read the 2026-27 Adopted Budget')"
)
BUDGET_PENDING_STEM = "pending_2026-27-budget-book"


def cmd_budget(book_date: str = "") -> None:
    """Download the book under a pending name; rerun with the book's own date to name and record it."""
    from pypdf import PdfReader

    records = load_records()
    if already_saved(records, BUDGET_BOOK):
        print("budget book already saved")
        return
    folder = CORPUS / "budget"
    pending = folder / f"{BUDGET_PENDING_STEM}.pdf"
    if not pending.exists():
        download(BUDGET_BOOK, folder, BUDGET_PENDING_STEM)
    if not book_date:
        reader = PdfReader(str(pending))
        print(
            pending.stat().st_size,
            "bytes,",
            len(reader.pages),
            "pages, metadata:",
            reader.metadata,
        )
        for number in range(3):
            print(
                f"--- page {number + 1}\n", reader.pages[number].extract_text()[:1500]
            )
        return
    target = folder / f"{dt.date.fromisoformat(book_date)}_2026-27-budget-book.pdf"
    pending.replace(target)
    saved = {
        "path": target,
        "bytes": target.stat().st_size,
        "sha256": sha256_of(target),
        "content_type": "application/pdf",
        "original_filename": None,
    }
    record = make_record(
        saved,
        title=BUDGET_TITLE,
        date=book_date,
        date_kind="published",
        source_url=BUDGET_BOOK,
        found_on=BUDGET_PAGE,
        kind="budget book",
    )
    save_record(record)
    print(record)


# ---------------------------------------------------------------- printed pages


def cmd_print_jobs() -> None:
    """Write the list of pages still to print (news posts in the window, the Culinary Services page)."""
    records = load_records()
    jobs = []
    taken: set[str] = set()
    posts = sorted(
        json.loads(NEWS_INDEX.read_text()), key=lambda p: (p["date"], p["post_id"])
    )
    for post in posts:
        if not in_window(post["date"]):
            continue
        stem = f"{post['date']}_{unique_slug(slugify(urlparse(post['url']).path.rstrip('/').rsplit('/', 1)[-1]), taken)}"
        if already_saved(records, post["url"]):
            continue
        jobs.append(
            {
                "url": post["url"],
                "out": str(CORPUS / "news" / f"{stem}.pdf"),
                "kind": "news print",
                "title": post["title"],
                "date": post["date"],
                "date_kind": "published",
                "found_on": post["found_on"],
            }
        )
    fetch_date = dt.datetime.now(dt.UTC).date().isoformat()
    if not already_saved(records, CULINARY_PAGE):
        jobs.append(
            {
                "url": CULINARY_PAGE,
                "out": str(CORPUS / "pages" / f"{fetch_date}_culinary-services.pdf"),
                "kind": "page print",
                "title": None,
                "date": fetch_date,
                "date_kind": "fetched",
                "found_on": "small/documents.md SPS-06 (URL given in the collection rule)",
            }
        )
    PRINT_JOBS.write_text(json.dumps(jobs, indent=1))
    print(len(jobs), "print jobs")


def cmd_print_ingest() -> None:
    """Turn the node printer's results into records."""
    jobs = {job["out"]: job for job in json.loads(PRINT_JOBS.read_text())}
    for line in PRINT_RESULTS.read_text().splitlines():
        result = json.loads(line)
        job = jobs.get(result["out"])
        if job is None:
            continue
        if not result.get("ok"):
            record_failure(
                "print",
                result["url"],
                result.get("error", "unknown"),
                status=result.get("status"),
            )
            continue
        path = Path(result["out"])
        saved = {
            "path": path,
            "bytes": path.stat().st_size,
            "sha256": sha256_of(path),
            "content_type": "application/pdf",
            "original_filename": None,
        }
        record = make_record(
            saved,
            title=job["title"] or result.get("title"),
            date=job["date"],
            date_kind=job["date_kind"],
            source_url=job["url"],
            found_on=job["found_on"],
            kind=job["kind"],
        )
        record["fetched_at"] = result["fetched_at"]
        record["page_date_published"] = result.get("date_published")
        record["page_date_modified"] = result.get("date_modified")
        save_record(record)
    print(len(load_records()), "records")


# ---------------------------------------------------------------- verify


def cmd_verify() -> None:
    from pypdf import PdfReader

    records = load_records()
    problems = []
    total = 0
    for record in records.values():
        path = FULL / record["file"]
        if not path.exists():
            problems.append(f"missing {record['file']}")
            continue
        total += path.stat().st_size
        if (
            path.stat().st_size != record["bytes"]
            or sha256_of(path) != record["sha256"]
        ):
            problems.append(f"size/sha mismatch {record['file']}")
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                pages = len(PdfReader(str(path)).pages)
                if pages < 1:
                    problems.append(f"no pages {record['file']}")
            elif suffix in {".docx", ".xlsx", ".pptx"}:
                zipfile.ZipFile(path).testzip()
        except Exception as error:  # noqa: BLE001 - report every unreadable file
            problems.append(
                f"unreadable {record['file']}: {type(error).__name__}: {error}"
            )
        if record["bytes"] > LARGE_FILE_BYTES:
            print("OVER 100 MB", record["bytes"], record["file"])
    on_disk = {str(p.relative_to(FULL)) for p in CORPUS.rglob("*") if p.is_file()}
    for extra in sorted(on_disk - set(records)):
        problems.append(f"file without record {extra}")
    print(len(records), "records,", round(total / 1e6, 1), "MB")
    print("\n".join(problems) or "no problems")


def cmd_summary() -> None:
    """Markdown tables for notes.md, computed from the indexes, plan, records and failures."""
    records = list(load_records().values())
    by_kind: dict[str, list[dict]] = {}
    for record in records:
        by_kind.setdefault(record["kind"], []).append(record)
    print("| Kind | Files | MB |\n| --- | ---: | ---: |")
    for kind, group in sorted(by_kind.items()):
        print(f"| {kind} | {len(group)} | {sum(r['bytes'] for r in group) / 1e6:.1f} |")
    print(
        f"| **total** | **{len(records)}** | **{sum(r['bytes'] for r in records) / 1e6:.1f}** |\n"
    )

    posts = [p for p in json.loads(NEWS_INDEX.read_text()) if in_window(p["date"])]
    saved_news = {r["source_url"] for r in by_kind.get("news print", [])}
    print(
        f"News posts in window: {len(posts)}; saved: {sum(p['url'] in saved_news for p in posts)}."
    )
    missing = [p["url"] for p in posts if p["url"] not in saved_news]
    print("Not saved:", ", ".join(missing) or "none", "\n")

    plan = json.loads((COLLECT / "board-plan.json").read_text())
    meetings = json.loads(BOARD_INDEX.read_text())
    saved_board = {
        (r["meeting"], r["source_url"]) for r in by_kind.get("board document", [])
    }
    print(
        "| Meeting date | Meeting | Folder | Agenda/minutes files offered | Attachments linked | Listed | Saved | MB |"
    )
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for meeting in meetings:
        items = [i for i in plan if i["meeting"] == meeting["name"]]
        outputs = sum("linked_as" not in i for i in items)
        saved = [i for i in items if (i["meeting"], i["url"]) in saved_board]
        megabytes = (
            sum(
                r["bytes"]
                for r in by_kind.get("board document", [])
                if r["meeting"] == meeting["name"]
            )
            / 1e6
        )
        folder = items[0]["folder"] if items else ""
        print(
            f"| {meeting['date']} | {meeting['name']} | `{folder}` | {outputs} | {len(items) - outputs} | "
            f"{len(items)} | {len(saved)} | {megabytes:.1f} |"
        )
    portal_saved = sum((i["meeting"], i["url"]) in saved_board for i in plan)
    print(f"\nPortal board documents listed: {len(plan)}; saved: {portal_saved}.\n")

    if (COLLECT / "archive-plan.json").exists():
        archive = json.loads((COLLECT / "archive-plan.json").read_text())
        saved_archive = {
            (r["meeting"], r["source_url"])
            for r in records
            if r.get("collected_from", "").startswith("district meeting archive")
        }
        print(
            "| Meeting date | Meeting (district archive) | Folder | Meeting page printed | "
            "Files linked | Files saved | MB |"
        )
        print("| --- | --- | --- | --- | ---: | ---: | ---: |")
        for meeting in json.loads(ARCHIVE_INDEX.read_text()):
            items = [i for i in archive if i["meeting"] == meeting["title"]]
            page = [i for i in items if i["mode"] == "print"]
            files = [i for i in items if i["mode"] == "download"]
            printed = all((i["meeting"], i["url"]) in saved_archive for i in page)
            saved = sum((i["meeting"], i["url"]) in saved_archive for i in files)
            megabytes = (
                sum(r["bytes"] for r in records if r.get("meeting") == meeting["title"])
                / 1e6
            )
            folder = items[0]["out"].split("/board/")[1].split("/")[0]
            print(
                f"| {meeting['date']} | {meeting['title']} | `{folder}` | "
                f"{'yes' if printed else 'no'} | {len(files)} | {saved} | {megabytes:.1f} |"
            )
        archive_files = [i for i in archive if i["mode"] == "download"]
        print(
            f"\nArchive files linked: {len(archive_files)}; saved: "
            f"{sum((i['meeting'], i['url']) in saved_archive for i in archive_files)}; "
            f"meeting pages printed: "
            f"{sum((i['meeting'], i['url']) in saved_archive for i in archive if i['mode'] == 'print')}.\n"
        )

    large = sorted(
        (r for r in records if r["bytes"] > LARGE_FILE_BYTES), key=lambda r: -r["bytes"]
    )
    print("Files over 100 MB:")
    for record in large:
        print(
            f"- `{record['file']}`: {record['bytes'] / 1e6:.1f} MB ({record['bytes']} bytes)"
        )
    print("none" if not large else "")
    if FAILURES.exists():
        print("\nFailures logged:")
        print(FAILURES.read_text())


ARCHIVE_API = "https://www.seattleschools.org/wp-json/wp/v2/board_meeting?per_page=100&_fields=id,date,link,title"
ARCHIVE_INDEX = COLLECT / "archive-index.json"
ARCHIVE_JOBS = COLLECT / "archive-jobs.json"
ARCHIVE_RESULTS = COLLECT / "archive-results.jsonl"
PORTAL_FIRST_MEETING = dt.date(2026, 8, 26)


def archive_meeting_date(title: str, posted: str) -> dt.date | None:
    match = re.match(r"([A-Z][a-z]+) (\d{1,2}),? (\d{4})", title) or re.match(
        r"([A-Z][a-z]+) (\d{1,2})", title
    )
    if not match:
        return None
    year = match.group(3) if match.lastindex == 3 else posted[:4]
    return dt.datetime.strptime(
        f"{match.group(1)} {match.group(2)} {year}", "%B %d %Y"
    ).date()


def cmd_archive_list() -> None:
    """Board meetings in the window that predate the portal, from the district's meeting archive.

    The archive (seattleschools.org/board-meetings/) holds materials to Aug 26, 2026; the portal from
    Aug 26. Aug 26 meetings are taken from the portal only.
    """
    from bs4 import BeautifulSoup

    response = fetch(ARCHIVE_API)
    (RAW / "archive-board-meeting-api.json").write_bytes(response.content)
    index = []
    for post in response.json():
        title = (
            BeautifulSoup(post["title"]["rendered"], "html.parser").get_text().strip()
        )
        meeting_date = archive_meeting_date(title, post["date"])
        if (
            meeting_date is None
            or not WINDOW_START <= meeting_date < PORTAL_FIRST_MEETING
        ):
            continue
        slug = urlparse(post["link"]).path.rstrip("/").rsplit("/", 1)[-1][:80]
        raw_page = RAW / f"premeetings-{slug}.html"
        if not raw_page.exists():
            raw_page.write_bytes(fetch(post["link"]).content)
        soup = BeautifulSoup(raw_page.read_text(), "html.parser")
        main = soup.select_one("main") or soup
        links: dict[str, str] = {}
        for anchor in main.find_all("a", href=True):
            href = anchor["href"].strip()
            if is_document_link(href) and not links.get(href):
                links[href] = anchor.get_text(" ", strip=True)
        index.append(
            {
                "title": title,
                "date": meeting_date.isoformat(),
                "page": post["link"],
                "links": [{"href": h, "title": t} for h, t in links.items()],
            }
        )
        print(meeting_date, len(links), "files |", title[:90])
    index.sort(key=lambda m: m["date"])
    ARCHIVE_INDEX.write_text(json.dumps(index, indent=1))
    print(len(index), "meetings,", sum(len(m["links"]) for m in index), "files")


def archive_meeting_title(title: str) -> str:
    return re.sub(r"^[A-Z][a-z]+ \d{1,2},? (\d{4})?\s*[\u2013\u2014-]?\s*", "", title)


def archive_plan() -> list[dict]:
    meetings = json.loads(ARCHIVE_INDEX.read_text())
    folders_taken: set[str] = set()
    plan = []
    for meeting in meetings:
        folder = meeting_folder(
            {"name": archive_meeting_title(meeting["title"]), "date": meeting["date"]},
            folders_taken,
        )
        stems_taken: set[str] = set()
        base = {
            "meeting": meeting["title"],
            "meeting_date": meeting["date"],
            "found_on": meeting["page"],
        }
        stem = f"{meeting['date']}_{unique_slug('meeting-page', stems_taken)}"
        plan.append(
            {
                **base,
                "mode": "print",
                "url": meeting["page"],
                "title": f"Meeting page: {meeting['title']}",
                "kind": "board meeting page print",
                "out": str(CORPUS / "board" / folder / f"{stem}.pdf"),
            }
        )
        for link in meeting["links"]:
            stem = f"{meeting['date']}_{unique_slug(slugify(link['title'] or 'document'), stems_taken)}"
            plan.append(
                {
                    **base,
                    "mode": "download",
                    "url": link["href"],
                    "title": link["title"] or None,
                    "kind": "board document",
                    "out": str(CORPUS / "board" / folder / stem),
                }
            )
    return plan


def cmd_archive_jobs() -> None:
    records = load_records()
    plan = archive_plan()
    (COLLECT / "archive-plan.json").write_text(json.dumps(plan, indent=1))
    jobs = [
        item
        for item in plan
        if not already_saved(records, item["url"], item["meeting"])
    ]
    ARCHIVE_JOBS.write_text(json.dumps(jobs, indent=1))
    print(len(plan), "planned,", len(jobs), "jobs to run")


def cmd_archive_ingest() -> None:
    plan = {
        item["url"] + "|" + item["meeting"]: item
        for item in json.loads((COLLECT / "archive-plan.json").read_text())
    }
    latest = {}
    for line in ARCHIVE_RESULTS.read_text().splitlines():
        result = json.loads(line)
        latest[result["url"]] = result
    logged = FAILURES.read_text() if FAILURES.exists() else ""
    for result in latest.values():
        if not result.get("ok") and json.dumps(result["url"]) in logged:
            continue
        matches = [
            item for key, item in plan.items() if key.startswith(result["url"] + "|")
        ]
        item = next((m for m in matches if result["out"].startswith(m["out"])), None)
        if item is None:
            continue
        if not result.get("ok"):
            record_failure(
                "board-archive",
                result["url"],
                result.get("error", "unknown"),
                meeting=item["meeting"],
                page_url=result.get("page_url"),
                page_title=result.get("page_title"),
            )
            continue
        path = Path(result["out"])
        saved = {
            "path": path,
            "bytes": path.stat().st_size,
            "sha256": sha256_of(path),
            "content_type": None if item["mode"] == "download" else "application/pdf",
            "original_filename": result.get("suggested_filename"),
        }
        record = make_record(
            saved,
            title=item["title"]
            or result.get("suggested_filename")
            or result.get("title"),
            date=item["meeting_date"],
            date_kind="meeting",
            source_url=item["url"],
            found_on=item["found_on"],
            kind=item["kind"],
            meeting=item["meeting"],
        )
        record["fetched_at"] = result["fetched_at"]
        record["collected_from"] = (
            "district meeting archive (seattleschools.org/board-meetings/), pre-portal"
        )
        save_record(record)
    print(len(load_records()), "records")


COMMANDS = {
    "archive-list": cmd_archive_list,
    "archive-jobs": cmd_archive_jobs,
    "archive-ingest": cmd_archive_ingest,
    "summary": cmd_summary,
    "news-list": cmd_news_list,
    "board-list": cmd_board_list,
    "board-download": cmd_board_download,
    "budget": cmd_budget,
    "print-jobs": cmd_print_jobs,
    "print-ingest": cmd_print_ingest,
    "verify": cmd_verify,
}

if __name__ == "__main__":
    COMMANDS[sys.argv[1]](*sys.argv[2:])
