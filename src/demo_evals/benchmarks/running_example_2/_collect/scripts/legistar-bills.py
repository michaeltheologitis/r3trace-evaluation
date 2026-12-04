"""Collect five Seattle Council bills from Legistar: every attachment, the bill page, the version texts.

Run from anywhere with:
uv run --no-project --with requests --with beautifulsoup4 --with pypdf --with cryptography \
    python -I legistar-bills.py <step>

Steps, in order:
  api       save each bill's matter, attachments, histories, versions and version texts from the Web API
  pages     save each bill's LegislationDetail page (HTML), found through the gateway redirect
  compare   compare the attachment list on each page with the API's
  (node legistar-bills-print.mjs versions)   read the Legislation Text link of every version off the page
  download  download every attachment and every version's Legislation Text report
  (node legistar-bills-print.mjs print)      print each bill page to PDF
  records   write records.jsonl
  verify    check every record's file: size, sha256, and that it opens
Every step can be rerun; download skips files already saved with the recorded size and sha256.
"""

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

FULL = Path(__file__).resolve().parents[2]
COLLECT = FULL / "_collect" / "legistar-bills"
API_DIR = COLLECT / "api"
PAGES_DIR = COLLECT / "pages"
BILLS_DIR = FULL / "corpus" / "city-council" / "bills"
REQUESTS_LOG = COLLECT / "requests.tsv"
DOWNLOADS = COLLECT / "downloads.json"
FAILURES = COLLECT / "failures.json"
COMPARISON = COLLECT / "comparison.json"
PRINTS = COLLECT / "prints.json"
RECORDS = COLLECT / "records.jsonl"

API = "https://webapi.legistar.com/v1/seattle"
WEB = "https://seattle.legistar.com"
BILLS = ["CB 121240", "CB 121253", "CB 121116", "CB 121337", "CB 121320"]
MIN_GAP_SECONDS = 2.0
TIMEOUT_SECONDS = 300
MAX_REDIRECTS = 5
DOWNLOAD_ATTEMPTS = 3
SLUG_MAX = 60
SEATTLE = ZoneInfo("America/Los_Angeles")
BLOCK_STATUSES = {403, 429}
REPORT_EXTENSIONS = {"application/pdf": ".pdf"}
ZIP_EXTENSIONS = {".docx", ".xlsx", ".pptx"}
VERSION_WORD = re.compile(r"v\d+[a-z]?")
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
PAGE_LISTS = {
    "Attachments": "ctl00_ContentPlaceHolder1_lblAttachments2",
    "Supporting documents": "ctl00_ContentPlaceHolder1_lblAttachments2Supporting",
}

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT
last_hit: dict[str, float] = {}
blocked_hosts: set[str] = set()


class Blocked(Exception):
    pass


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_request(url: str, status, size: int) -> None:
    new = not REQUESTS_LOG.exists()
    with REQUESTS_LOG.open("a") as out:
        if new:
            out.write("time_utc\turl\tstatus\tbytes\n")
        out.write(f"{utc_now()}\t{url}\t{status}\t{size}\n")


def load_last_hits() -> None:
    """Carry the per-host gap across runs, including the print script's requests."""
    if not REQUESTS_LOG.exists():
        return
    for line in REQUESTS_LOG.read_text().splitlines()[1:]:
        stamp, url = line.split("\t")[:2]
        when = (
            datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
            .replace(tzinfo=UTC)
            .timestamp()
        )
        last_hit[urlparse(url).hostname] = when + 1


def polite_get(url: str, params=None) -> requests.Response:
    """GET with the per-host gap before every request, redirect hops included."""
    for _ in range(MAX_REDIRECTS):
        response = single_get(url, params)
        if not response.is_redirect:
            return response
        url = urljoin(response.url, response.headers["Location"])
        params = None
    raise requests.TooManyRedirects(url)


def single_get(url: str, params=None) -> requests.Response:
    host = urlparse(url).hostname
    if host in blocked_hosts:
        raise Blocked(f"{host} blocked earlier in this run")
    wait = last_hit.get(host, 0) + MIN_GAP_SECONDS - time.time()
    if wait > 0:
        time.sleep(wait)
    try:
        response = session.get(
            url, params=params, timeout=TIMEOUT_SECONDS, allow_redirects=False
        )
    except requests.RequestException as error:
        last_hit[host] = time.time()
        log_request(url, f"ERR {type(error).__name__}", 0)
        raise
    last_hit[host] = time.time()
    log_request(response.url, response.status_code, len(response.content))
    if response.status_code in BLOCK_STATUSES or looks_like_bot_check(response):
        blocked_hosts.add(host)
        raise Blocked(f"{response.url} returned {response.status_code}")
    return response


def looks_like_bot_check(response: requests.Response) -> bool:
    if "html" not in response.headers.get("Content-Type", ""):
        return False
    head = response.text[:5000].lower()
    return "captcha" in head or "are you a robot" in head or "cf-challenge" in head


def bill_key(bill: str) -> str:
    return bill.replace(" ", "-")


def load_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matter(bill: str) -> dict:
    return load_json(API_DIR / f"{bill_key(bill)}_matters-filter.json")[0]


def api_part(bill: str, part: str):
    return load_json(API_DIR / f"{bill_key(bill)}_{part}.json")


def seattle_date(utc_stamp: str) -> str:
    return (
        datetime.fromisoformat(utc_stamp)
        .replace(tzinfo=UTC)
        .astimezone(SEATTLE)
        .date()
        .isoformat()
    )


def slugify(name: str) -> str:
    """Lowercase ascii words joined by hyphens, cut to SLUG_MAX, keeping a trailing version word like v3a."""
    ascii_name = (
        unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    )
    words = re.findall(r"[a-z0-9]+", ascii_name.replace("'", ""))
    tail = words[-1:] if words and VERSION_WORD.fullmatch(words[-1]) else []
    head = words[: len(words) - len(tail)]
    while head and len("-".join(head + tail)) > SLUG_MAX:
        head.pop()
    return "-".join(head + tail)


def unique_slug(name: str, used: set[str]) -> str:
    slug = slugify(name)
    candidate, number = slug, 2
    while candidate in used:
        candidate = f"{slug[: SLUG_MAX - 3]}-{number}"
        number += 1
    used.add(candidate)
    return candidate


def fetch_api() -> None:
    """Save the matter, attachments, histories, versions and version texts of each bill as the API returns them."""
    for bill in BILLS:
        key = bill_key(bill)
        matters = polite_get(
            f"{API}/matters", {"$filter": f"MatterFile eq '{bill}'"}
        ).json()
        save_json(API_DIR / f"{key}_matters-filter.json", matters)
        if len(matters) != 1:
            print(f"{bill}: {len(matters)} matters found", file=sys.stderr)
            continue
        matter_id = matters[0]["MatterId"]
        for part in ["attachments", "histories", "versions"]:
            save_json(
                API_DIR / f"{key}_{part}.json",
                polite_get(f"{API}/matters/{matter_id}/{part}").json(),
            )
        # The versions endpoint gives the text id as Key and the version number as Value.
        for version in api_part(bill, "versions"):
            text = polite_get(
                f"{API}/matters/{matter_id}/texts/{version['Key']}"
            ).json()
            save_json(API_DIR / f"{key}_text-v{version['Value']}.json", text)


def page_url(bill: str) -> str:
    return load_json(PAGES_DIR / f"{bill_key(bill)}_url.json")["url"]


def gateway_url(bill: str) -> str:
    return f"{WEB}/gateway.aspx?M=L&ID=/matter.aspx?key={matter(bill)['MatterId']}"


def fetch_pages() -> None:
    """Save each bill's LegislationDetail page, found through Legistar's gateway redirect from the MatterId."""
    for bill in BILLS:
        response = polite_get(gateway_url(bill))
        PAGES_DIR.mkdir(parents=True, exist_ok=True)
        (PAGES_DIR / f"{bill_key(bill)}.html").write_bytes(response.content)
        save_json(
            PAGES_DIR / f"{bill_key(bill)}_url.json",
            {"url": response.url, "fetched_at": utc_now()},
        )


def page_lists(bill: str) -> dict[str, list[dict]]:
    soup = BeautifulSoup(
        (PAGES_DIR / f"{bill_key(bill)}.html").read_bytes(), "html.parser"
    )
    lists = {}
    for label, element_id in PAGE_LISTS.items():
        span = soup.find(id=element_id)
        links = span.find_all("a", href=True) if span else []
        lists[label] = [
            {"name": link.get_text(strip=True), "href": urljoin(WEB, link["href"])}
            for link in links
        ]
    return lists


def compare() -> None:
    """Compare each page's Attachments and Supporting documents lists with the API's attachments, in order."""
    report = {}
    for bill in BILLS:
        api = sorted(
            api_part(bill, "attachments"), key=lambda a: a["MatterAttachmentSort"]
        )
        lists = page_lists(bill)
        expected = {
            "Attachments": [
                a["MatterAttachmentName"]
                for a in api
                if not a["MatterAttachmentIsSupportingDocument"]
            ],
            "Supporting documents": [
                a["MatterAttachmentName"]
                for a in api
                if a["MatterAttachmentIsSupportingDocument"]
            ],
        }
        report[bill] = {
            "api_count": len(api),
            "page_count": sum(len(links) for links in lists.values()),
            "hidden_from_page": [
                a["MatterAttachmentName"]
                for a in api
                if not a["MatterAttachmentShowOnInternetPage"]
            ],
        }
        for label, links in lists.items():
            names = [link["name"] for link in links]
            report[bill][label] = {
                "page": names,
                "same_names_in_same_order": names == expected[label],
            }
            if names != expected[label]:
                report[bill][label]["api"] = expected[label]
        summary = {
            label: report[bill][label]["same_names_in_same_order"]
            for label in PAGE_LISTS
        }
        print(bill, report[bill]["api_count"], report[bill]["page_count"], summary)
    save_json(COMPARISON, report)


def attachment_items(bill: str) -> tuple[list[dict], set[str]]:
    key, matter_id = bill_key(bill), matter(bill)["MatterId"]
    used: set[str] = set()
    items = []
    for attachment in sorted(
        api_part(bill, "attachments"), key=lambda a: a["MatterAttachmentSort"]
    ):
        name = attachment["MatterAttachmentName"]
        date = seattle_date(attachment["MatterAttachmentLastModifiedUtc"])
        extension = Path(attachment["MatterAttachmentFileName"]).suffix.lower()
        items.append(
            {
                "file": f"corpus/city-council/bills/{key}/{date}_{unique_slug(name, used)}{extension}",
                "title": f"{bill}: {name}",
                "date": date,
                "date_kind": "published",
                "source_url": attachment["MatterAttachmentHyperlink"],
                "found_on": f"{API}/matters/{matter_id}/attachments",
                "kind": "bill attachment",
                "bill": bill,
            }
        )
    return items, used


def version_items(bill: str, used: set[str]) -> list[dict]:
    """One Legislation Text report per version, from the links the print script read off the page."""
    key = bill_key(bill)
    links = load_json(PAGES_DIR / f"{key}_version-links.json", {}).get("versions", [])
    items = []
    for link in links:
        version = link["version"]
        text = api_part(bill, f"text-v{version}")
        date = seattle_date(text["MatterTextLastModifiedUtc"])
        slug = unique_slug(f"legislation text v{version}", used)
        items.append(
            {
                "file": f"corpus/city-council/bills/{key}/{date}_{slug}",
                "title": f"{bill}: Legislation Text, version {version}",
                "date": date,
                "date_kind": "published",
                "source_url": link["legislation_text"],
                "found_on": page_url(bill),
                "kind": "version",
                "bill": bill,
            }
        )
    return items


def planned_items() -> list[dict]:
    items = []
    for bill in BILLS:
        attachments, used = attachment_items(bill)
        items += attachments + version_items(bill, used)
    return items


def already_saved(entry: dict | None) -> bool:
    if not entry:
        return False
    path = FULL / entry["file"]
    return (
        path.exists()
        and path.stat().st_size == entry["bytes"]
        and sha256_of(path) == entry["sha256"]
    )


def download_once(item: dict) -> tuple[bytes | None, str]:
    response = polite_get(item["source_url"])
    if response.status_code != 200:
        return None, f"HTTP {response.status_code}"
    declared = response.headers.get("Content-Length")
    if declared and int(declared) != len(response.content):
        return None, f"truncated: {len(response.content)} of {declared} bytes"
    content_type = response.headers.get("Content-Type", "").split(";")[0].strip()
    if "html" in content_type:
        return None, f"got {content_type} instead of a document"
    return response.content, content_type


def download() -> None:
    downloads = {entry["file"]: entry for entry in load_json(DOWNLOADS, [])}
    failures = []
    for item in planned_items():
        if item["kind"] == "version":
            match = next(
                (
                    e
                    for e in downloads.values()
                    if e["source_url"] == item["source_url"]
                ),
                None,
            )
            if match:
                item["file"] = match["file"]
        if already_saved(downloads.get(item["file"])):
            continue
        content, detail = None, ""
        for _ in range(DOWNLOAD_ATTEMPTS):
            try:
                content, detail = download_once(item)
            except Blocked as error:
                detail = f"blocked: {error}"
                break
            except requests.RequestException as error:
                detail = f"{type(error).__name__}: {error}"
                continue
            if content is not None or not detail.startswith("truncated"):
                break
        if content is None:
            failures.append(
                {
                    "file": item["file"],
                    "source_url": item["source_url"],
                    "error": detail,
                }
            )
            print("FAILED", item["source_url"], detail, file=sys.stderr)
            continue
        if item["kind"] == "version":
            item["file"] += REPORT_EXTENSIONS.get(detail, ".bin")
        path = FULL / item["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        downloads[item["file"]] = {
            **item,
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "content_type": detail,
            "fetched_at": utc_now(),
        }
        save_json(DOWNLOADS, list(downloads.values()))
        print(f"saved {item['file']} ({len(content)} bytes)")
    save_json(FAILURES, failures)
    print(f"{len(downloads)} downloads on record, {len(failures)} failures")


def write_records() -> None:
    entries = load_json(DOWNLOADS, []) + load_json(PRINTS, [])
    fields = [
        "file",
        "title",
        "date",
        "date_kind",
        "source_url",
        "found_on",
        "kind",
        "bill",
    ]
    with RECORDS.open("w") as out:
        for entry in sorted(entries, key=lambda e: (BILLS.index(e["bill"]), e["file"])):
            path = FULL / entry["file"]
            record = {field: entry[field] for field in fields}
            record |= {
                "bytes": path.stat().st_size,
                "sha256": sha256_of(path),
                "fetched_at": entry["fetched_at"],
            }
            if (record["bytes"], record["sha256"]) != (entry["bytes"], entry["sha256"]):
                raise ValueError(f"{entry['file']} changed on disk since it was saved")
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{len(entries)} records written")


def opens(path: Path) -> str:
    if path.suffix == ".pdf":
        reader = PdfReader(path)
        if reader.is_encrypted:
            reader.decrypt("")
        return f"pdf {len(reader.pages)} pages{' (encrypted)' if reader.is_encrypted else ''}"
    if path.suffix in ZIP_EXTENSIONS:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
        if bad:
            raise zipfile.BadZipFile(f"bad member {bad}")
        return "zip ok"
    raise ValueError(f"no check for {path.suffix}")


def verify() -> None:
    records = [json.loads(line) for line in RECORDS.read_text().splitlines()]
    problems = []
    for record in records:
        path = FULL / record["file"]
        if not path.exists():
            problems.append(f"missing {record['file']}")
            continue
        if (
            path.stat().st_size != record["bytes"]
            or sha256_of(path) != record["sha256"]
        ):
            problems.append(f"size or sha256 differs: {record['file']}")
        try:
            print(f"{record['file']}: {opens(path)}")
        except Exception as error:  # noqa: BLE001 - every failure to open is reported, none is fatal
            problems.append(
                f"does not open: {record['file']}: {type(error).__name__}: {error}"
            )
    on_disk = {str(p.relative_to(FULL)) for p in BILLS_DIR.rglob("*") if p.is_file()}
    unrecorded = sorted(on_disk - {r["file"] for r in records})
    problems += [f"file without a record: {name}" for name in unrecorded]
    by_bill = {bill: {} for bill in BILLS}
    for record in records:
        by_bill[record["bill"]][record["kind"]] = (
            by_bill[record["bill"]].get(record["kind"], 0) + 1
        )
    total_bytes = sum(r["bytes"] for r in records)
    print(json.dumps(by_bill, indent=1))
    print(f"{len(records)} records, {total_bytes} bytes ({total_bytes / 1e6:.1f} MB)")
    print("problems:", problems or "none")


STEPS = {
    "api": fetch_api,
    "pages": fetch_pages,
    "compare": compare,
    "download": download,
    "records": write_records,
    "verify": verify,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=STEPS)
    args = parser.parse_args()
    COLLECT.mkdir(parents=True, exist_ok=True)
    load_last_hits()
    STEPS[args.step]()


if __name__ == "__main__":
    main()
