"""Collect the WordPress sites (Mayor, Council news, OSE blog) for the full running-example corpus.

Rule: every post published 2026-04-29 through 2026-11-11 (WordPress REST API, after/before filters on the
post date), printed to PDF from its public link, plus every document file (PDF, Word, Excel, PowerPoint)
linked from a post's content, on any host, saved as downloaded.

Run with:
  uv run --no-project --with requests --with beautifulsoup4 --with pypdf --with cryptography \
    python -I wordpress.py <phase>
Phases, in order: types, survey, list, docs, print, verify. Every phase is safe to re-run: files already
recorded with matching size and sha256 are skipped.
"""

import datetime
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import zipfile
from pathlib import Path
from urllib.parse import (
    parse_qs,
    parse_qsl,
    unquote,
    urlencode,
    urljoin,
    urlsplit,
    urlunsplit,
)

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from pypdf.errors import PyPdfError

SCRIPTS = Path(__file__).resolve().parent
FULL = SCRIPTS.parents[1]
OUT = FULL / "_collect" / "wordpress"
RAW = OUT / "raw"
RECORDS = OUT / "records.jsonl"
FAILURES = RAW / "failures.jsonl"
DOCUMENT_NAMES = RAW / "document_names.json"
REQUESTS_LOG = OUT / "requests.tsv"
PRINT_SCRIPT = SCRIPTS / "wordpress-print.mjs"

AFTER = "2026-04-29T00:00:00"
BEFORE = "2026-11-12T00:00:00"
PER_PAGE = 100
MIN_GAP_SECONDS = 1.6
TIMEOUT_SECONDS = 180
SLUG_MAX = 60
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
BLOCK_STATUSES = {403, 429}
DOC_EXTENSIONS = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".xlsm", ".ppt", ".pptx"}
GENERIC_LINK_TEXT = {
    "",
    "here",
    "click here",
    "this",
    "link",
    "pdf",
    "read more",
    "download",
    "view",
    "read",
    "letter",
}
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
MEETING_WORDS = re.compile(r"packet|agenda|minutes|session", re.IGNORECASE)

SITES = {
    "mayor": {"base": "https://wilson.seattle.gov", "folder": "corpus/mayor"},
    "council": {
        "base": "https://council.seattle.gov",
        "folder": "corpus/city-council/news",
    },
    "ose": {
        "base": "https://greenspace.seattle.gov",
        "folder": "corpus/sustainability-office",
    },
}
# Public types besides "posts", from the /types listings: pages (none published in the window), media
# (uploaded files, not news posts), and on council.seattle.gov project and profile (none in the window).
# None holds dated news in the window, so only posts are collected; see notes.md.
SURVEY_TYPES = {
    "mayor": ["pages", "media"],
    "council": ["pages", "project", "profile", "media"],
    "ose": ["pages", "media"],
}

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT
last_request_at = {}
blocked_hosts = set()


class Blocked(Exception):
    pass


def utc_now():
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_request(url, status, size):
    new = not REQUESTS_LOG.exists()
    with REQUESTS_LOG.open("a") as log:
        if new:
            log.write("time_utc\turl\tstatus\tbytes\n")
        log.write(f"{utc_now()}\t{url}\t{status}\t{size}\n")


def wait_for_host(host):
    gap = time.monotonic() - last_request_at.get(host, -MIN_GAP_SECONDS)
    if gap < MIN_GAP_SECONDS:
        time.sleep(MIN_GAP_SECONDS - gap)


def get(url, method="GET"):
    """Request one URL, following redirects one hop at a time so each hop is spaced and logged."""
    for _ in range(10):
        host = urlsplit(url).hostname
        if host in blocked_hosts:
            raise Blocked(f"{host} blocked earlier in this run")
        wait_for_host(host)
        try:
            response = session.request(
                method, url, timeout=TIMEOUT_SECONDS, allow_redirects=False
            )
        except requests.RequestException as error:
            log_request(url, f"error:{type(error).__name__}", 0)
            raise
        finally:
            last_request_at[host] = time.monotonic()
        log_request(url, response.status_code, len(response.content))
        if response.status_code in BLOCK_STATUSES or looks_like_bot_check(response):
            blocked_hosts.add(host)
            raise Blocked(f"{url} returned {response.status_code}")
        if not response.is_redirect:
            return response
        url = urljoin(url, response.headers["location"])
    raise requests.TooManyRedirects(url)


def looks_like_bot_check(response):
    if "text/html" not in response.headers.get("content-type", ""):
        return False
    head = response.text[:20000].lower()
    return "cf-chl" in head or "captcha" in head or "<title>just a moment" in head


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def text_of(html):
    return " ".join(BeautifulSoup(html, "html.parser").get_text(" ").split())


def slugify(text):
    ascii_text = (
        unicodedata.normalize("NFKD", unquote(text))
        .encode("ascii", "ignore")
        .decode()
        .lower()
    )
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    return slug[:SLUG_MAX].rstrip("-") or "untitled"


def unique_name(folder_names, date, slug, ext):
    name, n = f"{date}_{slug}{ext}", 2
    while name in folder_names:
        suffix = f"-{n}"
        name = f"{date}_{slug[: SLUG_MAX - len(suffix)].rstrip('-')}{suffix}{ext}"
        n += 1
    folder_names.add(name)
    return name


# ---------- records ----------


def load_records():
    if not RECORDS.exists():
        return {}
    records = {}
    for line in RECORDS.read_text().splitlines():
        record = json.loads(line)
        records[(record["file"].rsplit("/", 1)[0], record["source_url"])] = record
    return records


def save_records(records):
    ordered = sorted(
        records.values(), key=lambda r: (r["file"].rsplit("/", 1)[0], r["file"])
    )
    RECORDS.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered)
    )


def record_is_complete(record):
    path = FULL / record["file"]
    return (
        path.exists()
        and path.stat().st_size == record["bytes"]
        and sha256(path) == record["sha256"]
    )


def add_failure(entry):
    RAW.mkdir(parents=True, exist_ok=True)
    with FAILURES.open("a") as handle:
        handle.write(json.dumps({**entry, "time": utc_now()}) + "\n")


def not_documents():
    """Links that answered with something other than a document file (e.g. a sign-in page); not retried."""
    if not FAILURES.exists():
        return set()
    failures = [json.loads(line) for line in FAILURES.read_text().splitlines()]
    return {
        f["url"] for f in failures if f.get("error", "").startswith("not a document")
    }


def folder_names(records, folder):
    names = {
        r["file"].rsplit("/", 1)[1]
        for r in records.values()
        if r["file"].rsplit("/", 1)[0] == folder
    }
    names |= {p.name for p in (FULL / folder).glob("*") if p.is_file()}
    return names


# ---------- API listing ----------


def save_raw(name, content):
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / name).write_bytes(content)


def phase_types():
    for key, site in SITES.items():
        response = get(f"{site['base']}/wp-json/wp/v2/types")
        save_raw(f"{key}_types.json", response.content)
        for name, info in response.json().items():
            print(key, name, info.get("rest_base"), info.get("name"))


def list_type(key, rest_base):
    base = SITES[key]["base"]
    items, page, total_pages, total = [], 1, 1, None
    while page <= total_pages:
        url = (
            f"{base}/wp-json/wp/v2/{rest_base}?after={AFTER}&before={BEFORE}"
            f"&per_page={PER_PAGE}&page={page}&orderby=date&order=asc"
        )
        response = get(url)
        response.raise_for_status()
        save_raw(f"{key}_{rest_base}_page{page}.json", response.content)
        total = int(response.headers["X-WP-Total"])
        total_pages = int(response.headers["X-WP-TotalPages"])
        items.extend({**item, "_list_url": url} for item in response.json())
        page += 1
    return items, total


def phase_survey():
    for key, rest_bases in SURVEY_TYPES.items():
        for rest_base in rest_bases:
            items, total = list_type(key, rest_base)
            (RAW / f"{key}_{rest_base}_all.json").write_text(
                json.dumps(items, indent=1)
            )
            print(f"== {key} {rest_base}: X-WP-Total {total}")
            for item in items:
                title = text_of(item.get("title", {}).get("rendered", ""))
                print(
                    " ",
                    item["date"][:10],
                    item.get("mime_type", ""),
                    title[:90],
                    item.get("link"),
                )


def phase_list():
    summary = {}
    for key in SITES:
        items, total = list_type(key, "posts")
        if len(items) != total:
            raise RuntimeError(
                f"{key}: listed {len(items)} posts but X-WP-Total is {total}"
            )
        summary[key] = {"api_total": total, "listed": len(items)}
        (RAW / f"{key}_posts_all.json").write_text(json.dumps(items, indent=1))
        print(key, "posts X-WP-Total", total, "listed", len(items))
    (RAW / "list_summary.json").write_text(json.dumps(summary, indent=1))


def load_posts(key):
    return json.loads((RAW / f"{key}_posts_all.json").read_text())


# ---------- links ----------


def unwrap(url):
    """Undo the email-security (FireEye) and GovDelivery click-tracking wrappers around a link."""
    parts = urlsplit(url)
    if (parts.hostname or "").endswith("fireeye.com"):
        url = parse_qs(parts.query).get("u", [url])[0]
        parts = urlsplit(url)
    if (parts.hostname or "").endswith("govdelivery.com") and "/CL0/" in parts.path:
        url = unquote(url.split("/CL0/", 1)[1].split("/", 1)[0])
    return url


def without_tracking(url):
    parts = urlsplit(url)
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.startswith("utm_")
    ]
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query, safe=":/"), "")
    )


def is_document_url(url):
    parts = urlsplit(url)
    path = unquote(parts.path).lower()
    host = parts.hostname or ""
    if Path(path).suffix in DOC_EXTENSIONS:
        return True
    if host.endswith("legistar.com") and path.endswith("/view.ashx"):
        return True
    if (
        host.endswith("legistar.com")
        and path.endswith("/gateway.aspx")
        and "M=F" in parts.query
    ):
        return True
    return host == "arxiv.org" and path.startswith("/pdf/")


def document_links(post):
    """Document URLs in a post's content, in order, as (url, link text)."""
    soup = BeautifulSoup(post["content"]["rendered"], "html.parser")
    found = []
    for tag in soup.find_all(["a", "iframe", "embed", "object"]):
        href = tag.get("href") or tag.get("src") or tag.get("data")
        if not href:
            continue
        url = without_tracking(unwrap(urljoin(post["link"], href.strip().rstrip("\\"))))
        if urlsplit(url).scheme in ("http", "https") and is_document_url(url):
            found.append(
                (url, " ".join(tag.get_text(" ").split()) if tag.name == "a" else "")
            )
    return found


def planned_documents(key):
    """One entry per distinct document URL on a site, found on the earliest post that links it."""
    documents = {}
    for post in load_posts(key):
        for url, link_text in document_links(post):
            entry = documents.setdefault(
                url,
                {"url": url, "post": post, "link_text": link_text, "linked_from": []},
            )
            if post["link"] not in entry["linked_from"]:
                entry["linked_from"].append(post["link"])
            if not entry["link_text"]:
                entry["link_text"] = link_text
    return list(documents.values())


# ---------- documents ----------


def file_kind(content, url_ext):
    if content.startswith(b"%PDF"):
        return ".pdf"
    if content.startswith(b"PK"):
        return (
            url_ext
            if url_ext in {".docx", ".xlsx", ".xlsm", ".pptx"}
            else ooxml_ext(content)
        )
    if content.startswith(OLE_MAGIC):
        return url_ext if url_ext in {".doc", ".xls", ".ppt"} else ".doc"
    return None


def ooxml_ext(content):
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = archive.namelist()
    for prefix, ext in (("word/", ".docx"), ("xl/", ".xlsx"), ("ppt/", ".pptx")):
        if any(name.startswith(prefix) for name in names):
            return ext
    return None


def disposition_name(response):
    match = re.search(
        r"filename\*?=(?:UTF-8'')?\"?([^\";]+)",
        response.headers.get("content-disposition", ""),
    )
    return unquote(match.group(1)).strip() if match else ""


def own_date(name):
    """A full date written in a document's file name, as (YYYY-MM-DD, kind), or None."""
    candidates = []
    for match in re.finditer(r"(?<!\d)(20\d\d)[-_.]?(\d\d)[-_.]?(\d\d)(?!\d)", name):
        candidates.append((match.group(1), match.group(2), match.group(3)))
    for match in re.finditer(
        r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4}|\d{2})(?![\d.])", name
    ):
        year = match.group(3) if len(match.group(3)) == 4 else f"20{match.group(3)}"
        candidates.append((year, match.group(1), match.group(2)))
    for match in re.finditer(r"(?<!\d)(\d\d)(\d\d)(20\d\d)(?!\d)", name):
        candidates.append((match.group(3), match.group(1), match.group(2)))
    for year, month, day in candidates:
        try:
            date = datetime.date(int(year), int(month), int(day))
        except ValueError:
            continue
        if datetime.date(2020, 1, 1) <= date <= datetime.date(2027, 12, 31):
            return date.isoformat(), "meeting" if MEETING_WORDS.search(
                name
            ) else "published"
    return None


def document_date(file_name, post):
    """The date in the document's own file name if it has a full one, else its post's publication date."""
    stem = Path(file_name).stem if Path(file_name).suffix else file_name
    return own_date(stem) or (post["date"][:10], "published")


def document_title(link_text, file_name):
    """The document's published file name, plus the post's link text when that says something more."""
    stem = (
        Path(file_name).stem
        if Path(file_name).suffix.lower() in DOC_EXTENSIONS
        else file_name
    )
    if link_text.lower().strip(" .:") in GENERIC_LINK_TEXT or slugify(
        link_text
    ) == slugify(stem):
        return file_name
    return f'{file_name} (linked as "{link_text}")'


def published_name(url, names_by_url):
    """The file name a server gives a document: Content-Disposition, else the last part of its URL path."""
    if url in names_by_url:
        return names_by_url[url]
    path_name = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    if Path(path_name.lower()).suffix in DOC_EXTENSIONS:
        return path_name
    try:
        response = get(url, method="HEAD")
    except (Blocked, requests.RequestException):
        return path_name
    names_by_url[url] = disposition_name(response) or path_name
    DOCUMENT_NAMES.write_text(json.dumps(names_by_url, indent=1))
    return names_by_url[url]


def fetch_document(key, entry, records, names, names_by_url):
    folder = SITES[key]["folder"]
    url, post = entry["url"], entry["post"]
    existing = records.get((folder, url))
    if existing and record_is_complete(existing):
        file_name = published_name(url, names_by_url)
        existing["title"] = document_title(entry["link_text"], file_name)
        existing["date"], existing["date_kind"] = document_date(file_name, post)
        return "skipped"
    if url in not_documents():
        return "not a document (earlier run)"
    try:
        response = get(url)
    except Blocked as error:
        add_failure(
            {
                "site": key,
                "url": url,
                "found_on": post["link"],
                "error": f"blocked: {error}",
            }
        )
        return "blocked"
    except requests.RequestException as error:
        add_failure(
            {
                "site": key,
                "url": url,
                "found_on": post["link"],
                "error": type(error).__name__,
            }
        )
        return "failed"
    if response.status_code != 200:
        add_failure(
            {
                "site": key,
                "url": url,
                "found_on": post["link"],
                "status": response.status_code,
            }
        )
        return "failed"
    path_name = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    file_name = disposition_name(response) or path_name
    names_by_url[url] = file_name
    DOCUMENT_NAMES.write_text(json.dumps(names_by_url, indent=1))
    ext = file_kind(
        response.content,
        Path(file_name.lower()).suffix or Path(path_name.lower()).suffix,
    )
    if ext is None:
        add_failure(
            {
                "site": key,
                "url": url,
                "found_on": post["link"],
                "status": response.status_code,
                "error": f"not a document: {response.headers.get('content-type', '')}",
            }
        )
        return "failed"
    stem = Path(file_name).stem if Path(file_name).suffix else file_name
    if not stem or stem.lower() in {"view", "gateway"}:
        stem = entry["link_text"] or "legistar-" + dict(
            parse_qsl(urlsplit(url).query)
        ).get("ID", "file")
    date, date_kind = document_date(file_name, post)
    name = (
        existing["file"].rsplit("/", 1)[1]
        if existing
        else unique_name(names, date, slugify(stem), ext)
    )
    path = FULL / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(response.content)
    partial.replace(path)
    records[(folder, url)] = {
        "file": f"{folder}/{name}",
        "title": document_title(entry["link_text"], file_name),
        "date": date,
        "date_kind": date_kind,
        "source_url": url,
        "found_on": post["link"],
        "kind": "linked document",
        "site": urlsplit(SITES[key]["base"]).hostname,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "fetched_at": utc_now(),
    }
    save_records(records)
    return "saved"


def phase_docs():
    records = load_records()
    names_by_url = (
        json.loads(DOCUMENT_NAMES.read_text()) if DOCUMENT_NAMES.exists() else {}
    )
    summary = {}
    for key in SITES:
        folder = SITES[key]["folder"]
        names = folder_names(records, folder)
        reserve_print_names(key, records, names)
        documents = planned_documents(key)
        (RAW / f"{key}_documents_planned.json").write_text(
            json.dumps(
                [
                    {
                        "url": d["url"],
                        "found_on": d["post"]["link"],
                        "linked_from": d["linked_from"],
                    }
                    for d in documents
                ],
                indent=1,
            )
        )
        outcomes = [
            fetch_document(key, entry, records, names, names_by_url)
            for entry in documents
        ]
        summary[key] = {
            "planned": len(documents),
            **{o: outcomes.count(o) for o in set(outcomes)},
        }
        print(key, summary[key])
    save_records(records)


# ---------- prints ----------


def print_name(post):
    return post["date"][:10], slugify(
        post["slug"] or text_of(post["title"]["rendered"])
    )


def reserve_print_names(key, records, names):
    """Give every post its print file name before documents take names, so post names stay stable."""
    folder = SITES[key]["folder"]
    planned = {}
    for post in load_posts(key):
        existing = records.get((folder, post["link"]))
        if existing:
            planned[post["link"]] = existing["file"].rsplit("/", 1)[1]
            continue
        date, slug = print_name(post)
        candidate = f"{date}_{slug}.pdf"
        if candidate in names and candidate not in planned.values():
            planned[post["link"]] = candidate
            continue
        planned[post["link"]] = unique_name(names, date, slug, ".pdf")
    return planned


def phase_print():
    records = load_records()
    jobs, posts_by_link = [], {}
    for key in SITES:
        folder = SITES[key]["folder"]
        names = folder_names(records, folder)
        planned = reserve_print_names(key, records, names)
        for post in load_posts(key):
            existing = records.get((folder, post["link"]))
            if existing and record_is_complete(existing):
                continue
            out = FULL / folder / planned[post["link"]]
            out.parent.mkdir(parents=True, exist_ok=True)
            jobs.append({"url": post["link"], "out": str(out)})
            posts_by_link[post["link"]] = (key, post)
    print("print jobs:", len(jobs))
    if not jobs:
        return
    jobs_path, results_path = RAW / "print_jobs.json", RAW / "print_results.jsonl"
    jobs_path.write_text(json.dumps(jobs, indent=1))
    results_path.unlink(missing_ok=True)
    node_path = subprocess.run(
        ["npm", "root", "-g"], capture_output=True, text=True, check=True
    ).stdout.strip()
    subprocess.run(
        [
            shutil.which("node"),
            str(PRINT_SCRIPT),
            str(jobs_path),
            str(results_path),
            str(REQUESTS_LOG),
        ],
        env={**os.environ, "NODE_PATH": node_path},
        check=True,
    )
    for line in results_path.read_text().splitlines():
        result = json.loads(line)
        key, post = posts_by_link[result["url"]]
        if not result["ok"]:
            add_failure(
                {
                    "site": key,
                    "url": result["url"],
                    "status": result.get("status"),
                    "error": result["error"],
                }
            )
            continue
        path = Path(result["out"])
        folder = SITES[key]["folder"]
        records[(folder, post["link"])] = {
            "file": f"{folder}/{path.name}",
            "title": text_of(post["title"]["rendered"]),
            "date": post["date"][:10],
            "date_kind": "published",
            "source_url": post["link"],
            "found_on": post["_list_url"],
            "kind": "post print",
            "site": urlsplit(SITES[key]["base"]).hostname,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "fetched_at": result["fetched_at"],
        }
    save_records(records)


# ---------- verify ----------


def check_file(path):
    if path.suffix == ".pdf":
        return f"{len(PdfReader(path).pages)} pages"
    if path.suffix in {".docx", ".xlsx", ".xlsm", ".pptx"}:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("bad zip member")
        return "zip ok"
    if path.read_bytes()[:8] == OLE_MAGIC:
        return "ole ok"
    raise ValueError("unknown file type")


def phase_verify():
    records = load_records()
    problems, counts, total_bytes = [], {}, 0
    for record in records.values():
        path = FULL / record["file"]
        if not record_is_complete(record):
            problems.append(f"size/sha mismatch or missing: {record['file']}")
            continue
        try:
            check_file(path)
        except (PyPdfError, zipfile.BadZipFile, ValueError, KeyError, OSError) as error:
            problems.append(f"does not open: {record['file']}: {error}")
        site_counts = counts.setdefault(record["site"], {})
        site_counts[record["kind"]] = site_counts.get(record["kind"], 0) + 1
        total_bytes += record["bytes"]
    recorded = {FULL / r["file"] for r in records.values()}
    for site in SITES.values():
        for path in (FULL / site["folder"]).iterdir():
            if path.is_file() and path not in recorded:
                problems.append(f"file without record: {path.relative_to(FULL)}")
    by_sha = {}
    for record in records.values():
        by_sha.setdefault(
            (record["file"].rsplit("/", 1)[0], record["sha256"]), []
        ).append(record["file"])
    duplicates = [files for files in by_sha.values() if len(files) > 1]
    print(
        json.dumps(
            {"records": len(records), "bytes": total_bytes, "counts": counts}, indent=1
        )
    )
    print("identical content within a folder:", json.dumps(duplicates, indent=1))
    print("problems:", len(problems))
    for problem in problems:
        print(" ", problem)


if __name__ == "__main__":
    phases = {
        "types": phase_types,
        "survey": phase_survey,
        "list": phase_list,
        "docs": phase_docs,
        "print": phase_print,
        "verify": phase_verify,
    }
    phases[sys.argv[1]]()
