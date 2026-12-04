"""Builds running-example-2's corpus: the files of the source collection that rule B
keeps, chosen by the collector records in ``_collect/`` beside this module.

    uv run python -m demo_evals.benchmarks.running_example_2.selection <source folder>

The source folder is the source collection's, which is not in the repo: pass its path.

Rule B, applied to every file of the source's ``corpus/`` with no exceptions:

1. All four organizations, but from Seattle Public Schools only its news posts and its
   2026–27 budget book, none of its board and committee meeting files.
2. Only files whose record is dated Apr 29 – Sep 30, 2026, both days included.
3. A file whose text (its ``corpus-text/`` copy, byte for byte) is identical to one
   already kept is kept once: the first by corpus path, sorted.

The kept originals are copied to ``corpus/`` beside this module and their texts to
``corpus-text/``, at the same paths, both rebuilt from scratch; ``selection.jsonl`` gets
one row per kept file (path, date, org, source rule, tokens, title, web address and the
page it was found on), ``documents.md`` a table of them, and the counts are logged. Tokens
are tiktoken ``o200k_base``, ``encode_ordinary`` over each text.
"""

import argparse
import collections
import json
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path

import structlog
import tiktoken

FOLDER = Path(__file__).parent
NO_SOURCE = "pass the source folder: the source collection's, which is not in the repo"
COLLECTORS = ("wordpress", "legistar-bills", "legistar-meetings", "school-district")
COLLECT = FOLDER / "_collect"
RECORDS = "records.jsonl"
CORPUS = "corpus"
CORPUS_TEXT = "corpus-text"
TEXT_SUFFIX = ".txt"
SELECTION = "selection.jsonl"
DOCUMENTS = "documents.md"
ENCODING = "o200k_base"

FIRST_DAY = "2026-04-29"
LAST_DAY = "2026-09-30"
ORGANIZATIONS = ("city-council", "mayor", "school-district", "sustainability-office")
DISTRICT = "school-district"
DISTRICT_KEPT = ("district-news", "district-budget-book")
BY_ORGANIZATION = "organization"
BY_WINDOW = "window"
BY_IDENTICAL_TEXT = "identical text"

WORDPRESS_OWNERS = {
    "wilson.seattle.gov": "mayor",
    "council.seattle.gov": "council",
    "greenspace.seattle.gov": "ose",
}
WORDPRESS_KINDS = {"post print": "posts", "linked document": "linked"}
MEETINGS_RULES = {
    "minutes": "council-minutes",
    "agenda item attachment": "budget-committee",
    "balancing package": "budget-committee",
    "budget office presentation": "budget-committee",
    "budget book": "city-budget-book",
}
DISTRICT_RULES = {
    "news print": "district-news",
    "budget book": "district-budget-book",
    "page print": "district-culinary-page",
    "board document": "district-board",
    "board meeting page print": "district-board",
}
ARCHIVE_SUFFIX = "-archive"
PORTAL_SUFFIX = "-portal"

log = structlog.get_logger()


def source_rule(record: dict) -> str:
    """The source collection's rule that took ``record``'s file, one per row of the
    README's "Where it came from"; the district's board files are split into the
    board portal's and the older archive's, as that table splits them."""
    collector, kind = record["collector"], record["kind"]
    if collector == "wordpress":
        return f"{WORDPRESS_OWNERS[record['site']]}-{WORDPRESS_KINDS[kind]}"
    if collector == "legistar-bills":
        return "council-bills"
    if collector == "legistar-meetings":
        return MEETINGS_RULES[kind]
    rule = DISTRICT_RULES[kind]
    if rule == "district-board":
        return rule + (
            ARCHIVE_SUFFIX if record.get("collected_from") else PORTAL_SUFFIX
        )
    return rule


def organization(record: dict) -> str:
    """The organization whose folder of the corpus holds ``record``'s file."""
    folder = record["path"].split("/")[0]
    if folder not in ORGANIZATIONS:
        raise ValueError(f"{record['path']} is in no organization's folder")
    return folder


def left_out_by(record: dict) -> str | None:
    """The part of rule B that leaves ``record``'s file out, before texts are compared:
    ``BY_ORGANIZATION`` for the district's files other than its news posts and budget
    book, ``BY_WINDOW`` for a file dated outside Apr 29 – Sep 30, 2026; ``None`` when
    both parts keep it."""
    if organization(record) == DISTRICT and source_rule(record) not in DISTRICT_KEPT:
        return BY_ORGANIZATION
    if not FIRST_DAY <= record["date"] <= LAST_DAY:
        return BY_WINDOW
    return None


def select(
    records: Iterable[dict], texts: Mapping[str, bytes]
) -> tuple[list[dict], collections.Counter[str]]:
    """The records rule B keeps, sorted by path, and how many each part left out; a
    file whose text in ``texts`` (by path) is identical to a kept one's is left out,
    so of identical texts the first by path is kept."""
    kept, left_out, seen = [], collections.Counter(), set()
    for record in sorted(records, key=lambda record: record["path"]):
        part = left_out_by(record)
        if part is None and texts[record["path"]] in seen:
            part = BY_IDENTICAL_TEXT
        if part:
            left_out[part] += 1
            continue
        seen.add(texts[record["path"]])
        kept.append(record)
    return kept, left_out


def corpus_records(source: Path, collect: Path = COLLECT) -> list[dict]:
    """The collector record in ``collect`` of each file in ``source``'s corpus, with
    its ``path`` below ``corpus/`` and its ``collector``; refused when a file has no
    record or no text. Records of files no longer in the corpus are skipped."""
    corpus = source / CORPUS
    records = {}
    for collector in COLLECTORS:
        lines = (collect / collector / RECORDS).read_text(encoding="utf-8")
        for line in lines.splitlines():
            record = json.loads(line)
            path = record["file"].removeprefix(f"{CORPUS}/")
            records[path] = {**record, "path": path, "collector": collector}
    files = {
        path.relative_to(corpus).as_posix()
        for path in corpus.rglob("*")
        if path.is_file()
    }
    without_record = sorted(files - records.keys())
    without_text = sorted(
        path for path in files if not text_path(source, path).is_file()
    )
    if without_record or without_text:
        raise ValueError(
            f"{corpus}: {len(without_record)} files without a record "
            f"{without_record[:5]}, {len(without_text)} without a text {without_text[:5]}"
        )
    return [records[path] for path in sorted(files)]


def text_path(folder: Path, path: str) -> Path:
    return folder / CORPUS_TEXT / f"{path}{TEXT_SUFFIX}"


def copy_corpus(kept: list[dict], source: Path, target: Path) -> None:
    """Copies each kept file's original and text from ``source`` to ``target``, whose
    ``corpus/`` and ``corpus-text/`` are rebuilt from scratch."""
    for folder in (CORPUS, CORPUS_TEXT):
        shutil.rmtree(target / folder, ignore_errors=True)
    for record in kept:
        path = record["path"]
        for origin, copy in (
            (source / CORPUS / path, target / CORPUS / path),
            (text_path(source, path), text_path(target, path)),
        ):
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, copy)


def documents_table(rows: list[dict]) -> str:
    """``documents.md``: one table row per kept file, its path linked into ``corpus/``,
    with its date, organization, title and original web address."""
    lines = [
        "# Documents",
        "",
        (
            f"The {len(rows)} files of [corpus/](corpus/), by path, from "
            f"[`{SELECTION}`]({SELECTION}): each file's date, organization, title and "
            "original web address, from its collector's record in [_collect/](_collect/). "
            "Written by `selection.py`."
        ),
        "",
        "| File | Date | Organization | Title | Web address |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        path, title = row["path"], row["title"].replace("|", "\\|")
        lines.append(
            f"| [{path}]({CORPUS}/{path}) | {row['date']} | {row['org']} | {title} "
            f"| <{row['source_url']}> |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build running-example-2's corpus.")
    parser.add_argument("source", nargs="?", type=Path, help="the source folder")
    source = parser.parse_args().source
    if source is None:
        parser.error(NO_SOURCE)
    records = corpus_records(source)
    texts = {
        record["path"]: text_path(source, record["path"]).read_bytes()
        for record in records
    }
    kept, left_out = select(records, texts)
    copy_corpus(kept, source, FOLDER)
    encoding = tiktoken.get_encoding(ENCODING)
    rows = [
        {
            "path": record["path"],
            "date": record["date"],
            "org": organization(record),
            "rule": source_rule(record),
            "tokens": len(encoding.encode_ordinary(texts[record["path"]].decode())),
            "title": record["title"],
            "source_url": record["source_url"],
            "found_on": record["found_on"],
        }
        for record in kept
    ]
    (FOLDER / SELECTION).write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (FOLDER / DOCUMENTS).write_text(documents_table(rows), encoding="utf-8")
    for key in ("org", "rule"):
        files, tokens = collections.Counter(), collections.Counter()
        for row in rows:
            files[row[key]] += 1
            tokens[row[key]] += row["tokens"]
        for name, count in files.most_common():
            log.info("kept", **{key: name}, files=count, tokens=tokens[name])
    log.info("left_out", corpus=len(records), **dict(left_out))
    log.info(
        "selected",
        files=len(rows),
        tokens=sum(row["tokens"] for row in rows),
        out=str(FOLDER),
    )


if __name__ == "__main__":
    main()
