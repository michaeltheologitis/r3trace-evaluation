import collections
import json

import pytest

from demo_evals.benchmarks.running_example_2 import selection

COUNCIL_POST = "city-council/news/2026-07-28_council-post.pdf"


def record(path, date="2026-07-28", collector="wordpress", kind="post print", **more):
    """A collector record of the corpus file at ``path``, a Council post by default."""
    return {
        "path": path,
        "date": date,
        "collector": collector,
        "kind": kind,
        "site": "council.seattle.gov",
        **more,
    }


def district(path, kind, date="2026-08-26", **more):
    return record(f"school-district/{path}", date, "school-district", kind, **more)


BOARD_PORTAL = district("board/2026-08-26_meeting/agenda-packet.pdf", "board document")
BOARD_ARCHIVE = district(
    "board/2026-06-03_meeting/page.pdf",
    "board meeting page print",
    "2026-06-03",
    collected_from="archive",
)
DISTRICT_NEWS = district("news/2026-09-03_free-meals.pdf", "news print", "2026-09-03")
BUDGET_BOOK = district("budget/2026-07-07_budget-book.pdf", "budget book", "2026-07-07")
CULINARY_PAGE = district("pages/2026-11-12_culinary.pdf", "page print", "2026-11-12")
OCTOBER_1 = record(
    "mayor/2026-10-01_statement.pdf", "2026-10-01", site="wilson.seattle.gov"
)
BILL_OF_2025 = record(
    "city-council/bills/CB-121116/2025-09-23_summary.docx",
    "2025-09-23",
    "legistar-bills",
    "bill attachment",
)
BILL_PAGE = record(
    "city-council/bills/CB-121240/2026-11-12_legislation-detail-page.pdf",
    "2026-11-12",
    "legistar-bills",
    "bill page print",
)
CITY_BUDGET_BOOK = record(
    "city-council/budget/2026-10-09_proposed-budget.pdf",
    "2026-10-09",
    "legistar-meetings",
    "budget book",
)


@pytest.mark.parametrize(
    ("kept", "part"),
    [
        (BOARD_PORTAL, selection.BY_ORGANIZATION),
        (BOARD_ARCHIVE, selection.BY_ORGANIZATION),
        (CULINARY_PAGE, selection.BY_ORGANIZATION),
        (DISTRICT_NEWS, None),
        (BUDGET_BOOK, None),
        (record(COUNCIL_POST), None),
        (OCTOBER_1, selection.BY_WINDOW),
        (BILL_OF_2025, selection.BY_WINDOW),
        (BILL_PAGE, selection.BY_WINDOW),
        (CITY_BUDGET_BOOK, selection.BY_WINDOW),
        (record(COUNCIL_POST, "2026-04-28"), selection.BY_WINDOW),
        (record(COUNCIL_POST, "2026-04-29"), None),
        (record(COUNCIL_POST, "2026-09-30"), None),
    ],
)
def test_the_district_keeps_only_its_news_and_budget_book_and_every_file_its_window(
    kept, part
):
    assert selection.left_out_by(kept) == part


def test_of_identical_texts_only_the_first_by_path_is_kept():
    records = [
        record("sustainability-office/2026-04-29_initiative.pdf"),
        record("mayor/2026-04-29_initiative.pdf"),
        record("mayor/2026-04-29_announcement.pdf"),
    ]
    texts = {
        "sustainability-office/2026-04-29_initiative.pdf": b"Every Child Ready",
        "mayor/2026-04-29_initiative.pdf": b"Every Child Ready",
        "mayor/2026-04-29_announcement.pdf": b"Free meals for every student",
    }

    kept, left_out = selection.select(records, texts)

    assert [record["path"] for record in kept] == [
        "mayor/2026-04-29_announcement.pdf",
        "mayor/2026-04-29_initiative.pdf",
    ]
    assert left_out == {selection.BY_IDENTICAL_TEXT: 1}


def test_a_text_identical_to_a_file_left_out_is_still_kept():
    records = [BOARD_PORTAL, DISTRICT_NEWS]
    texts = {BOARD_PORTAL["path"]: b"Free meals", DISTRICT_NEWS["path"]: b"Free meals"}

    kept, left_out = selection.select(records, texts)

    assert kept == [DISTRICT_NEWS]
    assert left_out == {selection.BY_ORGANIZATION: 1}


@pytest.mark.parametrize(
    ("source", "rule"),
    [
        (record(COUNCIL_POST), "council-posts"),
        (OCTOBER_1, "mayor-posts"),
        (BILL_OF_2025, "council-bills"),
        (CITY_BUDGET_BOOK, "city-budget-book"),
        (BOARD_PORTAL, "district-board-portal"),
        (BOARD_ARCHIVE, "district-board-archive"),
        (DISTRICT_NEWS, "district-news"),
    ],
)
def test_each_file_is_put_down_to_the_collections_rule_that_took_it(source, rule):
    assert selection.source_rule(source) == rule


def test_a_corpus_file_without_a_record_is_refused(tmp_path):
    (tmp_path / "corpus" / "mayor").mkdir(parents=True)
    (tmp_path / "corpus" / "mayor" / "post.pdf").write_bytes(b"%PDF")
    for collector in selection.COLLECTORS:
        (tmp_path / "_collect" / collector).mkdir(parents=True)
        (tmp_path / "_collect" / collector / selection.RECORDS).write_text("")

    with pytest.raises(
        ValueError, match=r"1 files without a record \['mayor/post.pdf'\]"
    ):
        selection.corpus_records(tmp_path, tmp_path / "_collect")


def test_the_kept_originals_and_texts_are_copied_at_their_paths(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    for path, content in {
        "corpus/mayor/post.pdf": b"%PDF post",
        "corpus-text/mayor/post.pdf.txt": b"post",
        "corpus/mayor/left-out.pdf": b"%PDF left out",
    }.items():
        (source / path).parent.mkdir(parents=True, exist_ok=True)
        (source / path).write_bytes(content)
    (target / "corpus" / "stale").mkdir(parents=True)
    (target / "corpus" / "stale" / "old.pdf").write_bytes(b"%PDF old")

    selection.copy_corpus([record("mayor/post.pdf")], source, target)

    assert sorted(
        path.relative_to(target).as_posix()
        for path in target.rglob("*")
        if path.is_file()
    ) == ["corpus-text/mayor/post.pdf.txt", "corpus/mayor/post.pdf"]
    assert (target / "corpus" / "mayor" / "post.pdf").read_bytes() == b"%PDF post"


def test_the_selection_lists_the_corpus_449_files_and_1408046_tokens():
    lines = (selection.FOLDER / selection.SELECTION).read_text("utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    corpus = selection.FOLDER / selection.CORPUS
    files = sorted(
        path.relative_to(corpus).as_posix()
        for path in corpus.rglob("*")
        if path.is_file()
    )

    assert [row["path"] for row in rows] == files
    assert sum(row["tokens"] for row in rows) == 1_408_046
    assert collections.Counter(row["org"] for row in rows) == {
        "city-council": 291,
        "mayor": 82,
        "school-district": 54,
        "sustainability-office": 22,
    }


def test_documents_md_links_each_file_with_its_title_and_web_address():
    row = {
        "path": "mayor/2026-07-23_statement.pdf",
        "date": "2026-07-23",
        "org": "mayor",
        "title": "Statement | Mayor Wilson",
        "source_url": "https://wilson.seattle.gov/2026/07/23/statement/",
    }

    table = selection.documents_table([row])

    assert table.splitlines()[-1] == (
        "| [mayor/2026-07-23_statement.pdf](corpus/mayor/2026-07-23_statement.pdf) "
        "| 2026-07-23 | mayor | Statement \\| Mayor Wilson "
        "| <https://wilson.seattle.gov/2026/07/23/statement/> |"
    )
