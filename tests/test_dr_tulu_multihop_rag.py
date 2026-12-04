import json

import pytest
from conftest import MULTIHOP_RAG_CORPUS, MULTIHOP_RAG_FILES

from demo_evals.benchmarks.multihop_rag import multihop_rag
from demo_evals.methods.dr_tulu import multihop_rag as form

CHIP_TASK = "4"
DELTA_URL = "https://corpus.local/chunks/4"
DELTA_HEADER = "[DOC] Delta | Herald | 2023-12-24"
LONG_SENTENCES = 400


def task(identifier=CHIP_TASK, variant=multihop_rag.PLAIN):
    return next(t for t in multihop_rag.tasks(variant) if t.id == identifier)


def test_the_question_is_the_tasks_alone(multihop_rag_downloads):
    chips = task()

    assert form.question(chips) == chips.question


def test_a_passage_is_each_chunk_of_the_tasks_articles_under_its_front_matter(
    multihop_rag_downloads,
):
    rows = form.rows(task())

    assert [row["id"] for row in rows] == ["0", "1", "3", "4", "5"]
    assert rows[3] == {
        "id": "4",
        "url": DELTA_URL,
        "contents": "---\ntitle: Delta\nauthor: Herald\ndate: 2023-12-24\n---\n"
        "Profits rose. Delta Co expects its new chip to ship to customers in 2024. "
        "3 suppliers agreed.",
    }
    alpha = rows[0]["contents"]
    assert alpha.startswith("---\ntitle: Alpha\nauthor: Wire\n")
    assert alpha.endswith(MULTIHOP_RAG_CORPUS[0]["body"])


def test_every_nall_question_searches_the_same_passages(multihop_rag_fillers):
    tasks = list(multihop_rag.tasks("nall"))

    first = form.rows(tasks[0])

    assert len(first) == len(tasks[0].documents)
    assert all(form.rows(other) == first for other in tasks[1:])


def test_a_long_article_is_cut_into_lc_ebgs_overlapping_256_token_chunks(
    multihop_rag_downloads, monkeypatch
):
    delta = MULTIHOP_RAG_CORPUS[4]
    sentences = (f"Sentence {n} is here." for n in range(LONG_SENTENCES))
    long = {**delta, "body": "\n\n".join([delta["body"], *sentences])}
    corpus = [*MULTIHOP_RAG_CORPUS[:4], long, *MULTIHOP_RAG_CORPUS[5:]]
    monkeypatch.setitem(MULTIHOP_RAG_FILES, "corpus.json", corpus)

    rows = [
        row
        for row in form.rows(task())
        if row["contents"].startswith("---\ntitle: Delta")
    ]

    texts = [row["contents"].split("\n---\n", 1)[1] for row in rows]
    assert len(rows) > 3
    assert texts[0].startswith(delta["body"])
    assert texts[-1].endswith(f"Sentence {LONG_SENTENCES - 1} is here.")
    assert texts[1][:20] in texts[0]


def snippet(shown, url=DELTA_URL):
    return f"Title: Delta\nURL: {url}\nSnippet: {shown}"


def test_a_snippet_cites_the_lines_it_shows_and_never_its_articles_doc_line(
    multihop_rag_downloads,
):
    chips = task()
    cited = [{"docid": "4", "shown": snippet("Profits rose. Delta Co expects its")}]

    (quote,) = form.quotes(chips, cited)

    assert quote == {
        "document": "Delta",
        "text": "Profits rose. Delta Co expects its",
        "start": len(DELTA_HEADER) + 1,
        "end": len(DELTA_HEADER) + 1 + len("Profits rose.\nDelta Co expects its"),
        "document_text": "Profits rose.\nDelta Co expects its",
    }
    assert multihop_rag.cited_lines(chips.documents, [quote]) == {13, 14}
    assert 12 in multihop_rag.title_lines(chips.documents)


def test_a_shown_text_also_in_the_doc_line_is_located_in_the_body_alone(
    multihop_rag_downloads,
):
    chips = task()
    document = chips.documents["Delta"]

    (quote,) = form.quotes(chips, [{"docid": "4", "shown": snippet("Delta")}])

    assert document.index("Delta") < len(DELTA_HEADER)
    assert quote["start"] == document.index("Delta Co")
    assert quote["start"] > len(DELTA_HEADER)
    assert multihop_rag.cited_lines(chips.documents, [quote]) == {14}


def test_a_browsed_page_cites_its_whole_passage_without_its_front_matter(
    multihop_rag_downloads,
):
    chips = task()
    page = form.rows(chips)[3]["contents"]
    cited = [{"docid": "4", "shown": snippet(page + "...")}]

    (quote,) = form.quotes(chips, cited)

    assert quote["text"] == page.split("\n---\n", 1)[1]
    assert multihop_rag.cited_lines(chips.documents, [quote]) == {13, 14, 15}


def test_a_snippet_cut_inside_a_character_still_cites_its_lines(
    multihop_rag_downloads,
):
    chips = task()
    cited = [{"docid": "4", "shown": snippet("Profits rose. Delta Co exp\ufffd")}]

    (quote,) = form.quotes(chips, cited)

    assert quote["text"] == "Profits rose. Delta Co exp"
    assert multihop_rag.cited_lines(chips.documents, [quote]) == {13, 14}


@pytest.mark.parametrize(
    "cut", ["---\ntitle: Delta\nauth", "---\ntitle: Del\ufffd", "---\ntitle: Delta\n"]
)
def test_a_snippet_cut_inside_its_front_matter_cites_nothing(
    multihop_rag_downloads, cut
):
    chips = task()

    (quote,) = form.quotes(chips, [{"docid": "4", "shown": snippet(cut)}])

    assert quote["text"] == ""
    assert multihop_rag.cited_lines(chips.documents, [quote]) == set()


@pytest.mark.parametrize("docid", [None, "2", "999"])
def test_a_snippet_of_no_passage_of_the_task_cites_nothing(
    multihop_rag_downloads, docid
):
    cited = [{"docid": docid, "shown": snippet("Short.")}]

    assert form.quotes(task(), cited) == []


def test_a_snippet_not_in_its_article_cites_nothing(multihop_rag_downloads):
    chips = task()
    cited = [{"docid": "4", "shown": snippet("Nothing like this is in Delta.")}]

    (quote,) = form.quotes(chips, cited)

    assert quote["start"] is None
    assert multihop_rag.cited_lines(chips.documents, [quote]) == set()


CITING = (
    'Delta Co. <cite id="3f2a9c81-0,3f2a9c81-7">Delta Co expects its new chip to ship '
    'in 2024.</cite> <cite id="5b1e0d42-4"/> It expects 3 suppliers.'
)


def test_cite_tags_are_taken_out_their_claims_kept():
    assert form.without_cites(CITING) == (
        "Delta Co. Delta Co expects its new chip to ship in 2024.  It expects 3 "
        "suppliers."
    )


def test_luna_reads_the_replys_lines_without_its_cite_tags_its_answer_as_written(
    multihop_rag_downloads, judge_replies
):
    requests = judge_replies(json.dumps({"ranges": []}))

    parsed = json.loads(form.parse(task(), CITING))

    assert parsed == {"answer": CITING, "lines": []}
    (asked,) = requests
    read = asked["messages"][-1]["content"]
    assert "<cite" not in read and "3f2a9c81" not in read
    assert "Delta Co expects its new chip to ship in 2024." in read


def test_the_parsed_lines_drop_each_documents_doc_line_and_keep_the_others(
    multihop_rag_downloads, judge_replies
):
    chips = task()
    reply = "Delta Co (lines 2 to 4, 12 and 13)."
    ranges = [{"start": 2, "end": 4}, {"start": 12, "end": 13}]
    judge_replies(json.dumps({"ranges": ranges}))

    parsed = json.loads(form.parse(chips, reply))

    assert {3, 12} <= multihop_rag.title_lines(chips.documents)
    assert parsed == {"answer": reply, "lines": [2, 4, 13]}
