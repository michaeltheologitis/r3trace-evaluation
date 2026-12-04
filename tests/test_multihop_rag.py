import collections
import itertools
import json
import os
import typing

import dotenv
import pytest
from conftest import MULTIHOP_RAG_CORPUS, MULTIHOP_RAG_FILLERS
from r3trace.quotes import locate_quotes

from demo_evals.benchmarks.multihop_rag import multihop_rag
from demo_evals.core import Task

LC_EBG_PILOT_IDS = [
    "763", "572", "1508", "2266", "1254", "756", "2538", "1801", "970", "2002",
    "276", "1393", "939", "792", "2441", "2265", "2373", "2047", "275", "245",
    "2087", "2133", "1943", "2259", "2176", "1223", "1388", "581", "807", "508",
    "2014", "380", "2189", "376", "1267", "2430", "1803", "579", "1022", "1323",
    "1413", "2501", "37", "1518", "14", "2404", "1629", "2017", "820", "962",
]  # fmt: skip
CHIP_QUESTION = "Which company expects its new chip to ship in 2024?"
REPLY = "Delta Co expects its new chip to ship to customers in 2024 (lines 13 and 14)."
NUMBERS_BUT_NO_CITATIONS = (
    "Delta Co. It was the 2nd of 3 chipmakers in the articles to report, on "
    "December 24, 2023, that 500 people would build the chip in 2024."
)
R3TRACE_REPLY_WITH_A_DATE = (
    "Yes. On 2023-12-06, FOX News - Health reported that time-restricted eating could "
    "improve sleep quality, presenting it as a potential benefit."
)
CORRECT = '{"verdict": "correct"}'
INCORRECT = '{"verdict": "incorrect"}'
SAMPLING_PARAMETERS = {"temperature", "top_p", "seed", "max_tokens", "n"}
UNSEEN_LINES = 20
UNSEEN = Task(
    id="chip",
    question=CHIP_QUESTION,
    instructions="AN-INSTRUCTION-LUNA-NEVER-SEES",
    documents={
        "Delta": "\n".join(
            ["[DOC] Delta", *["A-LINE-LUNA-NEVER-SEES"] * (UNSEEN_LINES - 1)]
        )
    },
    gold={
        "answer": "Delta Co",
        "evidence_facts": ["A-FACT-LUNA-NEVER-SEES"],
        "evidence_lines": [1],
    },
    metadata={"question_type": "A-TYPE-LUNA-NEVER-SEES"},
)


GOLD_TITLES = {"0": {"Alpha", "Beta"}, "4": {"Alpha", "Delta"}, "5": {"Beta", "Gamma"}}
EVERY_TITLE = {
    article["title"] for article in MULTIHOP_RAG_CORPUS + MULTIHOP_RAG_FILLERS
}


def tasks_by_id(variant=""):
    return {task.id: task for task in multihop_rag.tasks(variant)}


def parsed_as(answer, lines):
    """An answer and its cited lines as :func:`multihop_rag.parse` writes them."""
    return json.dumps({"answer": answer, "lines": lines})


def ranges_as(*ranges):
    """Luna's reply to a parse that reads ``ranges``, each ``(start, end)``."""
    return json.dumps({"ranges": [{"start": s, "end": e} for s, e in ranges]})


def lc_ebg_metrics(verdict):
    """``verdict``'s LC-EBG metrics, the ones beside the citation metrics."""
    return {name: verdict.metrics[name] for name in ("ans", "evid", "joint")}


def haystack_lines(task):
    """The task's documents joined in order, one entry per line LC-EBG numbers."""
    return "\n".join(task.documents.values()).split("\n")


def quote(documents, name, passage):
    """A quote of ``passage``, found as it is in the document named ``name``."""
    start = documents[name].index(passage)
    end = start + len(passage)
    return {
        "document": name,
        "start": start,
        "end": end,
        "text": passage,
        "document_text": passage,
    }


def header_quote(documents, name, more=""):
    """A quote of the ``[DOC]`` line of the document named ``name``, then ``more``."""
    header = documents[name].split("\n")[0]
    return quote(documents, name, header + more)


def fact_quotes(task):
    """Each gold fact as r3trace locates it in the first document it is found in."""
    quotes = []
    for fact in task.gold["evidence_facts"]:
        for name, text in task.documents.items():
            (found,) = locate_quotes([fact], text)
            if found["start"] is not None:
                quotes.append({"document": name, **found})
                break
    return quotes


def test_tasks_are_the_non_null_queries_whose_evidence_is_found(
    multihop_rag_downloads,
):
    assert sorted(tasks_by_id()) == ["0", "4", "5"]


def test_tasks_come_in_lc_ebgs_seeded_shuffle_order(multihop_rag_downloads):
    assert list(tasks_by_id()) == ["0", "5", "4"]


def test_each_document_is_the_articles_header_then_one_sentence_per_line(
    multihop_rag_downloads,
):
    task = tasks_by_id()["0"]

    assert task.documents["Alpha"] == (
        "[DOC] Alpha | Wire | 2023-10-01\n"
        "Alpha Corp opened a new factory in Ohio on Monday.\n"
        "It will employ 500 people.\n"
        "The mayor praised the move!\n"
        "Critics were less sure?\n"
        "Sales rose 5% in Q3."
    )


@pytest.mark.parametrize(
    ("task_id", "titles"),
    [
        ("0", ["Alpha", "Beta", "Epsilon", "Delta", "Gamma"]),
        ("4", ["Epsilon", "Alpha", "Gamma", "Delta", "Beta"]),
        ("5", ["Delta", "Alpha", "Beta", "Epsilon", "Gamma"]),
    ],
)
def test_documents_are_the_gold_articles_and_distractors_in_lc_ebgs_order(
    multihop_rag_downloads, task_id, titles
):
    assert list(tasks_by_id()[task_id].documents) == titles


@pytest.mark.parametrize(
    ("task_id", "lines"),
    [
        (
            "0",
            {
                1: "Alpha Corp opened a new factory in Ohio on Monday.",
                7: "Beta Inc said its chief executive, Dana Reyes, will step down "
                "in December.",
            },
        ),
        ("4", {5: "It will employ 500 people.", 13: "Profits rose."}),
        (
            "5",
            {
                12: "The board thanked her. analysts expect a successor soon.",
                17: "Gamma Ltd reported record revenue of $2 billion.",
            },
        ),
    ],
)
def test_gold_lines_are_the_first_line_lc_ebg_finds_each_fact_on(
    multihop_rag_downloads, task_id, lines
):
    task = tasks_by_id()[task_id]

    assert task.gold["evidence_lines"] == list(lines)
    assert [haystack_lines(task)[i] for i in lines] == list(lines.values())


def test_gold_holds_the_answer_and_every_fact(multihop_rag_downloads):
    task = tasks_by_id()["4"]

    assert task.gold["answer"] == "Delta Co"
    assert task.gold["evidence_facts"] == [
        "Profits rose. Delta Co expects its new chip to ship to customers in 2024.",
        "It will  employ 500\npeople.",
        "It will employ 500 people.",
    ]
    assert task.metadata == {"question_type": "inference_query"}


def test_there_are_no_instructions_so_the_prompt_is_the_question(
    multihop_rag_downloads,
):
    task = tasks_by_id()["4"]

    assert task.instructions == ""
    assert task.prompt == "Which company expects its new chip to ship in 2024?"


@pytest.mark.parametrize(
    ("variant", "distractors"), [("", 20), ("n50", 50), ("n90", 90), ("n200", 200)]
)
def test_each_variant_asks_every_query_over_its_gold_articles_and_its_count_of_others(
    multihop_rag_fillers, variant, distractors
):
    for task_id, task in tasks_by_id(variant).items():
        assert GOLD_TITLES[task_id] <= set(task.documents)
        assert len(task.documents) == len(GOLD_TITLES[task_id]) + distractors


def test_nall_asks_every_query_over_every_article(multihop_rag_fillers):
    for task in multihop_rag.tasks("nall"):
        assert set(task.documents) == EVERY_TITLE


def test_plain_multihop_rag_is_the_default(multihop_rag_fillers):
    assert list(multihop_rag.tasks()) == list(multihop_rag.tasks(""))


@pytest.mark.parametrize("variant", multihop_rag.VARIANTS)
def test_every_variant_has_plain_multihop_rags_tasks_in_their_order(
    multihop_rag_fillers, variant
):
    def asked(tasks):
        return [(t.id, t.question, t.gold["answer"], t.metadata) for t in tasks]

    tasks = list(multihop_rag.tasks(variant))

    assert [task.id for task in tasks] == ["0", "5", "4"]
    assert asked(tasks) == asked(multihop_rag.tasks())
    assert [t.gold["evidence_facts"] for t in tasks] == [
        t.gold["evidence_facts"] for t in multihop_rag.tasks()
    ]


@pytest.mark.parametrize(
    ("fewer", "more"), list(itertools.pairwise(multihop_rag.VARIANTS))
)
def test_a_variants_articles_are_those_of_the_one_before_it_and_more_distractors(
    multihop_rag_fillers, fewer, more
):
    with_more = tasks_by_id(more)

    for task_id, task in tasks_by_id(fewer).items():
        assert task.documents.items() < with_more[task_id].documents.items()


@pytest.mark.parametrize(
    "variant", [v for v in multihop_rag.VARIANTS if v != multihop_rag.PLAIN]
)
def test_a_variants_gold_lines_hold_the_same_sentences_numbered_in_its_haystack(
    multihop_rag_fillers, variant
):
    plain = tasks_by_id()

    for task_id, task in tasks_by_id(variant).items():
        lines = task.gold["evidence_lines"]
        plain_lines = plain[task_id].gold["evidence_lines"]
        sentences = sorted(haystack_lines(task)[line] for line in lines)
        assert sentences == sorted(
            haystack_lines(plain[task_id])[line] for line in plain_lines
        )
        assert lines != plain_lines


@pytest.mark.parametrize("variant", ["n20", "n7", "all", "nALL"])
def test_an_unknown_variant_is_refused_naming_plain_multihop_rag(
    multihop_rag_downloads, variant
):
    with pytest.raises(ValueError, match="plain multihop-rag, 20 distractors"):
        next(multihop_rag.tasks(variant))


def test_tasks_downloads_both_files_at_the_pinned_revision(multihop_rag_downloads):
    next(multihop_rag.tasks())

    assert sorted(request["filename"] for request in multihop_rag_downloads) == [
        "MultiHopRAG.json",
        "corpus.json",
    ]
    for request in multihop_rag_downloads:
        assert request["repo_id"] == "yixuantt/MultiHopRAG"
        assert request["repo_type"] == "dataset"
        assert request["revision"] == multihop_rag.REVISION


DOCUMENTS = {"A": "[DOC] A\nOne.\nTwo.", "B": "[DOC] B\nThree."}


@pytest.mark.parametrize(
    ("quotes", "lines"),
    [
        ([("A", "One.")], {1}),
        ([("A", "ne")], {1}),
        ([("A", "One.\nTwo.")], {1, 2}),
        ([("A", "[DOC] A\nOne.\nTwo.")], {0, 1, 2}),
        ([("B", "Three.")], {4}),
        ([("A", "Two."), ("B", "Three.")], {2, 4}),
        ([("A", "One.\n")], {1}),
        ([("A", "\nTwo.")], {2}),
        ([("A", "\n")], set()),
        ([], set()),
    ],
)
def test_a_quote_cites_each_line_it_covers_counted_across_the_documents(quotes, lines):
    found = [quote(DOCUMENTS, name, passage) for name, passage in quotes]

    assert multihop_rag.cited_lines(DOCUMENTS, found) == lines


def test_a_quote_not_found_cites_nothing():
    not_found = {
        "document": "A",
        "start": None,
        "end": None,
        "text": "Four.",
        "document_text": None,
    }

    assert multihop_rag.cited_lines(DOCUMENTS, [not_found]) == set()


def test_a_fuzzy_quote_cites_the_lines_of_the_documents_own_words_at_its_start():
    documents = {
        "Q2": "[DOC] Q2\nArdent was on time.",
        "Q3": "[DOC] Q3\nArdent missed eight\ndelivery windows.\nIt paid.",
    }
    words = "Ardent missed eight\ndelivery windows."
    start = documents["Q3"].index(words)
    fuzzy = {
        "document": "Q3",
        "start": start,
        "end": start + len(words),
        "text": "Ardent missed 8 delivery windows.",
        "document_text": words,
    }

    assert multihop_rag.cited_lines(documents, [fuzzy]) == {3, 4}


def test_the_gold_facts_as_quotes_and_the_gold_answer_score_one_on_every_metric(
    multihop_rag_downloads, judge_replies
):
    judge_replies(CORRECT)

    for task in multihop_rag.tasks():
        verdict = multihop_rag.score(task, task.gold["answer"], fact_quotes(task))

        assert lc_ebg_metrics(verdict) == {"ans": 1, "evid": 1, "joint": 1}
        assert verdict.score == 1
        assert verdict.model == "openai/gpt-6-luna"


def test_a_wrong_answer_with_the_evidence_is_not_joint(
    multihop_rag_downloads, judge_replies
):
    judge_replies(INCORRECT)
    task = tasks_by_id()["0"]

    verdict = multihop_rag.score(task, "No", fact_quotes(task))

    assert lc_ebg_metrics(verdict) == {"ans": 0, "evid": 1, "joint": 0}


@pytest.mark.parametrize(
    ("answer", "judged", "ans"),
    [
        ("Both of them announced changes, so yes.", CORRECT, 1),
        ("Yesterday's reports do not say.", INCORRECT, 0),
    ],
)
def test_ans_is_lunas_verdict(
    multihop_rag_downloads, judge_replies, answer, judged, ans
):
    judge_replies(judged)
    task = tasks_by_id()["0"]

    verdict = multihop_rag.score(task, parsed_as(answer, [1, 7]))

    assert lc_ebg_metrics(verdict) == {"ans": ans, "evid": 1, "joint": ans}
    assert verdict.score == ans


def test_the_judge_sees_the_question_the_gold_answer_and_the_answer_only(
    judge_replies,
):
    requests = judge_replies(CORRECT)

    multihop_rag.score(UNSEEN, parsed_as("Delta Co, it said.", [99_999]))

    (request,) = requests
    assert request["model"] == "openai/gpt-6-luna"
    system, user = (message["content"] for message in request["messages"])
    assert system == multihop_rag.JUDGE_SYSTEM_PROMPT
    assert user == (
        f"<question>\n{CHIP_QUESTION}\n</question>\n\n"
        "<gold_answer>\nDelta Co\n</gold_answer>\n\n"
        "<answer>\nDelta Co, it said.\n</answer>"
    )
    sent = json.dumps(request["messages"])
    assert "NEVER-SEES" not in sent
    assert "99999" not in sent


def test_the_judge_gives_one_verdict_and_is_sent_no_sampling_parameters(
    judge_replies,
):
    requests = judge_replies(CORRECT)

    multihop_rag.score(UNSEEN, parsed_as("Delta Co", []))

    (request,) = requests
    schema = request["response_format"]["json_schema"]["schema"]
    assert list(schema["properties"]) == ["verdict"]
    assert schema["properties"]["verdict"]["enum"] == ["correct", "incorrect"]
    assert not SAMPLING_PARAMETERS & request.keys()


@pytest.mark.parametrize(
    ("lines", "quoted", "evid"),
    [
        ([1, 7], [], 1),
        ([], [0, 1], 1),
        ([7], [0], 1),
        ([1], [0], 0),
        ([], [0], 0),
        ([2, 3], [], 0),
        ([], [], 0),
    ],
    ids=["lines", "quotes", "both", "half", "one-quote", "wrong-lines", "neither"],
)
def test_the_cited_lines_are_the_parsed_lines_and_the_quoted_ones_together(
    multihop_rag_downloads, judge_replies, lines, quoted, evid
):
    judge_replies(CORRECT)
    task = tasks_by_id()["0"]
    quotes = [fact_quotes(task)[i] for i in quoted]

    verdict = multihop_rag.score(task, parsed_as("Yes", lines), quotes)

    assert task.gold["evidence_lines"] == [1, 7]
    assert lc_ebg_metrics(verdict) == {"ans": 1, "evid": evid, "joint": evid}
    assert verdict.score == evid


@pytest.mark.parametrize(
    ("cited", "gold", "recall", "precision", "f1"),
    [
        ({1, 7}, [1, 7], 1, 1, 1),
        ({1}, [1, 7], 1 / 2, 1, 2 / 3),
        ({1, 2, 3, 7}, [1, 7], 1, 1 / 2, 2 / 3),
        ({1, 2, 3}, [1, 7], 1 / 2, 1 / 3, 2 / 5),
        ({2, 3}, [1, 7], 0, 0, 0),
        (set(), [1, 7], 0, 0, 0),
        ({1}, [], 0, 0, 0),
        (set(), [], 0, 0, 0),
    ],
    ids=[
        "all-cited",
        "partial",
        "over-cited",
        "partial-and-over-cited",
        "wrong-lines",
        "nothing-cited",
        "no-gold",
        "no-gold-nothing-cited",
    ],
)
def test_citation_recall_precision_and_f1_of_the_cited_lines_against_the_gold(
    cited, gold, recall, precision, f1
):
    assert multihop_rag.citation_metrics(cited, gold) == {
        "citation_recall": pytest.approx(recall),
        "citation_precision": pytest.approx(precision),
        "citation_f1": pytest.approx(f1),
    }


def test_over_citing_keeps_evid_and_lowers_citation_precision(
    multihop_rag_downloads, judge_replies
):
    judge_replies(CORRECT)
    task = tasks_by_id()["0"]

    verdict = multihop_rag.score(task, parsed_as("Yes", [1, 2, 3, 7]))

    assert list(verdict.metrics) == list(multihop_rag.METRICS)
    assert verdict.metrics == {
        "ans": 1,
        "evid": 1,
        "joint": 1,
        "citation_recall": 1,
        "citation_precision": 1 / 2,
        "citation_f1": pytest.approx(2 / 3),
    }


def test_rescore_adds_only_the_missing_metrics_and_keeps_what_the_verdict_saved(
    multihop_rag_downloads, judge_replies
):
    requests = judge_replies(INCORRECT)
    task = tasks_by_id()["0"]
    saved = {
        "score": 0,
        "model": "a-judge-of-before",
        "metrics": {"ans": 1, "evid": 0, "joint": 0},
    }

    verdict = multihop_rag.rescore(
        task, parsed_as("Yes", [1, 2]), fact_quotes(task)[1:], saved
    )

    assert requests == []
    assert verdict.model == "a-judge-of-before"
    assert verdict.score == 0
    assert verdict.metrics == {
        "ans": 1,
        "evid": 0,
        "joint": 0,
        "citation_recall": 1,
        "citation_precision": pytest.approx(2 / 3),
        "citation_f1": pytest.approx(4 / 5),
    }


@pytest.mark.parametrize(
    ("ans", "judged"), [(1, CORRECT), (0, INCORRECT)], ids=["right", "wrong"]
)
@pytest.mark.parametrize(
    ("lines", "quoted"), [([], [0, 1]), ([1], [])], ids=["evid", "no-evid"]
)
def test_rescore_fills_evid_joint_and_the_citation_metrics_from_the_saved_ans_as_score(
    multihop_rag_downloads, judge_replies, ans, judged, lines, quoted
):
    requests = judge_replies(judged)
    task = tasks_by_id()["0"]
    quotes = [fact_quotes(task)[i] for i in quoted]
    answer = parsed_as("Yes", lines)
    saved = {"score": 0, "model": "a-judge-of-before", "metrics": {"ans": ans}}

    rescored = multihop_rag.rescore(task, answer, quotes, saved)

    assert requests == []
    scored = multihop_rag.score(task, answer, quotes)
    assert list(rescored.metrics) == list(multihop_rag.METRICS)
    assert rescored.metrics == scored.metrics
    assert rescored.score == scored.score == rescored.metrics["joint"]
    assert rescored.model == "a-judge-of-before"


@pytest.mark.parametrize(
    ("kept", "evid", "joint"),
    [({"joint": 0}, 1, 1), ({"evid": 0}, 0, 0)],
    ids=["evid-stripped-joint-kept", "joint-stripped-evid-kept"],
)
def test_rescore_refills_joint_with_evid_so_joint_is_always_ans_and_evid(
    multihop_rag_downloads, judge_replies, kept, evid, joint
):
    requests = judge_replies(CORRECT)
    task = tasks_by_id()["0"]
    saved = {"score": 0, "model": "a-judge-of-before", "metrics": {"ans": 1, **kept}}

    verdict = multihop_rag.rescore(task, parsed_as("Yes", []), fact_quotes(task), saved)

    assert requests == []
    assert multihop_rag.cited_lines(task.documents, fact_quotes(task)) >= {1, 7}
    assert (verdict.metrics["evid"], verdict.metrics["joint"]) == (evid, joint)
    assert verdict.score == joint
    assert verdict.metrics["citation_recall"] == 1


def test_title_lines_are_each_documents_first_line_counted_across_the_documents():
    assert multihop_rag.title_lines(DOCUMENTS) == {0, 3}


@pytest.mark.parametrize(
    ("title_lines", "quoted_titles"),
    [([0, 6], []), ([], ["Alpha", "Beta"]), ([0], ["Beta"])],
    ids=["parsed", "quoted", "both"],
)
def test_a_cited_title_line_counts_as_cited_like_any_other_line(
    multihop_rag_downloads, judge_replies, title_lines, quoted_titles
):
    judge_replies(CORRECT)
    task = tasks_by_id()["0"]
    headers = [header_quote(task.documents, name) for name in quoted_titles]

    verdict = multihop_rag.score(task, parsed_as("Yes", [1, 7, *title_lines]), headers)

    assert multihop_rag.title_lines(task.documents) >= {0, 6}
    assert task.gold["evidence_lines"] == [1, 7]
    assert verdict.metrics == {
        "ans": 1,
        "evid": 1,
        "joint": 1,
        "citation_recall": 1,
        "citation_precision": 1 / 2,
        "citation_f1": pytest.approx(2 / 3),
    }


def test_a_quote_over_a_title_line_and_a_gold_line_cites_both(
    multihop_rag_downloads, judge_replies
):
    judge_replies(CORRECT)
    task = tasks_by_id()["0"]
    over_both = header_quote(task.documents, "Beta", "\nBeta Inc said")

    verdict = multihop_rag.score(task, parsed_as("Yes", [1]), [over_both])

    assert multihop_rag.cited_lines(task.documents, [over_both]) == {6, 7}
    assert verdict.metrics["evid"] == 1
    assert verdict.metrics["citation_precision"] == pytest.approx(2 / 3)


def test_rescore_counts_a_cited_title_line_too(multihop_rag_downloads, judge_replies):
    requests = judge_replies(INCORRECT)
    task = tasks_by_id()["0"]
    saved = {
        "score": 0,
        "model": "a-judge-of-before",
        "metrics": {"ans": 1, "evid": 0, "joint": 0},
    }

    verdict = multihop_rag.rescore(
        task,
        parsed_as("Yes", [0, 1, 2]),
        [header_quote(task.documents, "Beta")],
        saved,
    )

    assert requests == []
    assert verdict.metrics == {
        "ans": 1,
        "evid": 0,
        "joint": 0,
        "citation_recall": 1 / 2,
        "citation_precision": 1 / 4,
        "citation_f1": pytest.approx(1 / 3),
    }


def test_an_answer_not_parsed_is_its_own_answer_and_cites_no_lines(
    multihop_rag_downloads, judge_replies
):
    requests = judge_replies(CORRECT)
    task = tasks_by_id()["0"]

    verdict = multihop_rag.score(task, "Yes, lines 1 and 7.")

    (request,) = requests
    assert multihop_rag.parsed_answer("Yes, lines 1 and 7.") == multihop_rag.Parsed(
        answer="Yes, lines 1 and 7.", lines=[]
    )
    assert request["messages"][1]["content"].endswith(
        "<answer>\nYes, lines 1 and 7.\n</answer>"
    )
    assert verdict.metrics["evid"] == 0


@pytest.mark.parametrize(
    "answer_text", ["", " \n ", parsed_as("", [1, 7]), parsed_as("  ", [1, 7])]
)
def test_an_empty_answer_is_wrong_and_the_judge_is_not_asked(
    multihop_rag_downloads, judge_replies, answer_text
):
    requests = judge_replies(CORRECT)
    task = tasks_by_id()["0"]

    verdict = multihop_rag.score(task, answer_text, fact_quotes(task))

    assert requests == []
    assert lc_ebg_metrics(verdict) == {"ans": 0, "evid": 1, "joint": 0}
    assert verdict.model == "openai/gpt-6-luna"


def test_luna_is_asked_for_ranges_of_lines_and_nothing_else():
    assert typing.get_type_hints(multihop_rag.Citations) == {
        "ranges": list[multihop_rag.LineRange]
    }
    assert typing.get_type_hints(multihop_rag.LineRange) == {"start": int, "end": int}


@pytest.mark.parametrize(
    ("ranges", "lines"),
    [
        ([(13, 14)], [13, 14]),
        ([(13, 15), (1, 1)], [1, 13, 14, 15]),
        ([(15, 13)], [13, 14, 15]),
        ([(13, 14), (14, 15)], [13, 14, 15]),
        ([(0, 1_500_000)], list(range(UNSEEN_LINES))),
        ([(-3, 1)], [0, 1]),
        ([(784, 784)], []),
        ([], []),
    ],
    ids=[
        "one",
        "two",
        "backwards",
        "overlapping",
        "past-the-end",
        "before-the-start",
        "not-in-the-haystack",
        "none",
    ],
)
def test_parse_gives_the_reply_as_it_is_and_each_line_of_lunas_ranges_in_the_haystack(
    judge_replies, ranges, lines
):
    judge_replies(ranges_as(*ranges))

    parsed = multihop_rag.parse(UNSEEN, REPLY)

    assert json.loads(parsed) == {"answer": REPLY, "lines": lines}
    assert multihop_rag.parsed_answer(parsed) == multihop_rag.Parsed(
        answer=REPLY, lines=lines
    )


def test_parse_shows_luna_the_question_and_the_reply_only(judge_replies):
    requests = judge_replies(ranges_as((13, 14)))

    multihop_rag.parse(UNSEEN, REPLY)

    (request,) = requests
    assert request["model"] == "openai/gpt-6-luna"
    system, user = (message["content"] for message in request["messages"])
    assert system == multihop_rag.PARSE_SYSTEM_PROMPT
    assert user == f"<task>\n{CHIP_QUESTION}\n</task>\n\n<reply>\n{REPLY}\n</reply>"
    assert "NEVER-SEES" not in json.dumps(request["messages"])


def test_parse_asks_for_ranges_of_line_numbers_and_sends_no_sampling_parameters(
    judge_replies,
):
    requests = judge_replies(ranges_as((13, 14)))

    multihop_rag.parse(UNSEEN, REPLY)

    (request,) = requests
    schema = request["response_format"]["json_schema"]["schema"]
    assert list(schema["properties"]) == ["ranges"]
    assert "start" in json.dumps(schema) and "end" in json.dumps(schema)
    assert not SAMPLING_PARAMETERS & request.keys()


@pytest.mark.live
def test_the_real_data_gives_all_its_queries_lc_ebgs_pilot_first():
    tasks = list(multihop_rag.tasks())
    pilot = tasks[: len(LC_EBG_PILOT_IDS)]

    assert len(tasks) == 2255
    assert [task.id for task in pilot] == LC_EBG_PILOT_IDS
    assert collections.Counter(task.metadata["question_type"] for task in pilot) == {
        "inference_query": 13,
        "comparison_query": 21,
        "temporal_query": 16,
    }


@pytest.mark.live
@pytest.mark.parametrize(
    ("variant", "documents"), [("n50", 52), ("n90", 92), ("n200", 202), ("nall", 609)]
)
def test_the_real_datas_variants_have_plain_multihop_rags_tasks_and_more_articles(
    variant, documents
):
    plain = list(multihop_rag.tasks())
    tasks = list(multihop_rag.tasks(variant))

    assert [task.id for task in tasks] == [task.id for task in plain]
    assert min(len(task.documents) for task in tasks) == documents
    assert all(
        p.documents.items() <= t.documents.items()
        for p, t in zip(plain, tasks, strict=True)
    )


def live_key():
    dotenv.load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")


@pytest.mark.live
@pytest.mark.parametrize(
    ("reply", "lines"),
    [
        ("Delta Co expects to ship its new chip in 2024. Lines: 13, 14", [13, 14]),
        ("NA", []),
        ("Delta Co (lines 13-15).", [13, 14, 15]),
        ("Delta Co [2] [7].", [2, 7]),
        ("Delta Co 【3】【5–6】", [3, 5, 6]),
        ("Delta Co, as lines 0–1500 show.", list(range(UNSEEN_LINES))),
        ("Delta Co, which said so in 2024.", []),
        (NUMBERS_BUT_NO_CITATIONS, []),
        (R3TRACE_REPLY_WITH_A_DATE, []),
    ],
)
def test_luna_reads_only_the_lines_a_reply_cites_as_lines(reply, lines):
    live_key()

    parsed = multihop_rag.parsed_answer(multihop_rag.parse(UNSEEN, reply))

    assert parsed == multihop_rag.Parsed(answer=reply, lines=lines)


@pytest.mark.live
@pytest.mark.parametrize(
    ("answer", "ans"),
    [
        ("Delta Co", 1),
        ("It is Delta Co, which expects to ship to customers in 2024.", 1),
        ("Gamma Ltd", 0),
        ("Delta Co or Gamma Ltd", 0),
        ("NA", 0),
    ],
)
def test_luna_judges_whether_the_answer_is_the_golds(answer, ans):
    live_key()

    verdict = multihop_rag.score(UNSEEN, parsed_as(answer, []))

    assert verdict.metrics["ans"] == ans
