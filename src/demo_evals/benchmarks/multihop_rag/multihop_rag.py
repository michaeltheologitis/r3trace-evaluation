"""MultiHop-RAG (Tang and Yang, 2024) as LC-EBG builds and scores it: "The Bottleneck Is
Retrieval, Not Reading" (Findings of EMNLP 2026, arXiv 2610.26951), whose code,
https://github.com/debobanerjee/LC-EBG, is MIT-licensed, Copyright (c) 2026 Debopriyo
Banerjee. Building follows its ``multidocument_qa/multihop_rag/build_haystack.py`` (seed
0, 20 distractors), sampling and scoring its ``run_baseline.py``, but for ``ans``, which
the judge's model decides.

Every query but the null ones is asked over a mini-haystack: the articles its evidence
comes from and some others, the distractors, in random order. Plain MultiHop-RAG, no
variant, has LC-EBG's 20; each variant in ``DISTRACTORS`` has another count, as
``build_haystack.py --num-distractors N`` does: ``n<N>`` N, ``nall`` every other
article. The same seeds shuffle the same pool, so a variant's
distractors are the first N of the very list whose first 20 plain MultiHop-RAG takes.
Each article is a task document, as LC-EBG renders it: a ``[DOC] title | source |
date`` line, then its body one sentence per line. LC-EBG numbers the lines of the
documents joined in order from 0, and each gold fact's line is the first it finds the
fact on, in each variant's own haystack. A query whose facts it cannot all place is
left out; on this data none is, so every variant has the same 2,255 tasks. They come in
the order LC-EBG's sampler shuffles them (seed 0), so the first N, taken with ``--limit
N``, are its ``--n N`` sample: 50 is its pilot, 13 inference, 21 comparison and 16
temporal, and 200 the count it runs open-weight models on. A task is built, its
haystack joined and searched, only when it is taken.

The task has no instructions, so its prompt is the question alone. How a method asks
it is the method's: r3trace is asked the question alone
(``demo_evals.methods.r3trace.multihop_rag``), and the llm baseline is sent LC-EBG's
system prompt and its line-numbered ``<context>`` (``demo_evals.methods.llm.
multihop_rag``), numbered as :func:`haystack` gives the lines; llm-rag sends that prompt
over the top chunks of the whole corpus and maps the lines its reply cites back to these
(``demo_evals.methods.llm_rag.multihop_rag``); gpt-researcher gets the same numbered
lines whole as its local documents, one file an article, the question alone as its
query, and that prompt's instruction with the question as its report's custom prompt
(``demo_evals.methods.gpt_researcher.multihop_rag``); dr-tulu is asked the question
alone and searches LC-EBG's chunks of the task's articles, and its cited snippets become
quotes, never of their articles' ``[DOC]`` lines
(``demo_evals.methods.dr_tulu.multihop_rag``).

A method's reply is free text, so :func:`parse` first has the judge's model read, from
the question and the reply alone, the lines the reply cites as lines, as ranges; each
line of a range that is in the haystack is cited. The answer is the reply as it is.
Both are written as the JSON :func:`score` reads, ``{"answer": ..., "lines": [...]}``.

Scoring is LC-EBG's three metrics, each 1 or 0, with its ``ans`` judged by the judge's
model in place of its string match: ``ans``, the judge's model
says the answer gives the gold's answer to the question, from the question, the gold
answer and the answer alone; ``evid``, every gold line is cited; ``joint``, both, the
score. Beside them are the citation recall, precision and F1 of the cited lines against
the gold lines. A method cites the lines its parse names and the
lines its quotes overlap, so r3trace cites by its quotes and the llm
baseline by line numbers. A quote overlaps the lines of its ``document_text``, the
document's own words, at its ``start``. Every line cited counts, an article's ``[DOC]``
line too, which is never gold; dr-tulu never cites one, by a rule of its own.
An answer not parsed is its own answer and names no lines. An empty
answer is wrong, the judge not asked.
:func:`rescore` fills in every metric a saved verdict lacks, the judge not asked again:
``evid`` and the citation metrics from the answer and its quotes, and ``joint`` from
``evid`` and the saved ``ans``, refilled whenever ``evid`` is; it keeps the other
metrics it saved.
"""

import functools
import json
import random
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import accumulate
from typing import TYPE_CHECKING, Any, Literal

import huggingface_hub
import jinja2
from pydantic import BaseModel, ValidationError

from demo_evals import judge
from demo_evals.core import Task, Verdict

if TYPE_CHECKING:
    from r3trace.runs import StageRun

REPO_ID = "yixuantt/MultiHopRAG"
REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
QUERIES_FILE = "MultiHopRAG.json"
CORPUS_FILE = "corpus.json"
PLAIN = ""
DISTRACTORS = {PLAIN: 20, "n50": 50, "n90": 90, "n200": 200, "nall": None}
VARIANTS = tuple(DISTRACTORS)

SEED = 0
SEED_BOUND = 2**31
SAMPLE_SEED = 0
NULL_QUERY = "null_query"

SENTENCE_BREAK = re.compile(r"(?<=[\.\?\!])\s+(?=[A-Z0-9\"\'])")
BLANK_LINES = re.compile(r"\n{2,}")
FACT_HEAD_CHARS = 40
LINE_HEAD_CHARS = 50

PROMPTS = jinja2.Environment(
    loader=jinja2.PackageLoader("demo_evals.benchmarks.multihop_rag", "prompts"),
    undefined=jinja2.StrictUndefined,
)
PARSE_SYSTEM_PROMPT = PROMPTS.get_template("parse_system.j2").render()
PARSE_PROMPT = PROMPTS.get_template("parse.j2")
JUDGE_SYSTEM_PROMPT = PROMPTS.get_template("judge_system.j2").render()
JUDGE_PROMPT = PROMPTS.get_template("judge.j2")
CORRECT = "correct"
INCORRECT = "incorrect"
METRICS = (
    "ans",
    "evid",
    "joint",
    "citation_recall",
    "citation_precision",
    "citation_f1",
)


class Parsed(BaseModel):
    answer: str
    lines: list[int]


class LineRange(BaseModel):
    start: int
    end: int


class Citations(BaseModel):
    ranges: list[LineRange]


class Judgement(BaseModel):
    verdict: Literal[CORRECT, INCORRECT]


def tasks(variant: str = PLAIN) -> Iterator[Task]:
    """Every task of ``variant``, plain MultiHop-RAG's by default, in the order LC-EBG's
    sampler shuffles them, each built as it is taken."""
    if variant not in DISTRACTORS:
        named = ", ".join(v for v in VARIANTS if v != PLAIN)
        raise ValueError(
            f"no MultiHop-RAG variant {variant!r}: there are {named}, and plain "
            f"multihop-rag, {DISTRACTORS[PLAIN]} distractors"
        )
    queries, corpus = _download(QUERIES_FILE), _download(CORPUS_FILE)
    kept = list(_tasks(queries, corpus, DISTRACTORS[variant]))
    random.Random(SAMPLE_SEED).shuffle(kept)
    for build in kept:
        yield build()


def _download(filename: str) -> Any:
    path = huggingface_hub.hf_hub_download(
        REPO_ID, filename, repo_type="dataset", revision=REVISION
    )
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _tasks(
    queries: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    distractors: int | None,
) -> Iterator[Callable[[], Task]]:
    """A builder of the task of each query LC-EBG keeps, in query order, its id the
    query's index, over its gold articles and ``distractors`` others, every other for
    ``None``. Of articles sharing a title, the longest is kept. A query is kept when its
    gold articles alone place its facts, as they do on this data, else when its task,
    built to check, does."""
    articles: dict[str, dict[str, Any]] = {}
    for article in corpus:
        kept = articles.get(article["title"])
        if kept is None or len(article["body"]) > len(kept["body"]):
            articles[article["title"]] = article
    rendered = {title: _render(article) for title, article in articles.items()}
    seeds = random.Random(SEED)
    for qid, query in enumerate(queries):
        if query["question_type"] == NULL_QUERY:
            continue
        titles = (item["title"] for item in query["evidence_list"])
        gold = list(dict.fromkeys(title for title in titles if title in articles))
        if not gold:
            continue
        seed = seeds.randrange(SEED_BOUND)
        build = functools.partial(_task, qid, query, gold, seed, rendered, distractors)
        gold_text = haystack({title: rendered[title] for title in gold})
        facts = (item["fact"] for item in query["evidence_list"])
        placed = all(_fact_line(fact, gold_text) is not None for fact in facts)
        if placed or build() is not None:
            yield build


def _task(
    qid: int,
    query: dict[str, Any],
    gold: list[str],
    seed: int,
    rendered: Mapping[str, str],
    distractors: int | None,
) -> Task | None:
    """The task of ``query`` over its ``gold`` articles and ``distractors`` others of
    ``rendered``, every other for ``None``, shuffled by ``seed`` as LC-EBG shuffles
    them, or ``None`` if a fact of its evidence is on no line of them."""
    shuffle = random.Random(seed).shuffle
    others = [title for title in rendered if title not in gold]
    shuffle(others)
    chosen = gold + others[:distractors]
    shuffle(chosen)
    documents = {title: rendered[title] for title in chosen}
    facts = [item["fact"] for item in query["evidence_list"]]
    text = haystack(documents)
    lines = [_fact_line(fact, text) for fact in facts]
    if None in lines:
        return None
    return Task(
        id=str(qid),
        question=query["query"],
        instructions="",
        documents=documents,
        gold={
            "answer": query["answer"],
            "evidence_facts": facts,
            "evidence_lines": sorted(set(lines)),
        },
        metadata={"question_type": query["question_type"]},
    )


def haystack(documents: Mapping[str, str]) -> str:
    """``documents`` joined in order, a newline between them: the text whose lines,
    split at its newlines, LC-EBG numbers from 0."""
    return "\n".join(documents.values())


def _render(article: Mapping[str, str]) -> str:
    """``article`` as LC-EBG renders it: its header line, then its body's lines."""
    header = (
        f"[DOC] {article['title']} | {article['source']} | "
        f"{article['published_at'][:10]}"
    )
    return "\n".join([header, *_sentence_lines(article["body"])])


def _sentence_lines(body: str) -> list[str]:
    """``body`` one sentence per line, as LC-EBG's ``split_into_lines`` splits it."""
    body = BLANK_LINES.sub("\n", body.replace("\r", " "))
    return [
        sentence.strip()
        for paragraph in body.split("\n")
        if paragraph.strip()
        for sentence in SENTENCE_BREAK.split(paragraph.strip())
        if sentence.strip()
    ]


def _fact_line(fact: str, haystack: str) -> int | None:
    """The line of ``haystack`` LC-EBG's ``find_fact_lines`` gives first for ``fact``,
    the only one its scoring uses: the first holding the fact's first 40 characters,
    whitespace collapsed, else the first whose first 50 lower-cased are in the fact,
    lower-cased."""
    fact = " ".join(fact.split())
    if not fact:
        return None
    at = haystack.find(fact[:FACT_HEAD_CHARS])
    if at >= 0:
        return haystack.count("\n", 0, at)
    lowered = fact.lower()
    lines = haystack.split("\n")
    heads = (line.lower()[:LINE_HEAD_CHARS] for line in lines)
    return next((i for i, head in enumerate(heads) if head in lowered), None)


def parse(task: Task, reply: str, run: "StageRun | None" = None) -> str:
    """``reply`` as it is and the lines it cites, in the form :func:`score` reads:
    ``{"answer": reply, "lines": [...]}``. The judge's model reads the lines from
    ``task``'s question and ``reply`` alone, as ranges, its call recorded in ``run`` if
    given; the lines are each one of a range that is in ``task``'s haystack, in order."""
    user = PARSE_PROMPT.render(question=task.question, reply=reply)
    cited = judge.ask(
        PARSE_SYSTEM_PROMPT, user, Citations, model=judge.model(), run=run
    )
    last = haystack(task.documents).count("\n")
    lines = set()
    for cited_range in cited.ranges:
        low, high = sorted((cited_range.start, cited_range.end))
        lines.update(range(max(low, 0), min(high, last) + 1))
    return Parsed(answer=reply, lines=sorted(lines)).model_dump_json()


def parsed_answer(answer_text: str) -> Parsed:
    """The answer and the lines of ``answer_text`` as :func:`parse` writes them; an
    answer not in that form, one not parsed, is its own answer and cites no lines."""
    try:
        return Parsed.model_validate_json(answer_text)
    except ValidationError:
        return Parsed(answer=answer_text, lines=[])


def score(
    task: Task,
    answer_text: str,
    quotes: Sequence[Mapping[str, Any]] = (),
    run: "StageRun | None" = None,
) -> Verdict:
    """``ans``, ``evid`` and ``joint``, the score, of the answer and the lines it cites,
    those its parse names and those its ``quotes`` overlap, and the
    :func:`citation_metrics` of those lines: ``ans`` the judge's model's verdict on the
    answer, from the question, the gold answer and the answer alone, its call recorded
    in ``run`` if given; an empty answer is wrong, the judge not asked."""
    parsed = parsed_answer(answer_text)
    model = judge.model()
    ans = bool(parsed.answer.strip()) and _judged_correct(
        task, parsed.answer, model, run
    )
    metrics = _metrics(task, parsed, quotes, ans)
    return Verdict(score=metrics["joint"], model=model, metrics=metrics)


def rescore(
    task: Task,
    answer_text: str,
    quotes: Sequence[Mapping[str, Any]],
    verdict: Mapping[str, Any],
) -> Verdict:
    """``verdict``, saved on the answer, with every metric it lacks filled in, ``evid``
    and ``joint`` as well as the :func:`citation_metrics`, from the answer and its
    ``quotes`` as :func:`score` computes them from the ``ans`` it saved, the judge not
    asked. ``joint`` is refilled whenever ``evid`` is, so it is always ``ans`` and
    ``evid``; the other metrics it saved and its model are kept as they are. Its score
    is its ``joint``, as for :func:`score`, so a verdict that keeps its ``joint`` keeps
    its score."""
    saved = verdict["metrics"]
    filled = _metrics(task, parsed_answer(answer_text), quotes, bool(saved["ans"]))
    metrics = {**filled, **saved}
    if not {"evid", "joint"} <= saved.keys():
        metrics["joint"] = int(bool(metrics["ans"]) and bool(metrics["evid"]))
    return Verdict(score=metrics["joint"], model=verdict["model"], metrics=metrics)


def _metrics(
    task: Task, parsed: Parsed, quotes: Iterable[Mapping[str, Any]], ans: bool
) -> dict[str, float]:
    """Each of ``METRICS`` of ``parsed``, the answer, and the lines it names and
    ``quotes`` overlap, every one, a document's ``[DOC]`` line too, ``ans`` given:
    ``evid``, every gold line cited; ``joint``, both; and the :func:`citation_metrics`
    of those lines."""
    cited = cited_lines(task.documents, quotes) | set(parsed.lines)
    gold_lines = task.gold["evidence_lines"]
    evid = bool(gold_lines) and all(line in cited for line in gold_lines)
    return {
        "ans": int(ans),
        "evid": int(evid),
        "joint": int(ans and evid),
        **citation_metrics(cited, gold_lines),
    }


def citation_metrics(cited: set[int], gold: Iterable[int]) -> dict[str, float]:
    """The citation recall, precision and F1 of the ``cited`` lines against the
    ``gold`` ones: the share of the gold lines cited, 0 with no gold line; the share of
    the cited lines that are gold, 0 with none cited; and their harmonic mean, 0 when
    both are."""
    gold_lines = set(gold)
    found = len(cited & gold_lines)
    recall = found / len(gold_lines) if gold_lines else 0.0
    precision = found / len(cited) if cited else 0.0
    f1 = 2 * recall * precision / (recall + precision) if found else 0.0
    return {
        "citation_recall": recall,
        "citation_precision": precision,
        "citation_f1": f1,
    }


def _judged_correct(
    task: Task, answer: str, model: str, run: "StageRun | None"
) -> bool:
    user = JUDGE_PROMPT.render(
        question=task.question, gold=task.gold["answer"], answer=answer
    )
    judged = judge.ask(JUDGE_SYSTEM_PROMPT, user, Judgement, model=model, run=run)
    return judged.verdict == CORRECT


def cited_lines(
    documents: Mapping[str, str], quotes: Iterable[Mapping[str, Any]]
) -> set[int]:
    """The lines of the documents joined in order, numbered from 0 as LC-EBG numbers
    them, that hold a character other than whitespace of a quote's ``document_text``,
    the document's own words, at its ``start``, however it matched; a quote not found,
    its ``start`` ``None``, cites none."""
    first_lines = _first_lines(documents)
    cited = set()
    for quote in quotes:
        if quote["start"] is None:
            continue
        passage = quote["document_text"]
        words = passage.strip()
        if not words:
            continue
        start = quote["start"] + len(passage) - len(passage.lstrip())
        text = documents[quote["document"]]
        first = first_lines[quote["document"]] + text.count("\n", 0, start)
        cited.update(range(first, first + words.count("\n") + 1))
    return cited


def title_lines(documents: Mapping[str, str]) -> set[int]:
    """The line each document starts on, its ``[DOC] title | source | date`` line, of
    the documents joined in order, numbered from 0 as LC-EBG numbers them."""
    return set(_first_lines(documents).values())


def _first_lines(documents: Mapping[str, str]) -> dict[str, int]:
    counts = (text.count("\n") + 1 for text in documents.values())
    return dict(zip(documents, accumulate(counts, initial=0)))
