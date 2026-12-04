"""MultiHop-RAG for dr-tulu: DR Tulu is asked the task's bare
question, in its exact-answer mode, and searches the task's articles cut into LC-EBG's
256-token chunks, the chunks llm-rag ranks (``multihop_rag_lcebg``, copied from
llm-rag's, not imported), with each chunk a passage of its own (:func:`rows`): its id
LC-EBG's chunk id, a URL of its own, and as its contents the front matter dr-agent's
``LocalSearchTool`` reads (``title``, ``author`` and ``date``: the article's title,
source and date, as its ``[DOC]`` line gives them), then the chunk's text. Of articles
sharing a title, the longest is the task's, as the benchmark keeps it. On ``nall``
every question has every article, so every question has the same passages.

Each id the answer cites is a snippet a search showed, or a webpage a browse showed,
of one chunk; it cites the text shown under it (:func:`quotes`), located in the body of
the task's document of that article, after its ``[DOC]`` line, by r3trace's locator,
exactly or normalized (the chunk is the body's own words, where the task's lines break
it), so that the benchmark's scorer cites the lines that text has characters of. The
lines Luna parses from the reply are read from it without its cite tags, whose snippet
ids' digits it would read as line numbers (:func:`parse`). dr-tulu never cites an
article's ``[DOC]`` line: its quotes are located after it, and the lines Luna parses go
without it (:func:`without_title_lines`). The scorer counts every line any other
method cites, ``[DOC]`` lines too; this rule applies only to dr-tulu because each
snippet it cites is shown under its article's title (and a browse with its source and
date) and it cites whole snippets.
"""

import functools
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import huggingface_hub
import jinja2
import tiktoken
from r3trace.quotes import locate_quotes

from demo_evals.benchmarks.multihop_rag import multihop_rag as benchmark
from demo_evals.core import Task
from demo_evals.methods.dr_tulu import multihop_rag_lcebg as lcebg

if TYPE_CHECKING:
    from r3trace.runs import StageRun

TEMPLATES = jinja2.Environment(
    undefined=jinja2.StrictUndefined, keep_trailing_newline=True
)
FRONT_MATTER = TEMPLATES.from_string(
    "---\ntitle: {{ title }}\nauthor: {{ source }}\ndate: {{ date }}\n---\n"
)
URL = TEMPLATES.from_string("https://corpus.local/chunks/{{ chunk_id }}")
DATE_CHARS = 10
SNIPPET_LABEL = "\nSnippet: "
TRUNCATED = "..."
CUT_CHARACTER = "�"
VERBATIM = ("exact", "normalized")
# A cite tag, opening, closing or closed at once, but not the claim it is around.
CITE_MARKUP = re.compile(r"<cite\b[^>]*>|</cite>")


def parse(task: Task, reply: str, run: "StageRun | None" = None) -> str:
    """``reply`` as the benchmark parses it, but its lines read from it without its
    cite tags (:func:`without_cites`), and of them, those not a document's ``[DOC]``
    line (:func:`without_title_lines`): DR Tulu sees no line numbers, so a number Luna
    would read in a tag, a digit of a snippet id, is none; its answer is the reply as
    it is: ``{"answer": reply, "lines": [...]}``."""
    read = benchmark.parse(task, without_cites(reply), run=run)
    lines = benchmark.Parsed.model_validate_json(read).lines
    kept = without_title_lines(task.documents, lines)
    return benchmark.Parsed(answer=reply, lines=kept).model_dump_json()


def without_title_lines(
    documents: Mapping[str, str], lines: Iterable[int]
) -> list[int]:
    """``lines``, in order, but the ``[DOC]`` line each of ``documents`` starts on
    (``benchmark.title_lines``)."""
    titles = benchmark.title_lines(documents)
    return [line for line in lines if line not in titles]


def without_cites(text: str) -> str:
    """``text`` without its cite tags: the claim inside a ``<cite ...>...</cite>``
    kept, a tag closed at once (``<cite id="S1"/>``) dropped."""
    return CITE_MARKUP.sub("", text)


def question(task: Task) -> str:
    """What DR Tulu is asked for a MultiHop-RAG task: its question alone."""
    return task.question


def corpus_path() -> str:
    """MultiHop-RAG's ``corpus.json``, at the revision the benchmark builds from."""
    return huggingface_hub.hf_hub_download(
        benchmark.REPO_ID,
        benchmark.CORPUS_FILE,
        repo_type="dataset",
        revision=benchmark.REVISION,
    )


@functools.cache
def _chunks(path: str) -> tuple[dict[str, Any], ...]:
    """Every chunk of the corpus at ``path``, as LC-EBG cuts it, each with its row as
    :func:`rows` gives it and whether its article is the one the benchmark keeps of
    its title, the longest."""
    articles = json.loads(Path(path).read_text(encoding="utf-8"))
    kept: dict[str, int] = {}
    for number, article in enumerate(articles):
        known = kept.get(article["title"])
        if known is None or len(article["body"]) > len(articles[known]["body"]):
            kept[article["title"]] = number
    encoder = tiktoken.get_encoding(lcebg.ENCODING)
    chunks = []
    for chunk in lcebg.build_chunks(articles, encoder):
        article = articles[chunk["doc_idx"]]
        front_matter = FRONT_MATTER.render(
            title=article["title"],
            source=article["source"],
            date=article["published_at"][:DATE_CHARS],
        )
        row = {
            "id": str(chunk["chunk_id"]),
            "url": URL.render(chunk_id=chunk["chunk_id"]),
            "contents": front_matter + chunk["text"],
        }
        kept_one = kept[article["title"]] == chunk["doc_idx"]
        chunks.append(
            {
                "title": article["title"],
                "front_matter": front_matter,
                "row": row,
                "kept": kept_one,
            }
        )
    return tuple(chunks)


def rows(task: Task) -> list[dict[str, str]]:
    """The passages DR Tulu searches for ``task``: each chunk of each of its articles,
    in the corpus's order, as ``{"id", "url", "contents"}``."""
    return [
        chunk["row"]
        for chunk in _chunks(corpus_path())
        if chunk["kept"] and chunk["title"] in task.documents
    ]


def quotes(task: Task, cited: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The quotes of what each of ``cited``, a cited snippet or webpage as dr-tulu
    records it (the ``docid`` of its chunk and the text ``shown`` under its id), showed
    of ``task``'s documents: the text shown after ``Snippet:``, without front matter or
    the ``...`` of a cut page (:func:`_shown_text`), where r3trace finds it in the
    article's body, exactly or normalized (:func:`_located_in_body`), else without a
    place; never on its article's ``[DOC]`` line, whose title is shown above it. One of
    a chunk ``task`` lacks, or of no chunk, gives none."""
    chunks = {chunk["row"]["id"]: chunk for chunk in _chunks(corpus_path())}
    found = []
    for record in cited:
        chunk = chunks.get(record.get("docid"))
        if chunk is None or not chunk["kept"] or chunk["title"] not in task.documents:
            continue
        shown = record["shown"].partition(SNIPPET_LABEL)[2]
        text = _shown_text(shown, chunk["front_matter"])
        document = task.documents[chunk["title"]]
        found.append({"document": chunk["title"], **_located_in_body(text, document)})
    return found


def _located_in_body(text: str, document: str) -> dict[str, Any]:
    """``text`` where :func:`locate` finds it in ``document``'s body, after its
    ``[DOC]`` line, ``start`` and ``end`` counted in ``document``: never on that
    line."""
    header, newline, body = document.partition("\n")
    place = locate(text, body)
    if place["start"] is None:
        return place
    offset = len(header) + len(newline)
    return {**place, "start": place["start"] + offset, "end": place["end"] + offset}


def _shown_text(shown: str, front_matter: str) -> str:
    """The chunk's text in ``shown``, a snippet's text after its label: without its
    ``front_matter``, which a browsed page starts with, or of which a snippet cut
    inside it shows the start alone (dr-agent takes it out only once it is whole); and
    without the ``...`` of a page cut short, or a character the window or the
    snippet's cut left in part."""
    if front_matter.startswith(shown.rstrip(CUT_CHARACTER)):
        return ""
    shown = shown.removeprefix(front_matter)
    return shown.removesuffix(TRUNCATED).strip().strip(CUT_CHARACTER).strip()


def locate(text: str, document: str) -> dict[str, Any]:
    """``text`` and where it is in ``document``, ``start`` and ``end`` as a slice and
    the document's own words there, ``document_text``: where r3trace finds it exactly or
    normalized; all three ``None`` when it does neither."""
    place = {"text": text, "start": None, "end": None, "document_text": None}
    if not text:
        return place
    [located] = locate_quotes([text], document)
    if located["match"] not in VERBATIM:
        return place
    return {key: located[key] for key in place}
