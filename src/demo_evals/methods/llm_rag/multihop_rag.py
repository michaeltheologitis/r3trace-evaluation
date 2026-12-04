"""MultiHop-RAG for llm-rag: LC-EBG's RAG@K, by its own code (``multihop_rag_lcebg``).

The whole MultiHop-RAG corpus, all 609 articles, is cut into 256-token windows of
each body, 10% overlap, by tiktoken's ``cl100k_base`` (6,296 chunks); a task's question
and every chunk are embedded by the embedder, the chunks ranked by cosine similarity to
the question, and the top K laid out in rank order, each under a
``[CHUNK <rank> | <title>]`` line and then one sentence a line. That RAG haystack takes
the place of the task's own in the llm baseline's MultiHop-RAG prompt.

The reply cites lines of the RAG haystack, so each of its lines is mapped to the
lines of the task's own haystack, numbered as the benchmark numbers them, which its
gold ``evidence_lines`` use: a chunk's header to its article's ``[DOC]`` line, and a
sentence to the line it is, or is part of where the window cuts it, found by where the
chunk lies in its article's body. A sentence of a chunk of another article of the
same title as one the task has (the benchmark keeps the longest of those) maps to the
line of that article with the same text. Any other line, of an article the task does
not have, with nothing of one of its lines, or with no line of the same text, cannot be
gold: it maps to a number past the task's haystack, one per line of an article
(overlapping chunks of one article share it), so it still counts as cited. The RAG
haystack, its chunks and each line's mapping are saved in the task folder's
``rag.json``. A run only reads the embeddings the precompute command (``embed``)
cached; :func:`parse` reads the lines the reply cites as the benchmark's parse reads
them, of the RAG haystack, and gives the benchmark's scorer the lines they map to.

It runs only on ``multihop-rag:nall``, its one variant in ``VARIANTS``: the corpus it
retrieves from, all 609 articles, is that variant's data, and only that one's.
"""

import bisect
import collections
import dataclasses
import functools
import itertools
import json
import statistics
import threading
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import huggingface_hub
import numpy as np
import tiktoken

from demo_evals.benchmarks.multihop_rag import multihop_rag as benchmark
from demo_evals.core import Endpoint, Task
from demo_evals.methods.llm_rag import embeddings
from demo_evals.methods.llm_rag import multihop_rag_lcebg as lcebg

if TYPE_CHECKING:
    from r3trace.runs import StageRun

VARIANTS = ("nall",)
CHUNKING = f"{lcebg.ENCODING}-{lcebg.TARGET_TOKENS}-overlap-{lcebg.OVERLAP}"
QUERIES = "queries"
RAG_FILE = "rag.json"
RAG_DOCUMENT = "RAG haystack"
HEADER_LINE = 0
TOKEN_COUNT_ENCODING = "o200k_base"

_matrices: dict[tuple[Path, str], np.ndarray] = {}
_matrices_lock = threading.Lock()


class Mapped(benchmark.Parsed):
    """The benchmark's parse, its ``lines`` the task's own, and the RAG haystack's
    lines the reply cited, ``rag_lines``, which the scorer does not read."""

    rag_lines: list[int]


@dataclasses.dataclass(frozen=True)
class Chunk:
    """A chunk of the corpus as LC-EBG cuts it, and the lines of its article each of
    its lines is in, ``lines``: 1 for the body's first, as the article is rendered
    under its ``[DOC]`` line; ``body_lines`` are its article's body's lines."""

    chunk_id: int
    doc_idx: int
    title: str
    text: str
    lines: tuple[tuple[int, ...], ...]
    body_lines: tuple[str, ...]


def corpus() -> list[dict[str, Any]]:
    """MultiHop-RAG's ``corpus.json``, at the revision the benchmark builds from."""
    path = huggingface_hub.hf_hub_download(
        benchmark.REPO_ID,
        benchmark.CORPUS_FILE,
        repo_type="dataset",
        revision=benchmark.REVISION,
    )
    return json.loads(Path(path).read_text(encoding="utf-8"))


@functools.cache
def chunks() -> tuple[Chunk, ...]:
    """Every chunk of the corpus, in LC-EBG's order, ``chunk_id`` its place."""
    articles = corpus()
    encoder = tiktoken.get_encoding(lcebg.ENCODING)
    built = []
    by_article = itertools.groupby(
        lcebg.build_chunks(articles, encoder), key=lambda chunk: chunk["doc_idx"]
    )
    for doc_idx, its_chunks in by_article:
        group = list(its_chunks)
        body = articles[doc_idx].get("body", "") or ""
        body_lines = tuple(lcebg.split_into_lines(body))
        for chunk, lines in zip(group, _chunk_lines(body, group, encoder), strict=True):
            built.append(
                Chunk(
                    chunk_id=chunk["chunk_id"],
                    doc_idx=doc_idx,
                    title=chunk["title"],
                    text=chunk["text"],
                    lines=lines,
                    body_lines=body_lines,
                )
            )
    return tuple(built)


def _chunk_lines(
    body: str, group: list[dict[str, Any]], encoder: tiktoken.Encoding
) -> list[tuple[tuple[int, ...], ...]]:
    """For each chunk of ``group``, all of ``body``'s, and each line
    ``split_into_lines`` gives for its text, the lines of its article it has
    characters of, the body's first being 1. A window can start or end inside a
    character: that character is a replacement character in the chunk's text, here
    taken as the body's character it is part of."""
    data = body.encode()
    char_starts = list(itertools.accumulate((len(c.encode()) for c in body), initial=0))
    token_bytes = (encoder.decode_single_token_bytes(t) for t in encoder.encode(body))
    token_starts = list(itertools.accumulate(map(len, token_bytes), initial=0))
    body_spans = _line_spans(body)
    ends = [span_end for _, span_end in body_spans]
    all_lines = []
    for chunk in group:
        start, end = chunk["tokens"]
        window = (token_starts[start], token_starts[end])
        to_body = _body_positions(body, data, char_starts, window, chunk["text"])
        lines = []
        for line_start, line_end in _line_spans(chunk["text"]):
            first, last = to_body(line_start), to_body(line_end - 1)
            index = bisect.bisect_right(ends, first)
            overlapped = []
            while index < len(body_spans) and body_spans[index][0] <= last:
                overlapped.append(index + 1)
                index += 1
            lines.append(tuple(overlapped))
        all_lines.append(tuple(lines))
    return all_lines


def _body_positions(
    body: str,
    data: bytes,
    char_starts: list[int],
    window: tuple[int, int],
    text: str,
) -> Callable[[int], int]:
    """A function from a position in ``text``, the bytes ``window`` of ``body``'s
    UTF-8 ``data`` decoded, to the position in ``body`` of the character it is or, for
    a replacement character a cut character decodes to, is part of; ``char_starts``
    is where each character of ``body`` starts in ``data``."""
    low, high = window
    first = bisect.bisect_left(char_starts, low)
    after = bisect.bisect_right(char_starts, high) - 1
    head = data[low : char_starts[first]].decode(errors="replace")
    middle = body[first:after]
    tail = data[char_starts[after] : high].decode(errors="replace")
    if head + middle + tail != text:
        raise ValueError("a chunk is not its window of its article's body")

    def position(at: int) -> int:
        if at < len(head):
            return first - 1
        return min(first + at - len(head), after)

    return position


def _line_spans(text: str) -> list[tuple[int, int]]:
    """Where each line ``split_into_lines`` gives for ``text`` is in it, as
    ``(start, end)``; refused if they are not its lines."""
    flat = text.replace("\r", " ")
    spans = []
    offset = 0
    for paragraph in flat.split("\n"):
        cuts = [0]
        for match in lcebg.SENT_SPLIT_RE.finditer(paragraph):
            cuts += [match.start(), match.end()]
        cuts.append(len(paragraph))
        for piece_start, piece_end in zip(cuts[::2], cuts[1::2], strict=True):
            piece = paragraph[piece_start:piece_end]
            if piece.strip():
                lead = len(piece) - len(piece.lstrip())
                start = offset + piece_start + lead
                spans.append((start, start + len(piece.strip())))
        offset += len(paragraph) + 1
    if [flat[start:end] for start, end in spans] != lcebg.split_into_lines(text):
        raise ValueError("the line spans are not split_into_lines's lines")
    return spans


def chunk_matrix(
    embedder: Endpoint, cache: Path, embed: bool = False
) -> tuple[np.ndarray, embeddings.Usage]:
    """Every chunk's vector by ``embedder``, normalised, read from ``cache`` once per
    process, and the usage of embedding those it lacked, ``{}`` when none; without
    ``embed``, one it lacks raises :class:`embeddings.MissingVectors`. A text is sent
    as LC-EBG sends it, in its batches."""
    key = (cache.resolve(), embeddings.embedder_name(embedder))
    with _matrices_lock:
        if key in _matrices:
            return _matrices[key], {}
        texts = lcebg.clean_batch([chunk.text for chunk in chunks()])
        raw, usage = embeddings.vectors(
            texts, embedder, cache, CHUNKING, batch_size=lcebg.BATCH_SIZE, embed=embed
        )
        _matrices[key] = lcebg.normalized(raw)
        return _matrices[key], usage


def query_vectors(
    questions: Sequence[str], embedder: Endpoint, cache: Path, embed: bool = False
) -> tuple[np.ndarray, embeddings.Usage]:
    """``questions``' vectors by ``embedder``, normalised, from ``cache``, and the
    usage of embedding those it lacked; without ``embed``, one it lacks raises
    :class:`embeddings.MissingVectors`. Sent as LC-EBG sends them."""
    texts = lcebg.clean_batch(list(questions))
    raw, usage = embeddings.vectors(
        texts, embedder, cache, QUERIES, batch_size=lcebg.BATCH_SIZE, embed=embed
    )
    return lcebg.normalized(raw), usage


def retrieved(task: Task, k: int, embedder: Endpoint, cache: Path) -> dict[str, Any]:
    """``task``'s RAG haystack of its top ``k`` chunks by ``embedder``, as ``rag.json``
    keeps it, from the vectors in ``cache``; one it lacks raises
    :class:`embeddings.MissingVectors`."""
    matrix, _ = chunk_matrix(embedder, cache)
    query, _ = query_vectors([task.question], embedder, cache)
    order, sims = lcebg.ranked(matrix, query[0])
    return _rag(task, k, embedder, order, sims)


def _rag(
    task: Task, k: int, embedder: Endpoint, order: np.ndarray, sims: np.ndarray
) -> dict[str, Any]:
    """``task``'s RAG haystack of the top ``k`` chunks of the ranking ``order``, each
    chunk's similarity in ``sims``, as ``rag.json`` keeps it."""
    top = [chunks()[i] for i in order[:k]]
    _, lines = lcebg.render_chunks([{"title": c.title, "text": c.text} for c in top])
    original, in_task = line_map(task, top)
    if len(original) != len(lines) or any("\n" in line for line in lines):
        raise ValueError("the RAG haystack's lines are not its chunks' lines")
    rag = {
        "k": k,
        "embedder": embedder.model,
        "chunking": CHUNKING,
        "lcebg_commit": lcebg.COMMIT,
        "chunks": [
            {
                "rank": rank,
                "chunk_id": chunk.chunk_id,
                "title": chunk.title,
                "similarity": float(sims[chunk.chunk_id]),
                "in_task": chunk.chunk_id in in_task,
            }
            for rank, chunk in enumerate(top, start=1)
        ],
        "task_lines": _line_count(task),
        "lines": lines,
        "task_lines_of": original,
    }
    if embedder.base_url is not None:
        rag["embedder_base_url"] = embedder.base_url
    return rag


def line_map(task: Task, top: Sequence[Chunk]) -> tuple[list[list[int]], set[int]]:
    """For each line of the RAG haystack of the chunks ``top``, in rank order, the
    lines of ``task``'s haystack it maps to, and the ids of the chunks of an article
    ``task`` has. A chunk is of the task's article when the task has a document of
    its title with its article's body's lines. A header maps to its article's
    ``[DOC]`` line, a sentence to the lines of its article it has characters of. A
    sentence of another article of the title of one the task has maps to the lines of
    that one with the same text as the lines of its own it has characters of. Any
    other line maps to a number from the task's line count on, one per line of an
    article in the order they first come."""
    starts = dict(zip(task.documents, _first_lines(task.documents)))
    past = _line_count(task)
    elsewhere: dict[Any, int] = {}
    mapped, in_task = [], set()
    for chunk in top:
        own = task.documents.get(chunk.title)
        own_lines = None if own is None else own.split("\n")[1:]
        mine = own_lines == list(chunk.body_lines)
        if mine:
            in_task.add(chunk.chunk_id)
        for article_lines in ((HEADER_LINE,), *chunk.lines):
            lines = _same_lines(chunk, article_lines, own_lines, mine)
            if lines:
                mapped.append([starts[chunk.title] + line for line in lines])
                continue
            keys = [(chunk.doc_idx, line) for line in article_lines]
            keys = keys or [("no article line", len(mapped))]
            mapped.append(
                [past + elsewhere.setdefault(k, len(elsewhere)) for k in keys]
            )
    return mapped, in_task


def _same_lines(
    chunk: Chunk,
    article_lines: tuple[int, ...],
    own_lines: list[str] | None,
    mine: bool,
) -> list[int]:
    """The lines of the task's article of ``chunk``'s title, ``own_lines`` its body's
    (``None`` for none), that ``article_lines`` of ``chunk``'s article are: the same
    when it is that article (``mine``), else the first of the same text for each
    sentence; ``[]`` when there is no such article or a sentence has no such line."""
    if own_lines is None or not article_lines:
        return []
    if mine:
        return list(article_lines)
    if article_lines == (HEADER_LINE,):
        return []
    first = {}
    for number, text in enumerate(own_lines, start=1):
        first.setdefault(text, number)
    texts = [chunk.body_lines[line - 1] for line in article_lines]
    if not all(text in first for text in texts):
        return []
    return [first[text] for text in texts]


def _first_lines(documents: dict[str, str]) -> list[int]:
    counts = (text.count("\n") + 1 for text in documents.values())
    return list(itertools.accumulate(counts, initial=0))[:-1]


def _line_count(task: Task) -> int:
    return benchmark.haystack(task.documents).count("\n") + 1


def rag_task(task: Task, rag: dict[str, Any]) -> Task:
    """``task`` with the RAG haystack ``rag`` as its one document."""
    return dataclasses.replace(task, documents={RAG_DOCUMENT: "\n".join(rag["lines"])})


def parse(task: Task, reply: str, folder: Path, run: "StageRun | None" = None) -> str:
    """``reply`` as the benchmark parses it, its lines read as lines of the RAG
    haystack in ``folder``'s ``rag.json``, then mapped to ``task``'s own:
    ``{"answer": reply, "lines": [...], "rag_lines": [...]}``."""
    rag = json.loads((folder / RAG_FILE).read_text(encoding="utf-8"))
    cited = benchmark.parse(rag_task(task, rag), reply, run=run)
    rag_lines = benchmark.Parsed.model_validate_json(cited).lines
    of = rag["task_lines_of"]
    lines = sorted({line for rag_line in rag_lines for line in of[rag_line]})
    return Mapped(answer=reply, lines=lines, rag_lines=rag_lines).model_dump_json()


def queries(tasks: Iterable[Task]) -> list[str]:
    """The text embedded for each of ``tasks``: its question."""
    return [task.question for task in tasks]


def recall(
    tasks: Sequence[Task], ks: Iterable[int], embedder: Endpoint, cache: Path
) -> list[dict[str, Any]]:
    """For each of ``ks``, over ``tasks``: the median tokens of the RAG haystack
    (``o200k_base``, its lines joined), the share of gold lines in it and of tasks
    with all of theirs, and LC-EBG's needle coverage as ``build_rag_haystack.py``
    prints it, the share of gold facts in a top-K chunk and of tasks with all. Each
    task is ranked once, from the vectors in ``cache``."""
    encoder = tiktoken.get_encoding(TOKEN_COUNT_ENCODING)
    normalized_chunks = [lcebg.normalize_for_match(chunk.text) for chunk in chunks()]
    matrix, _ = chunk_matrix(embedder, cache)
    questions, _ = query_vectors(queries(tasks), embedder, cache)
    ks = list(ks)
    tokens: dict[int, list[int]] = {k: [] for k in ks}
    counts = {k: collections.Counter() for k in ks}
    for task, question in zip(tasks, questions, strict=True):
        order, sims = lcebg.ranked(matrix, question)
        facts = task.gold["evidence_facts"]
        holding = [set(lcebg.find_gold_chunk_ids(f, normalized_chunks)) for f in facts]
        wanted = set(task.gold["evidence_lines"])
        for k in ks:
            rag = _rag(task, k, embedder, order, sims)
            tokens[k].append(len(encoder.encode("\n".join(rag["lines"]))))
            present = {line for lines in rag["task_lines_of"] for line in lines}
            covered = _needles(holding, set(order[:k].tolist()))
            counts[k].update(
                gold=len(wanted),
                found=len(wanted & present),
                all_gold=wanted <= present,
                facts=len(covered),
                facts_in=sum(covered),
                all_facts=all(covered),
            )
    return [_recall_row(k, len(tasks), tokens[k], counts[k]) for k in ks]


def _recall_row(
    k: int, task_count: int, tokens: list[int], counts: collections.Counter
) -> dict[str, Any]:
    def share(part: str, whole: int) -> float | None:
        return counts[part] / whole if whole else None

    return {
        "k": k,
        "tasks": task_count,
        "median_tokens": statistics.median(tokens) if tokens else None,
        "gold_line_recall": share("found", counts["gold"]),
        "all_gold_lines": share("all_gold", task_count),
        "fact_coverage": share("facts_in", counts["facts"]),
        "all_facts": share("all_facts", task_count),
    }


def _needles(holding: list[set[int]], top: set[int]) -> list[bool]:
    """Whether each fact counts as in the ``top`` chunks as LC-EBG's coverage counts
    it, ``holding`` the chunks holding each: its facts are those up to the last a
    chunk holds, a fact a chunk holds counted as found in a top chunk that does, the
    others as not found; all of them, not found, when no chunk holds any."""
    held = [i for i, chunks_of in enumerate(holding) if chunks_of]
    if not held:
        return [False] * len(holding)
    return [bool(chunks_of & top) for chunks_of in holding[: held[-1] + 1]]
