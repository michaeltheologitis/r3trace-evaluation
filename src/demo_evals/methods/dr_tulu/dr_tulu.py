"""DR Tulu's agent harness (Shao et al., "DR Tulu: Reinforcement Learning with Evolving
Rubrics for Deep Research", arXiv 2511.19399; https://github.com/rlresearch/dr-tulu,
Apache-2.0), run as it ships: its auto_search workflow (``auto_search_sft.py``,
vendored) with dr-agent's client, prompt (``v20250907``), tools and defaults, asked a
benchmark's question in its exact-answer mode, over the benchmark's passages in place
of the web, through dr-agent's own local search and browse tools under the prompt's
tool names. The method is the harness; the model is the run's: with DR Tulu-8B as the
model, it is DR Tulu itself. A benchmark's module in ``FORMS``, beside this one, gives
the question (``question(task)``), the passages (``rows(task)``), the quotes a cited
snippet stands for (``quotes(task, cited)``) and the parse of a reply
(``parse(task, reply, run)``, :func:`parse`). Connected only to the benchmarks
in ``FORMS`` (``BENCHMARKS``), every variant of each: run refuses any other.

The passages are searched by BM25 (``bm25``, standing in for pyserini's), one index
per distinct set of passages, built once and cached in the runs folder
(``INDEX_CACHE``), by the hash of the passages, so every question with the same ones
(every question of ``multihop-rag:nall``) reads the same index.

Each task runs in a process of its own (``child.py``), since dr-agent keeps state
process-wide (its clients' semaphores, its MCP backend's searcher); a cancel kills it.
The process calls the endpoint itself, through litellm, so each call gets litellm's
timeout, as every other method's call does, and dr-agent's own retries. Every request
it makes goes through its watch (``child.watch``), which logs each call to the
endpoint with its reply, whose usage the answer counts exactly, refuses one with a
field dr-agent's client sends only with a sampling parameter, and logs every other
request's URL. The model is the endpoint's, at its base URL; only a model of litellm's
``openai`` provider may go without one, and only it, at OpenAI's URL, falls back to
``OPENAI_API_KEY`` without a key (:func:`resolved`); any other
endpoint without a key is sent the config's dummy key. No temperature or top_p is
sent; the endpoint's seed and ``max_tokens``, those it has, go on every call. The
model's tokenizer, for a model dr-agent calls by text completion with its chat
template, is the served model's own, by its name on the Hugging Face Hub.

The answer is the workflow's final response, the ``\\boxed{}`` answer in its
exact-answer mode. Its official citations are the snippet ids DR Tulu's own evaluation
reads in the text the workflow took the response from: each ``<cite id="...">claim</cite>``
on one line (``STRICT_CITE``). Each one a tool call showed is a snippet or webpage of a
passage, whose quotes the benchmark's module gives. The audit keeps what a lenient reading would cite instead, every
``<cite>`` tag's ``id`` or ``ids``, a tag closed at once included (``CITE_IDS``),
with those ids' quotes already located (``lenient_quotes``), so that the answer can be
scored that way by putting them in its ``quotes``; and the raw tags. Its usage is that
of every call the process sent; its audit counts the tool calls.

Each attempt's logs go to ``dr-tulu/<n>/`` in the task folder, numbered one past the
highest there: ``command.json`` (the process's command line and input, not the key),
``calls.jsonl`` (the watch's log: each request without its messages, with its reply),
the process's ``stdout.txt`` and ``stderr.txt``, and its ``out/``, its working folder,
with ``result.json``: the final response, the text it came from, the search agent's
text and its tool calls, each document with what it showed.
"""

import collections
import contextlib
import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import litellm
import structlog
from r3trace.masking import one_line

from demo_evals.core import Answer, Endpoint, Task
from demo_evals.methods.dr_tulu import bm25, multihop_rag

if TYPE_CHECKING:
    from r3trace.runs import StageRun

log = structlog.get_logger()

FORMS = {"multihop-rag": multihop_rag}
BENCHMARKS = tuple(FORMS)
CACHES = True
VERSIONED = ("dr-agent", "fastmcp", "litellm", "transformers", "nltk")
OPENAI = "openai"
OPENAI_KEY_VARIABLE = "OPENAI_API_KEY"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
INDEX_CACHE = Path("indexes") / "dr-tulu"
INDEX_KIND = "bm25-v1"
HASH_CHARS = 16
CORPUS, INDEX = "corpus.jsonl", "index"
LOG_FOLDER = "dr-tulu"
COMMAND, CALLS, STDOUT, STDERR = (
    "command.json",
    "calls.jsonl",
    "stdout.txt",
    "stderr.txt",
)
OUT, INPUT, RESULT = "out", "input.json", "result.json"
KEY_VARIABLE = "DR_TULU_API_KEY"
INHERITED = f"run's environment, its values not recorded, and the key in {KEY_VARIABLE}"
RUNNER = Path(__file__).with_name("child.py")
POLL_SECONDS = 1.0
STDERR_LINES = 3
STDERR_TAIL_BYTES = 8_192
TOKEN_KINDS = ("prompt", "completion", "total")
# Each cite tag's ids, as id= or ids=, quoted or not, around a claim or closed at once.
CITE_IDS = re.compile(r"""<cite\s+ids?\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>/]+))""")
# Each cite tag as written, opening or closed at once.
CITE_TAGS = re.compile(r"<cite\b[^>]*>")
# DR Tulu's own reading of a citation, as its evaluation
# (agent/evaluation/sqa_eval/convert_to_asta_format.py) reads one.
STRICT_CITE = re.compile(
    r"[ \t]*<cite id=[\"']?([^\"'>\s]+)[\"']?>\s*(.*?)\s*</cite>[ \t]*"
)
THINK_END, ANSWER_START, ANSWER_END = "</think>", "<answer>", "</answer>"
OVER_LIMIT = "exceed allowed tool call requests"
CANCELLED = "cancelled: the run was interrupted"

_index_lock = threading.Lock()


class DrTuluError(RuntimeError):
    """DR Tulu did not give an answer."""


def answer(
    task: Task,
    endpoint: Endpoint,
    folder: Path,
    cancel: threading.Event | None = None,
    benchmark: str | None = None,
    runs_dir: Path = Path("runs"),
) -> Answer:
    """DR Tulu's answer to ``task``, in the form ``benchmark``'s module in ``FORMS``
    gives it, over its passages' index, cached in ``runs_dir``, run in a process of its
    own with its logs in a new attempt folder under ``folder/dr-tulu/``. An answer is an
    error, with no text, when the endpoint has no base URL and its model is not
    OpenAI's, when the run is cancelled, when the process exits non-zero or gives no
    result, when the workflow fails, when its answer is empty, or when anything else
    fails. Its quotes are those of the snippets its answer cites as DR Tulu reads them
    (:func:`cited`), those a lenient reading cites kept in its audit, its
    usage that of every call the process sent (:func:`usage`), and its audit what the
    result and the calls log show it did (:func:`audit`)."""
    logs = result = None
    quotes: list[dict[str, Any]] = []
    lenient: list[dict[str, Any]] | None = None
    try:
        called = resolved(endpoint)
        if cancel is not None and cancel.is_set():
            raise DrTuluError(CANCELLED)
        form = FORMS[benchmark]
        index = cached_index(form.rows(task), runs_dir / INDEX_CACHE)
        logs = _attempt_folder(folder / LOG_FOLDER)
        _ask(form.question(task), called, index, logs, cancel)
        result = _result(logs)
        text, error = _reply(result), None
        found = cited(result)
        quotes = form.quotes(task, _documents(found, found["ids"]))
        lenient = form.quotes(task, _documents(found, found["lenient_ids"]))
    except DrTuluError as failure:
        text, error = "", one_line(failure)
    except Exception as failure:
        log.exception("dr_tulu_failed", task=task.id)
        text, error = "", one_line(failure)
    calls = [] if logs is None else read_calls(logs / CALLS)
    return Answer(
        text=text,
        usage=usage(calls, endpoint.model),
        error=error,
        quotes=quotes,
        audit=None if logs is None else audit(result, calls, lenient),
    )


def parse(
    task: Task,
    reply: str,
    folder: Path,
    run: "StageRun | None" = None,
    benchmark: str | None = None,
) -> str:
    """``reply`` as ``benchmark``'s module in ``FORMS`` parses it, for ``run`` to save
    as the answer's ``answer_parsed`` (``folder`` is not read)."""
    return FORMS[benchmark].parse(task, reply, run=run)


def resolved(endpoint: Endpoint) -> Endpoint:
    """``endpoint`` as dr-tulu calls it: for a model of litellm's ``openai`` provider
    without a base URL or with OpenAI's, at OpenAI's URL and, without a key, with
    ``OPENAI_API_KEY``'s value; any other as it is, never sent that key, but refused
    without a base URL. One of the ``openai`` provider at another URL is refused too:
    dr-agent would call it by text completion as ``hosted_vllm/openai/<model>``."""
    provider = litellm.get_llm_provider(endpoint.model)[1]
    at_openai = (endpoint.base_url or DEFAULT_BASE_URL).rstrip("/") == DEFAULT_BASE_URL
    if provider == OPENAI and at_openai:
        return dataclasses.replace(
            endpoint,
            base_url=DEFAULT_BASE_URL,
            api_key=endpoint.api_key or os.environ.get(OPENAI_KEY_VARIABLE),
        )
    if provider == OPENAI:
        raise DrTuluError(
            f"{endpoint.model} at {endpoint.base_url} is refused: dr-agent would call "
            f"it as hosted_vllm/{endpoint.model}; name it "
            f"hosted_vllm/{served_name(endpoint.model)}"
        )
    if endpoint.base_url is None:
        raise DrTuluError(
            f"{endpoint.model} needs a base URL: only a model of litellm's openai "
            f"provider is sent to OpenAI's, and its provider is {provider}"
        )
    return endpoint


def cached_index(rows: list[dict[str, str]], cache: Path) -> Path:
    """The folder of the BM25 index of the passages ``rows`` in ``cache``, with the
    passages in its ``corpus.jsonl``, built when it is not there yet
    (:func:`_build_index`), named by the hash of the passages."""
    corpus = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    digest = hashlib.sha256(corpus.encode()).hexdigest()[:HASH_CHARS]
    folder = cache / f"{INDEX_KIND}-{digest}"
    with _index_lock:
        if not folder.exists():
            _build_index(rows, corpus, folder)
    return folder


def _build_index(rows: list[dict[str, str]], corpus: str, folder: Path) -> None:
    """Writes the passages ``rows``, ``corpus`` as JSON lines, and their index to a new
    folder beside ``folder``, then renames it to ``folder``, so that it is written
    whole or not at all; one another process renamed there first is kept."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    building = Path(tempfile.mkdtemp(prefix=f".{folder.name}-", dir=folder.parent))
    try:
        (building / CORPUS).write_text(corpus, encoding="utf-8")
        index = bm25.build((row["id"] for row in rows), (r["contents"] for r in rows))
        bm25.save(index, building / INDEX)
        built = _renamed(building, folder)
    finally:
        shutil.rmtree(building, ignore_errors=True)
    if built:
        log.info("dr_tulu_index_built", folder=str(folder), passages=len(rows))


def _renamed(source: Path, target: Path) -> bool:
    """Whether ``source`` was renamed to ``target``: not when another process made
    ``target`` first."""
    try:
        source.rename(target)
    except OSError:
        if target.exists():
            return False
        raise
    return True


def _ask(
    question: str,
    endpoint: Endpoint,
    index: Path,
    logs: Path,
    cancel: threading.Event | None,
) -> None:
    """Runs DR Tulu on ``question`` over the passages and index in ``index``, in a
    process of its own calling ``endpoint``, its key in its environment alone, with its
    command line and input in ``logs``, and its calls log and output there; raises
    :class:`DrTuluError` if it exits non-zero."""
    out = logs / OUT
    out.mkdir()
    given = {
        "question": question,
        "model": endpoint.model,
        "served_model": served_name(endpoint.model),
        "tokenizer": served_name(endpoint.model),
        "base_url": endpoint.base_url,
        "seed": endpoint.seed,
        "max_tokens": endpoint.max_tokens,
        "corpus": str(index / CORPUS),
        "index": str(index / INDEX),
        "calls": str(logs / CALLS),
        "result": str(out / RESULT),
        "key_variable": KEY_VARIABLE,
    }
    argv = [sys.executable, "-I", str(RUNNER), str(logs / INPUT)]
    _write_json(logs / INPUT, given)
    _write_json(
        logs / COMMAND,
        {"argv": argv, "environment": INHERITED, "input": given},
    )
    environment = {**os.environ, KEY_VARIABLE: endpoint.api_key or ""}
    status = _run(argv, logs, environment, cancel)
    if status != 0:
        raise DrTuluError(
            f"the DR Tulu process exited with status {status}: {_said(logs)}"
        )


def served_name(model: str) -> str:
    """``model``, a litellm model string, as its server names it: without litellm's
    provider prefix (``hosted_vllm/``, ``openai/``)."""
    return litellm.get_llm_provider(model)[0]


def _write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _run(
    argv: list[str],
    logs: Path,
    environment: dict[str, str],
    cancel: threading.Event | None,
) -> int:
    """``argv``'s exit status, run in ``logs/out/`` with ``environment`` and stdin
    ``/dev/null``, its stdout and stderr written to ``logs`` as they come."""
    with (logs / STDOUT).open("wb") as stdout, (logs / STDERR).open("wb") as stderr:
        process = subprocess.Popen(
            argv,
            cwd=logs / OUT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        return _wait(process, cancel)


def _wait(process: subprocess.Popen, cancel: threading.Event | None) -> int:
    """``process``'s exit status, however long it runs; once ``cancel`` is set, its
    process group is killed and :class:`DrTuluError` raised."""
    while not (cancel and cancel.is_set()):
        with contextlib.suppress(subprocess.TimeoutExpired):
            return process.wait(timeout=POLL_SECONDS)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    raise DrTuluError(CANCELLED)


def _said(logs: Path) -> str:
    """The last ``STDERR_LINES`` lines the process wrote to stderr, of its last
    ``STDERR_TAIL_BYTES``."""
    path = logs / STDERR
    with path.open("rb") as stderr:
        stderr.seek(max(0, path.stat().st_size - STDERR_TAIL_BYTES))
        lines = stderr.read(STDERR_TAIL_BYTES).decode(errors="replace").splitlines()
    return " | ".join(line.strip() for line in lines[-STDERR_LINES:] if line.strip())


def _result(logs: Path) -> dict[str, Any]:
    """The process's ``result.json``; raises :class:`DrTuluError` if there is none
    that is a JSON object, or it holds an error."""
    path = logs / OUT / RESULT
    result = _parsed(path.read_bytes()) if path.is_file() else None
    if not isinstance(result, dict):
        raise DrTuluError(f"the DR Tulu process gave no result: {_said(logs)}")
    if result.get("error"):
        raise DrTuluError(str(result["error"]))
    return result


def _reply(result: dict[str, Any]) -> str:
    """The workflow's final response; raises :class:`DrTuluError` if it is not text or
    is blank."""
    response = result.get("final_response")
    if not isinstance(response, str) or not response.strip():
        raise DrTuluError(f"DR Tulu's answer is empty: {response!r}")
    return response


def _parsed(data: bytes | str) -> Any:
    """``data`` as JSON, or as text when it is not JSON."""
    try:
        return json.loads(data)
    except ValueError:
        return data if isinstance(data, str) else data.decode(errors="replace")


def answer_text(text: str) -> str:
    """The part of ``text``, an agent's generated text, that the workflow takes its
    final response from (its agents' ``postprocess_output``, before the ``\\boxed{}``
    is taken out): after the first ``</think>``, and of that, what the first
    ``<answer>`` and the ``</answer>`` after it hold, when it has one."""
    if THINK_END in text:
        text = "".join(text.split(THINK_END)[1:]).strip()
    if ANSWER_START in text:
        text = text.split(ANSWER_START)[1].split(ANSWER_END)[0].strip()
    return text


def cited_ids(text: str) -> list[str]:
    """The snippet ids ``text`` cites as DR Tulu's evaluation reads them: of each
    ``<cite id=...>`` around a claim with its ``</cite>`` on its line, each of its
    comma-separated ids, in order."""
    return [
        cited
        for match in STRICT_CITE.finditer(text)
        for cited in match.group(1).split(",")
        if cited
    ]


def leniently_cited_ids(text: str) -> list[str]:
    """The snippet ids ``text`` cites as a lenient reading reads them: of each
    ``<cite>`` tag, each of the comma-separated ids of its ``id`` or ``ids``, quoted or
    not, whether the tag is around a claim or closed at once (``<cite id="S1"/>``), in
    order."""
    named = ("".join(match.groups(default="")) for match in CITE_IDS.finditer(text))
    return [cited.strip() for ids in named for cited in ids.split(",") if cited.strip()]


def shown(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each id a tool call of the search agent showed, ``<call id>-<index>``, and its
    document, as ``result.json`` keeps them, with its tool."""
    documents = {}
    for call in result["tool_calls"]:
        for number, document in enumerate(call["documents"] if call["call_id"] else []):
            snippet = f"{call['call_id']}-{number}"
            documents[snippet] = {**document, "id": snippet, "tool": call["tool"]}
    return documents


def cited(result: dict[str, Any]) -> dict[str, Any]:
    """What the answer cites, in the text its final response came from
    (:func:`answer_text`): its cite tags as written, ``tags``; the ids DR Tulu's
    evaluation reads, ``ids``, the official ones (:func:`cited_ids`), and those a
    lenient reading reads, ``lenient_ids`` (:func:`leniently_cited_ids`); the document
    a tool call showed under each id of either, ``shown``, by id; and the ids of either
    no tool call showed, ``unknown``."""
    text = answer_text(result["text"])
    ids, lenient = cited_ids(text), leniently_cited_ids(text)
    documents = shown(result)
    either = list(dict.fromkeys(ids + lenient))
    return {
        "tags": CITE_TAGS.findall(text),
        "ids": ids,
        "lenient_ids": lenient,
        "shown": {cid: documents[cid] for cid in either if cid in documents},
        "unknown": [cid for cid in either if cid not in documents],
    }


def _documents(found: dict[str, Any], ids: list[str]) -> list[dict[str, Any]]:
    """The documents shown under ``ids``, those of them a tool call showed, in order."""
    return [found["shown"][cid] for cid in ids if cid in found["shown"]]


def read_calls(path: Path) -> list[dict[str, Any]]:
    """The watch's log at ``path``, one request a line, its lines split at newlines
    alone, but a line that is not one; none without a log."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    return [call for call in map(_parsed, lines) if isinstance(call, dict)]


def _model_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [call for call in calls if "other" not in call]


def usage(calls: list[dict[str, Any]], model: str) -> dict[str, Any]:
    """The usage of the model calls in ``calls`` the process sent, under ``model``: the
    ``tokens`` their replies report, summed, ``None`` when none reports any; the
    ``usd`` litellm prices those tokens at, ``None`` when it can't; and the number of
    ``calls``. None for no call sent."""
    sent = [call for call in _model_calls(calls) if call["refused"] is None]
    if not sent:
        return {}
    reported = [
        call["response"]["usage"]
        for call in sent
        if isinstance(call.get("response"), dict) and call["response"].get("usage")
    ]
    tokens = None
    if reported:
        tokens = {
            kind: sum(used.get(f"{kind}_tokens") or 0 for used in reported)
            for kind in TOKEN_KINDS
        }
    return {model: {"tokens": tokens, "usd": _usd(model, tokens), "calls": len(sent)}}


def _usd(model: str, tokens: dict[str, int] | None) -> float | None:
    if tokens is None:
        return None
    try:
        costs = litellm.cost_per_token(
            model=model,
            prompt_tokens=tokens["prompt"],
            completion_tokens=tokens["completion"],
        )
    except (
        litellm.exceptions.ModelNotMappedError,
        litellm.BadRequestError,
        litellm.NotFoundError,
    ):
        return None
    return float(sum(costs))


def audit(
    result: dict[str, Any] | None,
    calls: list[dict[str, Any]],
    lenient_quotes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """What DR Tulu did: which agent gave the answer, why the search agent stopped,
    its tool calls by tool (``tool_calls``), those over its limit, which it is told it
    may not make, and those that failed; the answer's cite tags as written, the ids DR
    Tulu's evaluation reads (``cited_ids``, the official ones), those a lenient reading
    reads (``lenient_cited_ids``) and their quotes, ``lenient_quotes``, the passage and
    tool of each id of either a tool call showed, those no tool call showed, and the
    ids the agents' text cites anywhere, read leniently; then, from the calls log, the
    model calls sent and refused, and the URLs of every other request. A result there
    is none of gives the calls log's counts alone."""
    model_calls = _model_calls(calls)
    logged = {
        "model_calls": sum(call["refused"] is None for call in model_calls),
        "refused_calls": sum(call["refused"] is not None for call in model_calls),
        "other_requests": [call["other"] for call in calls if "other" in call],
    }
    if result is None or result.get("error"):
        return logged
    made = [call for call in result["tool_calls"] if call["call_id"]]
    found = cited(result)
    return {
        "answered_by": result["answered_by"],
        "stopped_reason": result["stopped_reason"],
        "tool_calls": dict(collections.Counter(call["tool"] for call in made)),
        "tool_calls_over_limit": sum(
            (call["error"] or "").lower() == OVER_LIMIT for call in result["tool_calls"]
        ),
        "tool_calls_failed": sum(bool(call["error"]) for call in made),
        "cite_tags": found["tags"],
        "cited_ids": found["ids"],
        "lenient_cited_ids": found["lenient_ids"],
        "lenient_quotes": lenient_quotes,
        "cited": [
            {key: document[key] for key in ("id", "tool", "docid", "title", "url")}
            for document in found["shown"].values()
        ],
        "unknown_cited_ids": found["unknown"],
        "cited_anywhere": sorted(
            set(leniently_cited_ids(result["search_text"]))
            | set(leniently_cited_ids(result["text"]))
        ),
        **logged,
    }


def _attempt_folder(logs: Path) -> Path:
    """A new folder in ``logs`` for this attempt's logs, numbered one past the highest
    number there, from 1."""
    logs.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.name) for path in logs.iterdir() if path.name.isdecimal()]
    attempt = logs / str(max(numbers, default=0) + 1)
    attempt.mkdir()
    return attempt


@functools.cache
def versions() -> dict[str, Any]:
    """The installed dr-agent's, fastmcp's, litellm's, transformers' and nltk's
    versions."""
    return {name: importlib.metadata.version(name) for name in VERSIONED}
