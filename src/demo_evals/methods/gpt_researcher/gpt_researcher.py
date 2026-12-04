"""GPT-Researcher (Assaf Elovic and Tavily, https://github.com/assafelovic/gpt-researcher,
``gpt-researcher`` 0.17.0, Apache-2.0) run as it ships, its standard research pipeline
and default config, in its local-documents mode over the task's documents, once per
task: it chooses an agent role, plans up to 3 sub-queries from a first search and adds
the query, keeps for each the chunks of the documents its BM25 ranks best, and writes
its report to a custom prompt (``write_report(custom_prompt=...)``, its documented way
to instruct the report). A benchmark's module in ``FORMS``, beside this one, gives the
documents, the query and the custom prompt (``documents(task)``, ``query(task)``,
``custom_prompt(task)``); it is
connected only to those (``BENCHMARKS``), every variant of each, and run refuses any
other. Its ``deep`` mode searches the web whatever its report source, so only the
standard pipeline runs.

Each task's GPT-Researcher runs in a process of its own (``child.py``), since it is
configured through process-wide environment variables, with an environment of its
settings alone (:func:`settings`) over a few of this process's (``SYSTEM_VARIABLES``),
so that none of the run's keys or proxies and none of GPT-Researcher's own variables
reach it. It searches only the task's documents: they are its ``DOC_PATH``; its first
retriever, which its planner searches first, is its ``custom`` one, served in the
process by GPT-Researcher's own BM25 over the same documents; and its context filter is
``keyword``, its BM25, the one its ``auto`` takes without a TypeSafe key. Nothing else
leaves the process: before GPT-Researcher is imported, an audit hook refuses every
connection and name lookup but to the relay's socket and that search, and starting
any process (GPT-Researcher's OpenAI client starts ``uname -p`` for its headers, which
the relay never sends on); a task in which it refused a connection or name lookup, or
in which an HTTP client in native code was loaded, which it can't see, fails.
Unstructured, which GPT-Researcher's document loader imports, would ping its telemetry
on import: ``DO_NOT_TRACK`` turns that off.

Every role GPT-Researcher has calls the endpoint's model, named as its server names it
(litellm's provider prefix off, when litellm knows it), through its ``openai``
provider; only a model of litellm's ``openai`` provider may go without a base URL, and
then goes to OpenAI's with ``OPENAI_API_KEY`` if it has no key (:func:`resolved`); any
other endpoint without a key is sent none. Its model calls go over a Unix socket to a
relay in this process (:class:`Relay`), which sends on to the endpoint, as it checked
them, only chat completions of text messages for its model with exactly its seed, a
``max_tokens`` GPT-Researcher sends (:func:`allowed_max_tokens`) and no field it does
not send, adding the endpoint's key in place of the placeholder the process sends, and
logs every request with its reply, a streamed one summed up (:func:`streamed`). No
sampling parameter is sent: GPT-Researcher's temperatures are set to none through its
``LLM_KWARGS``, which it applies last to every call, as are the endpoint's seed and
``max_tokens``, those it has, the latter replacing GPT-Researcher's own (``max_tokens``
goes as ``max_completion_tokens``, the name its client sends it by and vLLM and OpenAI
read). Its client retries a failed call as it ships, and so does GPT-Researcher, each
try a request the relay logs and counts; each request may take what litellm gives the
repo's other methods' calls (:func:`call_timeout`), and one that takes longer is
answered with a 504 the client is told not to retry. GPT-Researcher's own timeout of
each wait for a reply, 300 s, and its client's, 600 s, are set past the relay's, so
that the relay's answers first. The process runs as long as GPT-Researcher does: only a
cancel stops it, killing it. The calls it left under way are waited for, up to
``DRAIN_SECONDS``, so that their usage counts, but not on a cancel; those still under
way are counted in the audit.

The answer is GPT-Researcher's report, free text. GPT-Researcher carries on without a
call that failed (a default agent, the question alone for sub-queries) and without a
search that failed (no results), so a task degraded so fails, and the next run tries
it again: one whose call the relay refused, one with a call that got no 2xx and no
later try of whose messages did, and one whose search failed, was never made or took
past its retriever's wait. A report written from an empty context is GPT-Researcher's
own abstention, kept as its answer and flagged in the audit. Its usage is that of every
call the relay sent on, as the server reported it, priced by litellm when it can. Its
``audit`` gives the agent GPT-Researcher chose, the sub-queries it planned, the searches
it made, its context's size and whether it was empty, what the guard refused, and the
calls sent on, refused, failed for good and left under way.

Each attempt's files go to ``gpt-researcher/<n>/`` in the task folder, numbered one past
the highest there so a retry keeps the earlier ones: ``command.json`` (the process's
command line, its environment, its request and each document's file and size; the
documents themselves are written to a temporary folder, removed after), ``calls.jsonl``
(the relay's log), the process's ``stdout.txt`` and ``stderr.txt``, and its ``out/``,
its working folder: ``result.json`` and ``context.txt``.
"""

import contextlib
import dataclasses
import datetime
import functools
import hashlib
import http.server
import importlib.metadata
import json
import os
import signal
import socketserver
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from typing import Any

import httpx
import litellm
import structlog
from r3trace.masking import one_line, register_key

from demo_evals.core import HASH_CHARS, Answer, Endpoint, Task, safe_name
from demo_evals.methods.gpt_researcher import multihop_rag

log = structlog.get_logger()

FORMS = {"multihop-rag": multihop_rag}
BENCHMARKS = tuple(FORMS)
DISTRIBUTION = "gpt-researcher"
CLIENT_DISTRIBUTION = "langchain-openai"
PROVIDER = "openai"
OPENAI = "openai"
OPENAI_KEY_VARIABLE = "OPENAI_API_KEY"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
RELAY_URL = "http://relay"
API_PATH = "/v1"
CHAT_PATH = "/chat/completions"
NO_KEY = "none-the-relay-adds-it"
# What GPT-Researcher 0.17.0 asks of its calls on this path: create_chat_completion's
# default (agent choice) and its config's FAST_, SMART_ and STRATEGIC_TOKEN_LIMIT.
SHIPPED_MAX_TOKENS = frozenset({4000, 6000, 8000, 12000})
RELAYED_FIELDS = frozenset(
    {
        "messages",
        "model",
        "stream",
        "stream_options",
        "seed",
        "max_completion_tokens",
    }
)
TEXT_PART = "text"
# The process's waits outlast the relay's, so the relay's timeout answers them.
CLIENT_GRACE_SECONDS = 60
# litellm's request_timeout when nothing sets it, and what its completion() takes then.
LITELLM_UNSET_TIMEOUT_SECONDS = 6000.0
LITELLM_COMPLETION_TIMEOUT_SECONDS = 600.0
DRAIN_SECONDS = 60
JSON = "application/json"
EVENT_STREAM = "text/event-stream"
SSE_DATA = "data:"
BAD_REQUEST_STATUS = 400
REFUSED_STATUS = 403
UNREACHED_STATUS = 502
TIMED_OUT_STATUS = 504
# GPT-Researcher's OpenAI client retries a 5xx unless the reply says not to.
NOT_RETRIED = {"x-should-retry": "false"}
# A timeout once the request reached the endpoint, which a retry would wait out again.
TIMED_OUT = (httpx.ReadTimeout, httpx.WriteTimeout)
REFUSED_LOGGED_BYTES = 10_000
SECONDS_DIGITS = 3
POLL_SECONDS = 1.0
LOG_FOLDER = "gpt-researcher"
DOCUMENTS, OUT, DOCUMENT_SUFFIX = "documents", "out", ".txt"
COMMAND, CALLS, STDOUT, STDERR = (
    "command.json",
    "calls.jsonl",
    "stdout.txt",
    "stderr.txt",
)
REQUEST, SOCKET, RESULT = "request.json", "model.sock", "result.json"
# A short fixed folder: a Unix socket's path is at most 108 bytes, and TMPDIR may be long.
SHARED_ROOT = "/tmp"
SHARED_PREFIX = "gpt-researcher-"
SYSTEM_VARIABLES = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR")
RUNNER = Path(__file__).with_name("child.py")
STDERR_LINES = 3
STDERR_TAIL_BYTES = 8_192
TOKEN_KINDS = ("prompt", "completion", "total")
PLANNED = "query_planned"
SUCCESS, SUCCESS_RANGE = 200, 100
# How long GPT-Researcher's custom retriever waits for its search (requests' timeout).
RETRIEVER_TIMEOUT_SECONDS = 20
NETWORK_EVENTS = "socket."
CANCELLED = "cancelled: the run was interrupted"


# A reply the relay sends the process: its status, content type, body and other headers.
Reply = tuple[int, str, bytes, dict[str, str]]


class GPTResearcherError(RuntimeError):
    """GPT-Researcher did not give an answer."""


def answer(
    task: Task,
    endpoint: Endpoint,
    folder: Path,
    cancel: threading.Event | None = None,
    benchmark: str | None = None,
) -> Answer:
    """GPT-Researcher's answer to ``task``, given the documents, query and custom prompt
    ``benchmark``'s module in ``FORMS`` gives it, run in a process of its own with its
    files in a new attempt folder under ``folder/gpt-researcher/``. An answer is an
    error, with no text, when the endpoint has no base URL and its model is not
    OpenAI's, when the run is cancelled, when the process exits non-zero or gives no
    report, when GPT-Researcher fails, when the guard refused a connection or name
    lookup or a native HTTP client was loaded, when its search failed, when the relay
    refused a call or a call failed and no later try of it succeeded (GPT-Researcher
    carries on without some, which would leave the task degraded, not failed), or when
    anything else fails (:func:`_reply`). Its usage is that of every call the relay sent
    on, whatever happened, and its audit what GPT-Researcher and the relay recorded
    (:func:`audit`)."""
    register_key(endpoint.api_key)
    attempt = relay = None
    try:
        called = resolved(endpoint)
        register_key(called.api_key)
        if cancel is not None and cancel.is_set():
            raise GPTResearcherError(CANCELLED)
        form = FORMS[benchmark]
        timeout = call_timeout()
        attempt = _attempt_folder(folder / LOG_FOLDER)
        with (
            tempfile.TemporaryDirectory(prefix=SHARED_PREFIX, dir=SHARED_ROOT) as name,
            _relay(
                Path(name) / SOCKET, called, attempt / CALLS, timeout, cancel
            ) as relay,
        ):
            shared = Path(name)
            asked = {
                "query": form.query(task),
                "custom_prompt": form.custom_prompt(task),
            }
            documents = form.documents(task)
            _ask(asked, documents, called, attempt, shared, timeout, cancel)
        text, error = _reply(attempt, read_calls(attempt / CALLS)), None
    except GPTResearcherError as failure:
        text, error = "", one_line(failure)
    except Exception as failure:
        log.exception("gpt_researcher_failed", task=task.id)
        text, error = "", one_line(failure)
    calls = [] if attempt is None else read_calls(attempt / CALLS)
    left = 0 if relay is None else relay.left
    return Answer(
        text=text,
        usage=usage(calls, endpoint.model),
        error=error,
        audit=None if attempt is None else audit(attempt, calls, left),
    )


def resolved(endpoint: Endpoint) -> Endpoint:
    """``endpoint`` as GPT-Researcher calls it: a model of litellm's ``openai`` provider
    without a base URL with OpenAI's, and then, without a key, ``OPENAI_API_KEY``'s
    value, as litellm does; any other model as it is, but refused without a base URL,
    since it would be sent to OpenAI. With a base URL, litellm is not asked its
    provider."""
    if endpoint.base_url is not None:
        return endpoint
    provider = _litellm_name(endpoint.model)[1]
    if provider != OPENAI:
        raise GPTResearcherError(
            f"{endpoint.model} needs a base URL: gpt-researcher sends a model without "
            f"one to OpenAI, and its provider is {provider or 'not one litellm knows'}"
        )
    return dataclasses.replace(
        endpoint,
        base_url=DEFAULT_BASE_URL,
        api_key=endpoint.api_key or os.environ.get(OPENAI_KEY_VARIABLE),
    )


def served_name(model: str) -> str:
    """``model``, a litellm model string, as its server names it: without litellm's
    provider prefix (``hosted_vllm/``, ``openai/``), or as it is when litellm knows no
    provider of it (``google/gemma-4-26B-A4B-it``)."""
    return _litellm_name(model)[0]


def _litellm_name(model: str) -> tuple[str, str | None]:
    """``model`` as its server names it and its litellm provider, as litellm gives them,
    or ``model`` and ``None`` when litellm knows no provider of it."""
    try:
        served, provider, *_ = litellm.get_llm_provider(model)
    except litellm.BadRequestError:
        return model, None
    return served, provider


def call_timeout() -> float:
    """The seconds the relay gives each model call:
    what litellm gives a chat completion that names no timeout, as every call of the
    other methods (llm, r3trace) and of the judge is: its ``request_timeout`` once set
    (via ``REQUEST_TIMEOUT``, e.g. 3600 for long runs), else 600; for the
    connection, each read and each write, as litellm's OpenAI client has it."""
    configured = float(litellm.request_timeout)
    explicit = getattr(litellm, "request_timeout_explicitly_set", False)
    if explicit or configured != LITELLM_UNSET_TIMEOUT_SECONDS:
        return configured
    return LITELLM_COMPLETION_TIMEOUT_SECONDS


def llm_kwargs(endpoint: Endpoint, timeout: float) -> dict[str, Any]:
    """What the process adds to GPT-Researcher's ``LLM_KWARGS``, which it applies last
    to every call's client: no temperature; its client's timeout one past the relay's
    ``timeout`` (its retries are its own); and the endpoint's seed and ``max_tokens``,
    those it has, the latter in place of GPT-Researcher's own."""
    given = {"seed": endpoint.seed, "max_tokens": endpoint.max_tokens}
    sent = {name: value for name, value in given.items() if value is not None}
    return {"temperature": None, "timeout": timeout + CLIENT_GRACE_SECONDS, **sent}


def settings(endpoint: Endpoint, documents: Path, timeout: float) -> dict[str, str]:
    """GPT-Researcher's settings, as its environment variables, that are not its
    defaults: its local documents in ``documents``; its first retriever ``custom``, the
    search the process serves (it sets ``RETRIEVER_ENDPOINT``); its context filter
    ``keyword``, which its ``auto`` takes without a TypeSafe key; every role the
    endpoint's model through its ``openai`` provider at the relay, with a placeholder
    for the key, which the relay adds; its wait for each reply one past the relay's
    ``timeout`` (its 300 s otherwise); and ``DO_NOT_TRACK``, so that Unstructured, which
    its document loader imports, sends no telemetry."""
    model = f"{PROVIDER}:{served_name(endpoint.model)}"
    return {
        "REPORT_SOURCE": "local",
        "DOC_PATH": str(documents),
        "RETRIEVER": "custom",
        "CONTEXT_FILTER": "keyword",
        "FAST_LLM": model,
        "SMART_LLM": model,
        "STRATEGIC_LLM": model,
        "OPENAI_BASE_URL": f"{RELAY_URL}{API_PATH}",
        "OPENAI_API_KEY": NO_KEY,
        "LLM_TIMEOUT": str(timeout + CLIENT_GRACE_SECONDS),
        "DO_NOT_TRACK": "1",
    }


def environment(given: dict[str, str]) -> dict[str, str]:
    """The process's environment: this process's ``SYSTEM_VARIABLES`` it has, and the
    settings ``given``."""
    kept = {name: os.environ[name] for name in SYSTEM_VARIABLES if name in os.environ}
    return kept | given


def expected_fields(endpoint: Endpoint) -> dict[str, Any]:
    """The model and seed each request the relay sends on has, exactly, ``None`` for
    one it must not have."""
    return {"model": served_name(endpoint.model), "seed": endpoint.seed}


def allowed_max_tokens(endpoint: Endpoint) -> frozenset[int | None]:
    """The ``max_completion_tokens`` a request the relay sends on may have, ``None`` for
    none: the endpoint's ``max_tokens`` alone when it has one, else those
    GPT-Researcher sends as it ships, ``SHIPPED_MAX_TOKENS``, or none."""
    if endpoint.max_tokens is not None:
        return frozenset({endpoint.max_tokens})
    return SHIPPED_MAX_TOKENS | {None}


def upstream_url(endpoint: Endpoint) -> str:
    """Where the relay sends chat completions: the endpoint's base URL, then
    ``/chat/completions``."""
    return f"{endpoint.base_url.rstrip('/')}{CHAT_PATH}"


def refusal(
    path: str,
    body: Any,
    expected: dict[str, Any],
    max_tokens: Collection[int | None],
) -> str | None:
    """Why the relay refuses a POST of ``body``, parsed, to ``path``, or ``None`` if it
    sends it on: it must be a JSON object posted to ``/v1/chat/completions`` with
    messages of text alone (:func:`text_only`), no field GPT-Researcher does not send
    (``RELAYED_FIELDS``), the ``expected`` model and seed, and one of ``max_tokens`` as
    its ``max_completion_tokens``, ``None`` for none."""
    if path != f"{API_PATH}{CHAT_PATH}":
        return f"only {API_PATH}{CHAT_PATH} is relayed, not {path}"
    if not isinstance(body, dict) or "messages" not in body:
        return "the request is not a JSON object with messages, each key once"
    if not text_only(body["messages"]):
        return "a message is not text: only text is relayed, never a URL to fetch"
    other = sorted(set(body) - RELAYED_FIELDS)
    if other:
        return f"the request has fields GPT-Researcher does not send: {other}"
    fixed = {name: body.get(name) for name in expected}
    if fixed != expected:
        return f"the request's {fixed} are not {expected}"
    asked = body.get("max_completion_tokens")
    if not (asked is None or type(asked) is int) or asked not in max_tokens:
        named = sorted(map(str, max_tokens))
        return f"the request's max_completion_tokens {asked} is not one of {named}"
    return None


def text_only(messages: Any) -> bool:
    """Whether ``messages`` is a list of messages each of whose content is a string or a
    list of ``{"type": "text"}`` parts: an image, audio or video part names a URL the
    upstream would fetch."""
    return isinstance(messages, list) and all(
        isinstance(message, dict) and _text(message.get("content"))
        for message in messages
    )


def _text(content: Any) -> bool:
    if isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == TEXT_PART for part in content
    )


def _request(data: bytes) -> Any:
    """``data`` as JSON, ``None`` when it is not JSON or an object in it has a key
    twice, which an upstream might read as the first and the relay as the last."""
    try:
        return json.loads(data, object_pairs_hook=_once_each)
    except (ValueError, RecursionError):
        return None


def _once_each(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("a key is given twice")
    return dict(pairs)


def streamed(data: bytes) -> dict[str, Any]:
    """A streamed reply, server-sent events, as the calls log keeps it: the ``content``
    of its chunks joined, its last ``finish_reason``, the ``usage`` of its last chunk
    that has one, ``None`` for none, and its count of ``chunks``."""
    chunks = []
    for line in data.decode(errors="replace").splitlines():
        if line.startswith(SSE_DATA):
            chunk = _parsed(line.removeprefix(SSE_DATA).strip())
            chunks += [chunk] if isinstance(chunk, dict) else []
    choices = [
        choice
        for chunk in chunks
        if isinstance(chunk.get("choices"), list)
        for choice in chunk["choices"]
        if isinstance(choice, dict)
    ]
    deltas = [choice.get("delta") for choice in choices]
    content = [d.get("content") for d in deltas if isinstance(d, dict)]
    finished = [
        choice["finish_reason"] for choice in choices if choice.get("finish_reason")
    ]
    used = [chunk["usage"] for chunk in chunks if chunk.get("usage")]
    return {
        "chunks": len(chunks),
        "content": "".join(text for text in content if isinstance(text, str)),
        "finish_reason": finished[-1] if finished else None,
        "usage": used[-1] if used else None,
    }


class Relay(socketserver.ThreadingUnixStreamServer):
    """The way to the model of a task's process: an HTTP server on the Unix socket
    ``path`` that sends each request :func:`refusal` lets through, as it parsed it, to
    ``endpoint`` with its key, waiting up to ``timeout`` seconds for its reply, and
    appends every request with its reply, a streamed one as :func:`streamed` sums it
    up, or why it was refused, to the calls log ``log_path``; of a refused request,
    only its first ``REFUSED_LOGGED_BYTES``."""

    daemon_threads = True

    def __init__(self, path: Path, endpoint: Endpoint, log_path: Path, timeout: float):
        super().__init__(str(path), RelayHandler)
        self.upstream = upstream_url(endpoint)
        self.expected = expected_fields(endpoint)
        self.max_tokens = allowed_max_tokens(endpoint)
        self.timeout = timeout
        key = endpoint.api_key
        self.headers = {
            "Content-Type": JSON,
            **({"Authorization": f"Bearer {key}"} if key else {}),
        }
        self.log_path = log_path
        self.lock = threading.Condition()
        self.under_way = self.left = 0
        self.closed = False

    def relay(self, path: str, data: bytes) -> Reply:
        """The status, content type and body of the reply to a POST of ``data`` to
        ``path``, logged with it."""
        started = datetime.datetime.now(datetime.UTC).isoformat()
        start = time.monotonic()
        body = _request(data)
        refused = refusal(path, body, self.expected, self.max_tokens) or self._admit()
        if refused is not None:
            log.warning("gpt_researcher_request_refused", why=refused)
            reply = _error(REFUSED_STATUS, f"refused: {refused}")
            logged = _parsed(data[:REFUSED_LOGGED_BYTES])
            self._log(started, start, path, logged, refused, reply)
            return reply
        try:
            reply = self._forward(json.dumps(body).encode())
            self._log(started, start, path, body, None, reply)
        finally:
            with self.lock:
                self.under_way -= 1
                self.lock.notify_all()
        return reply

    def _admit(self) -> str | None:
        """Why a call is refused now, or ``None``, the call then under way: once the
        process has ended."""
        with self.lock:
            if self.closed:
                return "the process has ended"
            self.under_way += 1
        return None

    def _log(
        self,
        started: str,
        start: float,
        path: str,
        request: Any,
        refused: str | None,
        reply: Reply,
    ) -> None:
        status, kind, body, _ = reply
        record = {
            "started": started,
            "seconds": round(time.monotonic() - start, SECONDS_DIGITS),
            "path": path,
            "request": request,
            "refused": refused,
            "status": status,
            "response": streamed(body)
            if kind.startswith(EVENT_STREAM)
            else _parsed(body),
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.lock, self.log_path.open("a", encoding="utf-8") as calls:
            calls.write(line)

    def drain(self, seconds: float) -> int:
        """Refuses every call from now on, and waits up to ``seconds`` for those under
        way to end; how many still are."""
        with self.lock:
            self.closed = True
            self.lock.wait_for(lambda: not self.under_way, seconds)
            return self.under_way

    def _forward(self, data: bytes) -> Reply:
        """The endpoint's reply to ``data``, a streamed one whole, or, when it fails, a
        502, which GPT-Researcher's client retries, as it retries any 5xx of the
        endpoint's, a connection that timed out included; but for a call whose reply or
        upload ran over the relay's timeout a 504 it is told not to retry."""
        try:
            response = _upstream_client().post(
                self.upstream,
                content=data,
                headers=self.headers,
                timeout=self.timeout,
            )
        except TIMED_OUT as failure:
            why = f"timed out after {self.timeout} s: {one_line(failure)}"
            return _error(TIMED_OUT_STATUS, f"the endpoint {why}", NOT_RETRIED)
        except (httpx.HTTPError, httpx.InvalidURL) as failure:
            return _error(UNREACHED_STATUS, f"the endpoint failed: {one_line(failure)}")
        return (
            response.status_code,
            response.headers.get("content-type", JSON),
            response.content,
            {},
        )


class RelayHandler(http.server.BaseHTTPRequestHandler):
    """Answers each POST on a connection, kept alive, as the :class:`Relay` says, a 400
    for one it can't read and a 502 when relaying it fails here; a client gone before
    its reply is not answered."""

    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        try:
            data = self.rfile.read(_content_length(self.headers.get("Content-Length")))
        except (ValueError, OSError) as failure:
            reply = _error(BAD_REQUEST_STATUS, f"unreadable: {one_line(failure)}")
        else:
            reply = self._relayed(data)
        status, kind, body, headers = reply
        with contextlib.suppress(OSError):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

    def _relayed(self, data: bytes) -> Reply:
        try:
            return self.server.relay(self.path, data)
        except OSError as failure:
            log.warning("gpt_researcher_relay_failed", error=one_line(failure))
            return _error(UNREACHED_STATUS, f"the relay failed: {one_line(failure)}")

    def log_message(self, format: str, *args: Any) -> None:
        pass


def _content_length(header: str | None) -> int:
    length = int(header or 0)
    if length < 0:
        raise ValueError(f"Content-Length {length} is negative")
    return length


@functools.cache
def _upstream_client() -> httpx.Client:
    """The one HTTP client every relay sends through, made on first use and shared by
    every thread; it trusts the system's certificates, as ``core``'s clients do."""
    return httpx.Client(verify=ssl.create_default_context())


def _error(status: int, message: str, headers: dict[str, str] | None = None) -> Reply:
    body = json.dumps({"error": {"message": message}}).encode()
    return status, JSON, body, headers or {}


def _parsed(data: bytes | str) -> Any:
    """``data`` as JSON, or as text when it is not JSON."""
    try:
        return json.loads(data)
    except ValueError:
        return data if isinstance(data, str) else data.decode(errors="replace")


@contextlib.contextmanager
def _relay(
    path: Path,
    endpoint: Endpoint,
    log_path: Path,
    timeout: float,
    cancel: threading.Event | None,
) -> Iterator[Relay]:
    """A :class:`Relay` serving while the block runs, each call waiting up to
    ``timeout`` seconds; after it, the calls still under way are waited for, up to
    ``DRAIN_SECONDS``, or not at all once ``cancel`` is set, so that their replies are
    logged, and those still under way kept in its ``left``."""
    server = Relay(path, endpoint, log_path, timeout)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        cancelled = cancel is not None and cancel.is_set()
        server.left = server.drain(0 if cancelled else DRAIN_SECONDS)
        if server.left:
            log.warning("gpt_researcher_calls_left_under_way", calls=server.left)
        server.server_close()


def file_names(names: Iterable[str]) -> dict[str, str]:
    """Each of ``names``' text file: ``core.safe_name`` of it with ``.txt`` added, and
    before ``.txt`` a short hash of it when that names an earlier one's file but for
    case, so that no two meet on a file system that ignores case."""
    files, taken = {}, set()
    for name in names:
        stem = safe_name(name)
        if stem.casefold() in taken:
            stem += f"-{hashlib.sha256(name.encode()).hexdigest()[:HASH_CHARS]}"
        taken.add(stem.casefold())
        files[name] = f"{stem}{DOCUMENT_SUFFIX}"
    return files


def _ask(
    asked: dict[str, str],
    documents: dict[str, str],
    endpoint: Endpoint,
    attempt: Path,
    shared: Path,
    timeout: float,
    cancel: threading.Event | None,
) -> None:
    """Runs GPT-Researcher on ``documents``, each a text file in ``shared``'s
    ``documents/``, asked its ``query`` and to write its report to its
    ``custom_prompt``, both in ``asked``, in a process of its own whose model calls go
    to a relay to ``endpoint`` at a socket in ``shared``, each waiting up to ``timeout``
    seconds, its request in ``shared``, and its command line, environment, request and
    documents' sizes in ``attempt``; raises :class:`GPTResearcherError` if it exits
    non-zero."""
    folder, out = shared / DOCUMENTS, attempt / OUT
    folder.mkdir()
    out.mkdir()
    files = file_names(documents)
    for name, text in documents.items():
        (folder / files[name]).write_text(text, encoding="utf-8", newline="")
    request = {
        **asked,
        "documents": str(folder),
        "files": list(files.values()),
        "llm_kwargs": llm_kwargs(endpoint, timeout),
        "socket": str(shared / SOCKET),
        "out": str(out),
    }
    given = settings(endpoint, folder, timeout)
    argv = [sys.executable, "-I", "-X", "utf8", str(RUNNER), str(shared / REQUEST)]
    record = {
        "argv": argv,
        "environment": {"set": given, "kept": sorted(environment({}))},
        "upstream": upstream_url(endpoint),
        "request": request,
        "documents": {files[name]: len(text) for name, text in documents.items()},
    }
    _write_json(attempt / COMMAND, record)
    _write_json(shared / REQUEST, request)
    status = _run(argv, attempt, environment(given), cancel)
    if status != 0:
        raise GPTResearcherError(
            f"the GPT-Researcher process exited with status {status}: {_said(attempt)}"
        )


def _write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _run(
    argv: list[str],
    attempt: Path,
    environment: dict[str, str],
    cancel: threading.Event | None,
) -> int:
    """``argv``'s exit status, run in ``attempt/out/`` with ``environment`` and stdin
    ``/dev/null``, its stdout and stderr written to ``attempt`` as they come."""
    stdout_path, stderr_path = attempt / STDOUT, attempt / STDERR
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            argv,
            cwd=attempt / OUT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        return _wait(process, cancel)


def _wait(process: subprocess.Popen, cancel: threading.Event | None) -> int:
    """``process``'s exit status, however long it runs; once ``cancel`` is set, its
    process group is killed and :class:`GPTResearcherError` raised."""
    while not (cancel and cancel.is_set()):
        with contextlib.suppress(subprocess.TimeoutExpired):
            return process.wait(timeout=POLL_SECONDS)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    raise GPTResearcherError(CANCELLED)


def _said(attempt: Path) -> str:
    """The last ``STDERR_LINES`` lines the process wrote to stderr, of its last
    ``STDERR_TAIL_BYTES``."""
    path = attempt / STDERR
    with path.open("rb") as stderr:
        stderr.seek(max(0, path.stat().st_size - STDERR_TAIL_BYTES))
        text = stderr.read(STDERR_TAIL_BYTES).decode(errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[-STDERR_LINES:])


def _result(attempt: Path) -> dict[str, Any] | None:
    """The process's ``result.json``, or ``None`` when it wrote none that is a JSON
    object."""
    path = attempt / OUT / RESULT
    result = _parsed(path.read_bytes()) if path.is_file() else None
    return result if isinstance(result, dict) else None


def _reply(attempt: Path, calls: list[dict[str, Any]]) -> str:
    """GPT-Researcher's report in the process's ``result.json``; raises
    :class:`GPTResearcherError` if there is none, the guard refused a connection or
    name lookup (:func:`network`) or a native HTTP client was loaded, GPT-Researcher
    failed, its search failed (:func:`search_failures`), the relay refused one of its
    ``calls`` or one failed for good (:func:`failed_calls`), or the report is not text
    or is blank. A report written from an empty context, GPT-Researcher's own
    abstention, is its answer."""
    result = _result(attempt)
    if result is None:
        raise GPTResearcherError(
            f"the GPT-Researcher process gave no result: {_said(attempt)}"
        )
    reached = network(result.get("refused") or [])
    if reached:
        first = reached[0]
        raise GPTResearcherError(
            f"GPT-Researcher tried to reach beyond the model, refused "
            f"{len(reached)} times, first {first['event']} {first['target']}"
        )
    if result.get("native_clients"):
        raise GPTResearcherError(
            f"GPT-Researcher loaded {result['native_clients']}, HTTP clients in native "
            "code, which the guard can't see"
        )
    if result.get("error"):
        raise GPTResearcherError(str(result["error"]))
    searched = search_failures(result.get("searches") or [])
    if searched:
        raise GPTResearcherError(f"GPT-Researcher's search failed: {searched}")
    refused = [call["refused"] for call in calls if call.get("refused") is not None]
    if refused:
        raise GPTResearcherError(
            f"the relay refused {len(refused)} calls: {refused[0]}"
        )
    failed = failed_calls(calls)
    if failed:
        raise GPTResearcherError(
            f"{len(failed)} model calls failed and no later try of theirs succeeded, "
            f"first with status {failed[0]['status']}: {failed[0]['error']}"
        )
    report = result.get("report")
    if not isinstance(report, str) or not report.strip():
        raise GPTResearcherError(f"GPT-Researcher's report is empty: {report!r}")
    return report


def search_failures(searches: list[dict[str, Any]]) -> str | None:
    """Why the searches the process answered, ``searches``, left GPT-Researcher's
    research degraded, ``None`` when they did not: there was none (in local mode its
    planner always searches once, so its retriever never reached the search), one
    failed (the retriever takes the 500 it got for no results), or one took
    ``RETRIEVER_TIMEOUT_SECONDS`` or more (the retriever gave up waiting first)."""
    if not searches:
        return "its first search never reached the search server"
    for search in searches:
        if search.get("error"):
            return f"a search failed: {search['error']}"
        if search.get("seconds", 0) >= RETRIEVER_TIMEOUT_SECONDS:
            return f"a search took {search['seconds']} s, past its retriever's wait"
    return None


def failed_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Of the relay's ``calls``, those that got no 2xx and whose messages no call
    started after them got a 2xx for, each as ``{started, status, error}``: a call its
    client and GPT-Researcher retried until it succeeded is not one, nor one of the
    planner's that its fallbacks, the same messages, answered."""
    return [
        {
            "started": call.get("started"),
            "status": call.get("status"),
            "error": _why(call),
        }
        for call in calls
        if not _succeeded(call)
        and not any(
            _succeeded(later)
            and later.get("started", "") > call.get("started", "")
            and _messages(later) == _messages(call)
            for later in calls
        )
    ]


def _succeeded(call: dict[str, Any]) -> bool:
    status = call.get("status")
    return isinstance(status, int) and SUCCESS <= status < SUCCESS + SUCCESS_RANGE


def _messages(call: dict[str, Any]) -> Any:
    request = call.get("request")
    return request.get("messages") if isinstance(request, dict) else None


def _why(call: dict[str, Any]) -> str:
    """The error a call's reply gives, or the start of its reply."""
    response = call.get("response")
    error = response.get("error") if isinstance(response, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    return repr(response)[:REFUSED_LOGGED_BYTES]


def network(refused: list[dict[str, str]]) -> list[dict[str, str]]:
    """Of what the guard ``refused``, the connections and name lookups, not the
    processes: GPT-Researcher's OpenAI client starts ``uname -p`` for its platform
    headers, which the relay never sends on."""
    return [entry for entry in refused if entry["event"].startswith(NETWORK_EVENTS)]


def read_calls(path: Path) -> list[dict[str, Any]]:
    """The relay's log at ``path``, one call a line, its lines split at newlines alone
    (the JSON may hold a raw U+2028), but a line that is not one, such as that of a call
    whose reply came while the log was read; none without a log."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    return [call for call in map(_parsed, lines) if isinstance(call, dict)]


def usage(calls: list[dict[str, Any]], model: str) -> dict[str, Any]:
    """The usage of the ``calls`` the relay sent on, under ``model``: the ``tokens``
    their replies report, summed, ``None`` when none reports any; the ``usd`` litellm
    prices those tokens at, ``None`` when it can't; and the number of ``calls``. None
    for no call sent on."""
    sent = [call for call in calls if call.get("refused") is None]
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
    except Exception as error:  # noqa: BLE001
        log.info("gpt_researcher_usage_not_priced", model=model, error=one_line(error))
        return None
    return float(sum(costs))


def audit(attempt: Path, calls: list[dict[str, Any]], left: int) -> dict[str, Any]:
    """What GPT-Researcher did, as its process recorded it: the ``agent`` it chose, the
    ``sub_queries`` it planned, the ``searches`` its retriever made, its context's
    characters, whether its context was ``empty`` (then its report is its abstention,
    written without a model call) and what the guard ``refused``; then, as the relay's
    log shows them, the model calls sent on and refused, those that failed for good
    (:func:`failed_calls`), and the ``left`` still under way when the relay stopped
    waiting, whose usage is not counted."""
    result = _result(attempt) or {}
    events = result.get("events") or []
    characters = result.get("context_characters")
    return {
        "agent": result.get("agent"),
        "sub_queries": [e.get("query") for e in events if e.get("event") == PLANNED],
        "searches": result.get("searches") or [],
        "context_characters": characters,
        "empty_context": characters == 0,
        "guard_refused": result.get("refused") or [],
        "model_calls": sum(call.get("refused") is None for call in calls),
        "refused_calls": sum(call.get("refused") is not None for call in calls),
        "failed_calls": failed_calls(calls),
        "calls_left_under_way": left,
    }


def _attempt_folder(logs: Path) -> Path:
    """A new folder in ``logs`` for this attempt's files, numbered one past the highest
    number there, from 1."""
    logs.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.name) for path in logs.iterdir() if path.name.isdecimal()]
    attempt = logs / str(max(numbers, default=0) + 1)
    attempt.mkdir()
    return attempt


def versions() -> dict[str, Any]:
    """The installed gpt-researcher's version and langchain-openai's, the client every
    call goes through."""
    return {
        name: importlib.metadata.version(name)
        for name in (DISTRIBUTION, CLIENT_DISTRIBUTION)
    }
