"""OpenHands (All Hands AI, https://github.com/OpenHands/software-agent-sdk, its
Software Agent SDK, ``openhands-sdk`` and ``openhands-tools`` 1.66.0, MIT) run once per
task as its CLI makes its agent, ``get_default_agent(llm, cli_mode=True)``: its
terminal, file editor and task tracker, its built-in finish tool and its default
condenser, without the browser, in a local conversation on a folder of the task's
documents, sent the benchmark's prompt and run until it ends. A benchmark's module in
``FORMS``, beside this one, gives the documents (``documents(task)``) and the prompt
(``prompt(task)``); it is connected only to those (``BENCHMARKS``), every variant of
each, and run refuses any other.

Everything is as OpenHands ships it but the model, the task and the environment:
native tool calling, its 500 iterations a run, stuck detection, its condenser (past 80
events, the first 4 kept), its 5 retries of a failed call and its 300 s for each try,
and what it sends with each call. That is: no sampling parameter, which it sends only
when set; its cap of a reply's tokens, 16,384, or the model's own limit in litellm's
model map when lower; its reasoning effort, ``high``, only for a model litellm lists
``reasoning_effort`` for, which the SDK takes only from a model of litellm's OpenAI
catalog or of the GPT-5 line (its ``get_features``): so for ``gpt-6-luna``, not for
``gpt-4.1-mini``, and never for a model a vLLM serves, such as Gemma; its prompt-cache
key, the conversation's id; and its API, OpenAI's Responses API for a model litellm's
map lists it for (GPT-4.1 and later) and for one litellm itself sends there (a chat
completion with tools and reasoning to the GPT-5.4 line and later, ``gpt-6-luna`` among
them), with ``store`` off and the reasoning's encrypted content kept, else chat
completions, as for a model a vLLM serves. A run's seed and ``--max-tokens`` go on every
call, as OpenHands' ``seed`` and ``max_output_tokens``; the Responses API takes no seed,
so a run with one fails there.

OpenHands needs fastmcp 4, which the repo's dr-agent pins at 2.11.3, so it is installed
in an environment of its own, ``envs/openhands`` (``uv sync --project envs/openhands``),
and this module never imports it: each task's OpenHands runs in a process of its own
(``child.py``) with that environment's Python, and a task fails, starting nothing, when
it is missing (:func:`interpreter`).

The agent runs without a sandbox: its commands run as the user, on
this host, with its network and files. What it is given is the task's alone: a fresh
folder under ``SHARED_ROOT``, removed after the task, holds its working folder,
``work/``, with nothing but the task's documents, each a ``.txt`` file
(:func:`file_names`), and beside it its home, empty, so that no user-level OpenHands
setting changes it, and its temporary and tmux folders; and its environment is a few of
this process's variables (``SYSTEM_VARIABLES``) and its settings (:func:`settings`), so
none of the run's keys, ``.env`` variables or proxies reach it. litellm, in its process,
reads the model map it ships with rather than fetch GitHub's on import, as dr-tulu's
process does: OpenHands' cap of tokens and choice of API come from it. Nothing the agent
does is refused; its ``audit`` records it (:func:`audit`). Once the process has ended,
whatever it started that is still running is killed (:func:`stop_leftovers`): OpenHands
runs its terminals in tmux when the host has it, and tmux's server leaves the process's
group.

Its model calls go, from a loopback port the process forwards to it, to a relay in this
process on a Unix socket in that folder (:class:`Relay`). Any user on the host can reach
that port, so each call carries a secret of the task's (``SECRET_HEADER``), without
which the relay refuses it. The relay sends on to the endpoint only what OpenHands sends
(:func:`refusal`): chat completions or Responses API requests for its model, with
exactly the run's seed, OpenHands' own cap of tokens or the run's, OpenHands' own
reasoning effort if any, and no field OpenHands does not send, sampling parameters among
them, adding the endpoint's key and none of the process's headers, and logs every
request with its reply. It waits for each call what litellm gives the repo's other
methods' calls (:func:`call_timeout`), and answers one that takes longer with a 504;
OpenHands' own 300 s for each try is shorter, so it gives up first and tries again, and
the call it gave up on is logged and counted when its reply comes. The process runs as
long as OpenHands does: only a cancel stops it, killing it. The calls it left under way
are waited for, up to ``DRAIN_SECONDS``, so that their usage counts, but not on a
cancel; those still under way are counted in the audit.

The answer is OpenHands' final response, its finish tool's message or its last message
without a tool call, free text. It is an error when the relay refused a call, when the
run failed (a call that failed after OpenHands' retries), or when the conversation ended
other than finished (stuck, or in error, as when its iterations ran out) or without a
final response. Its usage is that of every call the relay sent on, chat completions' and
the Responses API's, as the server reported it, priced by litellm when it can.

Each attempt's files go to ``openhands/<n>/`` in the task folder, numbered one past the
highest there so a retry keeps the earlier ones: ``command.json`` (the process's command
line, its environment, what the relay holds its calls to, its request but the secret,
and each document's file and size in characters), ``calls.jsonl`` (the relay's log), the
process's ``stdout.txt`` and ``stderr.txt``, and its ``out/``, its working folder:
``result.json`` and ``conversation/``, the conversation as OpenHands saves it (its
state, every event, its task list and the commands' whole outputs), the trajectory the
audit reads. The secret is redacted from them once the process has ended.
"""

import collections
import contextlib
import dataclasses
import datetime
import functools
import hashlib
import hmac
import http.server
import importlib.metadata
import json
import os
import re
import secrets
import shutil
import signal
import socketserver
import ssl
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import litellm
import structlog
from r3trace.masking import one_line, register_key

from demo_evals.config import REPO
from demo_evals.core import HASH_CHARS, Answer, Endpoint, Task, safe_name
from demo_evals.methods.openhands import multihop_rag

log = structlog.get_logger()

FORMS = {"multihop-rag": multihop_rag}
BENCHMARKS = tuple(FORMS)
DISTRIBUTIONS = ("openhands-sdk", "openhands-tools", "litellm")
ENVIRONMENT = REPO / "envs" / "openhands"
PYTHON = ENVIRONMENT / ".venv" / "bin" / "python"
SITE_PACKAGES = ".venv/lib/python*/site-packages"
SYNC = "uv sync --project envs/openhands"
RUNNER = Path(__file__).with_name("child.py")
OPENAI = "openai"
OPENAI_KEY_VARIABLE = "OPENAI_API_KEY"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
API_PATH = "/v1"
CHAT, RESPONSES = "/chat/completions", "/responses"
# Every field OpenHands 1.66.0 sends on each API, as tested on 2026-12-07.
FIELDS = {
    CHAT: frozenset(
        {
            "model",
            "messages",
            "tools",
            "tool_choice",
            "seed",
            "max_completion_tokens",
            "reasoning_effort",
            "prompt_cache_key",
        }
    ),
    RESPONSES: frozenset(
        {
            "model",
            "input",
            "instructions",
            "tools",
            "tool_choice",
            "include",
            "store",
            "max_output_tokens",
            "reasoning",
            "prompt_cache_key",
        }
    ),
}
CONTENT = {CHAT: "messages", RESPONSES: "input"}
CONTENT_FIELDS = frozenset({"messages", "input", "instructions", "tools"})
MAX_TOKENS_FIELDS = {CHAT: "max_completion_tokens", RESPONSES: "max_output_tokens"}
# OpenHands' LLM.reasoning_effort, sent for a model litellm marks as a reasoning model.
SHIPPED_EFFORT = "high"
REASONING = {
    CHAT: ("reasoning_effort", SHIPPED_EFFORT),
    RESPONSES: ("reasoning", {"effort": SHIPPED_EFFORT}),
}
# OpenHands' DEFAULT_MAX_OUTPUT_TOKENS_CAP; it sends the model's own limit when lower.
SHIPPED_MAX_OUTPUT_TOKENS = 16_384
JSON = "application/json"
BAD_REQUEST_STATUS = 400
REFUSED_STATUS = 403
UNREACHED_STATUS = 502
TIMED_OUT_STATUS = 504
# A timeout once the request reached the endpoint.
TIMED_OUT = (httpx.ReadTimeout, httpx.WriteTimeout)
# litellm's request_timeout when nothing sets it, and what its completion() takes then.
LITELLM_UNSET_TIMEOUT_SECONDS = 6000.0
LITELLM_COMPLETION_TIMEOUT_SECONDS = 600.0
DRAIN_SECONDS = 60
SECRET_HEADER = "X-Relay-Secret"
SECRET_BYTES = 32
MARKER_BYTES = 16
REDACTED = "<redacted relay secret>"
REFUSED_LOGGED_BYTES = 10_000
SECONDS_DIGITS = 3
POLL_SECONDS = 1.0
LOG_FOLDER = "openhands"
COMMAND, CALLS, STDOUT, STDERR = (
    "command.json",
    "calls.jsonl",
    "stdout.txt",
    "stderr.txt",
)
OUT, RESULT, CONVERSATION = "out", "result.json", "conversation"
EVENT_FILES = "*/events/event-*.json"
REQUEST, SOCKET = "request.json", "model.sock"
WORK, HOME, TMP, TMUX = "work", "home", "tmp", "tmux"
DOCUMENT_SUFFIX = ".txt"
# Short and fixed: a Unix socket's path is at most 104 bytes (macOS); TMPDIR may be long.
SHARED_ROOT = "/tmp"
SHARED_PREFIX = "openhands-"
SYSTEM_VARIABLES = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")
MARKER_VARIABLE = "DEMO_EVALS_OPENHANDS_TASK"
PROCESSES = Path("/proc")
TMUX_COMMAND = "tmux"
TMUX_SOCKETS = "tmux-*/*"
STOP_ROUNDS = 3
STDERR_LINES = 3
STDERR_TAIL_BYTES = 8_192
# Each kind of token as chat completions and the Responses API report it.
TOKEN_FIELDS = {
    "prompt": ("prompt_tokens", "input_tokens"),
    "completion": ("completion_tokens", "output_tokens"),
    "total": ("total_tokens",),
}
FINISHED = "finished"
AGENT = "agent"
ACTION, MESSAGE = "ActionEvent", "MessageEvent"
CONDENSATION, CONVERSATION_ERROR, AGENT_ERROR = (
    "Condensation",
    "ConversationErrorEvent",
    "AgentErrorEvent",
)
TERMINAL, FILE_EDITOR = "terminal", "file_editor"
PATH_SEPARATORS = re.compile(r"""[\s'"`;|&<>()=:,]+""")
# A web address, network use, which the path words would split into a //host path.
WEB_ADDRESS = re.compile(r"\b(?:https?|ftp)://\S*", re.IGNORECASE)
STANDARD_STREAMS = ("/dev/null", "/dev/stdin", "/dev/stdout", "/dev/stderr")
NETWORK = re.compile(
    r"\b(?:curl|wget|ssh|scp|rsync|telnet|ftp|nc|netcat|socat)\b|https?://"
    r"|\b(?:urllib|httpx|aiohttp|http\.client|requests|socket)\b"
    r"|\bpip3?\s+install|\buv\s+(?:pip\s+install|add)\b"
    r"|\bgit\s+(?:clone|fetch|pull|push)\b",
    re.IGNORECASE,
)
CANCELLED = "cancelled: the run was interrupted"


# A reply the relay sends the process: its status, content type, body and other headers.
Reply = tuple[int, str, bytes, dict[str, str]]


class OpenHandsError(RuntimeError):
    """OpenHands did not give an answer."""


def answer(
    task: Task,
    endpoint: Endpoint,
    folder: Path,
    cancel: threading.Event | None = None,
    benchmark: str | None = None,
) -> Answer:
    """OpenHands' answer to ``task``, given the documents and prompt ``benchmark``'s
    module in ``FORMS`` gives it, run in a process of its own with its files in a new
    attempt folder under ``folder/openhands/``. An answer is an error, with no text,
    when the endpoint has no base URL and its model is not OpenAI's or the OpenHands
    environment is missing (no process is started), when the run is cancelled, when the
    process exits non-zero or gives no result, when the relay refused a call, when the
    run failed, when the conversation ended other than finished or without a final
    response, or when anything else fails (:func:`_reply`). Its usage is that of every
    call the relay sent on, whatever happened, and its audit what the saved conversation
    and the relay's log show it did (:func:`audit`)."""
    register_key(endpoint.api_key)
    attempt = relay = work = None
    killed: list[int] = []
    try:
        called = resolved(endpoint)
        register_key(called.api_key)
        python = interpreter()
        if cancel is not None and cancel.is_set():
            raise OpenHandsError(CANCELLED)
        form = FORMS[benchmark]
        secret, marker = (
            secrets.token_urlsafe(SECRET_BYTES),
            secrets.token_hex(MARKER_BYTES),
        )
        root = Path(tempfile.mkdtemp(prefix=SHARED_PREFIX, dir=SHARED_ROOT))
        work = root / WORK
        try:
            # Absolute: the process runs in a folder of its own, not in this one's.
            attempt = _attempt_folder(folder.absolute() / LOG_FOLDER)
            timeout = call_timeout()
            with _relay(
                root / SOCKET, called, attempt / CALLS, secret, timeout, cancel
            ) as relay:
                _ask(python, form, task, called, attempt, root, secret, marker, cancel)
        finally:
            killed = stop_leftovers(marker, root / TMUX)
            shutil.rmtree(root, onexc=_not_removed)
            if attempt is not None:
                redact(attempt, secret)
        text, error = _reply(attempt, read_calls(attempt / CALLS)), None
    except OpenHandsError as failure:
        text, error = "", one_line(failure)
    except Exception as failure:
        log.exception("openhands_failed", task=task.id)
        text, error = "", one_line(failure)
    calls = [] if attempt is None else read_calls(attempt / CALLS)
    left = 0 if relay is None else relay.left
    return Answer(
        text=text,
        usage=usage(calls, endpoint.model),
        error=error,
        audit=None if attempt is None else audit(attempt, calls, left, work, killed),
    )


def interpreter() -> Path:
    """The OpenHands environment's Python; refused, saying how to make it, when it is
    missing."""
    if not PYTHON.is_file():
        raise OpenHandsError(
            f"the OpenHands environment is missing ({PYTHON}): run `{SYNC}`"
        )
    return PYTHON


def resolved(endpoint: Endpoint) -> Endpoint:
    """``endpoint`` as OpenHands calls it: a model of litellm's ``openai`` provider
    without a base URL with OpenAI's, and then, without a key, ``OPENAI_API_KEY``'s
    value, as litellm does; any other model as it is, but refused without a base URL,
    since it would be sent to OpenAI. With a base URL, litellm is not asked its
    provider."""
    if endpoint.base_url is not None:
        return endpoint
    provider = _litellm_name(endpoint.model)[1]
    if provider != OPENAI:
        raise OpenHandsError(
            f"{endpoint.model} needs a base URL: openhands sends a model without one "
            f"to OpenAI, and its provider is {provider or 'not one litellm knows'}"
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
    """The seconds the relay gives each model call, as the other methods' relays do:
    what litellm gives a chat completion that names no timeout, as every call of the
    other methods (llm, r3trace) and of the judge is: its ``request_timeout`` once set
    (via ``REQUEST_TIMEOUT``, e.g. 3600 for long runs), else 600."""
    configured = float(litellm.request_timeout)
    explicit = getattr(litellm, "request_timeout_explicitly_set", False)
    if explicit or configured != LITELLM_UNSET_TIMEOUT_SECONDS:
        return configured
    return LITELLM_COMPLETION_TIMEOUT_SECONDS


def llm_settings(endpoint: Endpoint) -> dict[str, int]:
    """What OpenHands' model is given besides the model, base URL and key: the run's
    seed and cap of a reply's tokens, as its ``seed`` and ``max_output_tokens``, those
    the endpoint has."""
    given = {"seed": endpoint.seed, "max_output_tokens": endpoint.max_tokens}
    return {name: value for name, value in given.items() if value is not None}


def settings(root: Path, marker: str) -> dict[str, str]:
    """The variables the process is given besides ``SYSTEM_VARIABLES``: its home,
    temporary folder and tmux sockets' folder, in the task's folder ``root``, the home
    empty, so that no user-level OpenHands setting (``~/.openhands``, ``~/.agents``)
    changes it; litellm's own model map, which it would fetch from GitHub on import; and
    the task's ``marker``, which every process it starts inherits, so that none is left
    running."""
    return {
        "HOME": str(root / HOME),
        "TMPDIR": str(root / TMP),
        "TMUX_TMPDIR": str(root / TMUX),
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        MARKER_VARIABLE: marker,
    }


def environment(given: dict[str, str]) -> dict[str, str]:
    """The process's environment: this process's ``SYSTEM_VARIABLES`` it has, and the
    settings ``given``."""
    kept = {name: os.environ[name] for name in SYSTEM_VARIABLES if name in os.environ}
    return kept | given


def expected_fields(endpoint: Endpoint) -> dict[str, Any]:
    """What the relay holds each call to, of what the run decides: the model as its
    server names it, the seed, ``None`` for none, and the cap of a reply's tokens,
    ``None`` for OpenHands' own."""
    return {
        "model": served_name(endpoint.model),
        "seed": endpoint.seed,
        "max_tokens": endpoint.max_tokens,
    }


def refusal(path: str, body: Any, expected: dict[str, Any]) -> str | None:
    """Why the relay refuses a POST of ``body``, parsed, to ``path``, or ``None`` if it
    sends it on: a JSON object posted to ``/v1/chat/completions`` with messages or to
    ``/v1/responses`` with input, with no field OpenHands does not send there
    (``FIELDS``), so no sampling parameter, the ``expected`` model, exactly the expected
    seed (the Responses API takes none, so only for a run without one), a cap of the
    reply's tokens :func:`allowed_max_tokens` lets through, and no reasoning effort but
    OpenHands' own (``REASONING``)."""
    api = path.removeprefix(API_PATH) if path.startswith(API_PATH) else None
    if api not in FIELDS:
        relayed = ", ".join(f"{API_PATH}{name}" for name in FIELDS)
        return f"only {relayed} are relayed, not {path}"
    if not isinstance(body, dict) or CONTENT[api] not in body:
        return f"the request is not a JSON object with {CONTENT[api]}, each key once"
    other = sorted(set(body) - FIELDS[api])
    if other:
        return f"the request has fields OpenHands does not send: {other}"
    if body.get("model") != expected["model"]:
        return f"the request's model {body.get('model')!r} is not {expected['model']!r}"
    if api == RESPONSES and expected["seed"] is not None:
        return "the Responses API takes no seed and the run has one: run it without one"
    if body.get("seed") != expected["seed"]:
        return f"the request's seed {body.get('seed')!r} is not {expected['seed']!r}"
    asked = body.get(MAX_TOKENS_FIELDS[api])
    if not allowed_max_tokens(asked, expected["max_tokens"]):
        return f"the request's {MAX_TOKENS_FIELDS[api]} {asked!r} is not one it may ask"
    name, shipped = REASONING[api]
    if body.get(name, shipped) != shipped:
        return f"the request's {name} {body[name]!r} is not OpenHands' own, {shipped!r}"
    return None


def allowed_max_tokens(asked: Any, run_cap: int | None) -> bool:
    """Whether ``asked`` is a cap of the reply's tokens the relay lets through: the
    run's, ``run_cap``, exactly, when it has one; else none, or OpenHands' own, at most
    ``SHIPPED_MAX_OUTPUT_TOKENS``."""
    if run_cap is not None:
        return type(asked) is int and asked == run_cap
    return asked is None or (
        type(asked) is int and 1 <= asked <= SHIPPED_MAX_OUTPUT_TOKENS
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


class Relay(socketserver.ThreadingUnixStreamServer):
    """The way to the model of a task's process: an HTTP server on the Unix socket
    ``path`` that sends each request that carries ``secret`` and :func:`refusal` lets
    through, as it parsed it, to ``endpoint`` with its key, waiting up to ``timeout``
    seconds for its reply, and appends every request with its reply, or why it was
    refused, to the calls log ``log_path``; of a refused request, only its first
    ``REFUSED_LOGGED_BYTES``."""

    daemon_threads = True

    def __init__(
        self,
        path: Path,
        endpoint: Endpoint,
        log_path: Path,
        secret: str,
        timeout: float,
    ):
        super().__init__(str(path), RelayHandler)
        self.secret = secret
        self.base_url = endpoint.base_url.rstrip("/")
        self.expected = expected_fields(endpoint)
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

    def relay(self, path: str, data: bytes, secret: str | None) -> Reply:
        """The :data:`Reply` to a POST of ``data`` to ``path`` whose ``SECRET_HEADER``
        is ``secret``, ``None`` for none, logged with it."""
        started = datetime.datetime.now(datetime.UTC).isoformat()
        start = time.monotonic()
        body = _request(data)
        refused = (
            self._unproven(secret)
            or refusal(path, body, self.expected)
            or self._admit()
        )
        if refused is not None:
            log.warning("openhands_request_refused", why=refused)
            reply = _error(REFUSED_STATUS, f"refused: {refused}")
            logged = _parsed(data[:REFUSED_LOGGED_BYTES])
            self._log(started, start, path, logged, refused, reply)
            return reply
        try:
            reply = self._forward(path, json.dumps(body).encode())
            self._log(started, start, path, body, None, reply)
        finally:
            with self.lock:
                self.under_way -= 1
                self.lock.notify_all()
        return reply

    def _unproven(self, secret: str | None) -> str | None:
        """Why a request whose ``SECRET_HEADER`` is ``secret`` is refused, or ``None``
        when it is the task's: the loopback port that leads here is the host's."""
        if secret is not None and hmac.compare_digest(
            secret.encode(), self.secret.encode()
        ):
            return None
        return f"the request lacks the task's {SECRET_HEADER}"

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
        record = {
            "started": started,
            "seconds": round(time.monotonic() - start, SECONDS_DIGITS),
            "path": path,
            "request": request,
            "refused": refused,
            "status": reply[0],
            "response": _parsed(reply[2]),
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

    def _forward(self, path: str, data: bytes) -> Reply:
        """The endpoint's reply to ``data``, sent to its base URL then ``path`` without
        ``/v1``, or, when it fails, a 502, or a 504 when its reply or upload ran over
        the relay's timeout; OpenHands retries each as any failed call."""
        url = f"{self.base_url}{path.removeprefix(API_PATH)}"
        try:
            response = _upstream_client().post(
                url, content=data, headers=self.headers, timeout=self.timeout
            )
        except TIMED_OUT as failure:
            why = f"timed out after {self.timeout} s: {one_line(failure)}"
            return _error(TIMED_OUT_STATUS, f"the endpoint {why}")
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
            return self.server.relay(self.path, data, self.headers.get(SECRET_HEADER))
        except OSError as failure:
            log.warning("openhands_relay_failed", error=one_line(failure))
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


def _error(status: int, message: str) -> Reply:
    body = json.dumps({"error": {"message": message}}).encode()
    return status, JSON, body, {}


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
    secret: str,
    timeout: float,
    cancel: threading.Event | None,
) -> Iterator[Relay]:
    """A :class:`Relay` for the requests that carry ``secret``, each call waiting up to
    ``timeout`` seconds, serving while the block runs; after it, the calls still under
    way are waited for, up to ``DRAIN_SECONDS``, or not at all once ``cancel`` is set,
    so that their replies are logged, and those still under way kept in its ``left``."""
    server = Relay(path, endpoint, log_path, secret, timeout)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        cancelled = cancel is not None and cancel.is_set()
        server.left = server.drain(0 if cancelled else DRAIN_SECONDS)
        if server.left:
            log.warning("openhands_calls_left_under_way", calls=server.left)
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


def write_texts(documents: dict[str, str], folder: Path) -> dict[str, int]:
    """Writes each of ``documents``, ``{name: text}``, to ``folder`` as the text file
    :func:`file_names` names, its text exactly; each file with its text's characters."""
    files = file_names(documents)
    for name, text in documents.items():
        (folder / files[name]).write_text(text, encoding="utf-8", newline="")
    return {files[name]: len(text) for name, text in documents.items()}


def _ask(
    python: Path,
    form: ModuleType,
    task: Task,
    endpoint: Endpoint,
    attempt: Path,
    root: Path,
    secret: str,
    marker: str,
    cancel: threading.Event | None,
) -> None:
    """Runs OpenHands on ``task`` as ``form`` gives it, in the task's folder ``root``:
    its documents in ``root/work/`` (:func:`write_texts`), its home, temporary and tmux
    folders beside it, in a process of its own with ``python``, marked with ``marker``,
    whose model calls, each carrying ``secret``, go to a relay to ``endpoint`` at a
    socket in ``root``, its request there, and its command line, environment, request
    but the secret and documents' sizes in ``attempt``; raises :class:`OpenHandsError`
    if it exits non-zero."""
    work, out = root / WORK, attempt / OUT
    for made in (work, root / HOME, root / TMP, root / TMUX, out):
        made.mkdir()
    sizes = write_texts(form.documents(task), work)
    request = {
        "model": served_name(endpoint.model),
        "llm": llm_settings(endpoint),
        "api_path": API_PATH,
        "socket": str(root / SOCKET),
        "workspace": str(work),
        "persistence": str(out / CONVERSATION),
        "prompt": form.prompt(task),
        "out": str(out),
    }
    given = settings(root, marker)
    argv = [str(python), "-I", "-X", "utf8", str(RUNNER), str(root / REQUEST)]
    record = {
        "argv": argv,
        "cwd": str(out),
        "environment": {"set": given, "kept": sorted(environment({}))},
        "upstream": endpoint.base_url,
        "relay_expects": expected_fields(endpoint),
        "request": request,
        "documents": sizes,
    }
    _write_json(attempt / COMMAND, record)
    _write_json(root / REQUEST, {**request, "headers": {SECRET_HEADER: secret}})
    status = _run(argv, attempt, environment(given), cancel)
    if status != 0:
        raise OpenHandsError(
            f"the OpenHands process exited with status {status}: {_said(attempt)}"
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
    """``process``'s exit status, however long it runs, its process group killed once
    it ends, so that no shell it started outlives it on a host without ``/proc``; once
    ``cancel`` is set, the group is killed and :class:`OpenHandsError` raised."""
    while not (cancel and cancel.is_set()):
        with contextlib.suppress(subprocess.TimeoutExpired):
            status = process.wait(timeout=POLL_SECONDS)
            _kill_group(process.pid)
            return status
    _kill_group(process.pid)
    process.wait()
    raise OpenHandsError(CANCELLED)


def _kill_group(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def stop_leftovers(marker: str, tmux: Path) -> list[int]:
    """Kills what a task's process left running; the ids of the processes killed: each
    process on this host whose environment holds ``MARKER_VARIABLE`` set to ``marker``,
    which every process OpenHands starts inherits, its tmux server, which leaves its
    process group, and its shells with what they started among them (as ``/proc``
    shows them, again until none is left, at most ``STOP_ROUNDS`` times); then each tmux
    server whose socket is in ``tmux``, for a host without ``/proc``."""
    wanted = f"{MARKER_VARIABLE}={marker}".encode()
    killed: set[int] = set()
    for _ in range(STOP_ROUNDS):
        found = [pid for pid in _processes() if wanted in _environment_of(pid)]
        if not found:
            break
        for pid in found:
            _kill(pid)
        killed.update(found)
    for path in tmux.glob(TMUX_SOCKETS):
        _kill_tmux(path)
    return sorted(killed)


def _kill(pid: int) -> None:
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGKILL)


def _kill_tmux(socket_path: Path) -> None:
    """Ends the tmux server listening at ``socket_path``, if it is a socket."""
    if not socket_path.is_socket():
        return
    with contextlib.suppress(OSError):
        subprocess.run(
            [TMUX_COMMAND, "-S", str(socket_path), "kill-server"],
            capture_output=True,
            check=False,
            stdin=subprocess.DEVNULL,
        )


def _processes() -> list[int]:
    return [int(path.name) for path in PROCESSES.glob("[0-9]*")]


def _environment_of(pid: int) -> list[bytes]:
    """The ``NAME=value`` entries of process ``pid``'s environment, none when it can't
    be read (it has ended, or is another user's)."""
    try:
        return (PROCESSES / str(pid) / "environ").read_bytes().split(b"\0")
    except OSError:
        return []


def redact(attempt: Path, secret: str) -> None:
    """Replaces the relay's ``secret`` with ``REDACTED`` in every file under ``attempt``
    (OpenHands saves it with its model's headers in its state): it opens nothing once
    the task's relay has closed, but no log keeps it. A file is rewritten whole or not
    at all."""
    token = secret.encode()
    for path in [path for path in attempt.rglob("*") if path.is_file()]:
        data = path.read_bytes()
        if token in data:
            partial = path.with_name(f"{path.name}.partial")
            partial.write_bytes(data.replace(token, REDACTED.encode()))
            partial.replace(path)


def _not_removed(function: Callable[..., Any], path: str, error: BaseException) -> None:
    log.warning("openhands_folder_not_removed", path=path, error=one_line(error))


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
    """OpenHands' final response in the process's ``result.json``; raises
    :class:`OpenHandsError` if there is none, the relay refused one of its ``calls``,
    its run failed, the conversation ended other than finished (saying its last error,
    if any), or the response is not text or is blank."""
    result = _result(attempt)
    if result is None:
        raise OpenHandsError(f"the OpenHands process gave no result: {_said(attempt)}")
    refused = [call["refused"] for call in calls if call.get("refused") is not None]
    if refused:
        raise OpenHandsError(f"the relay refused {len(refused)} calls: {refused[0]}")
    if result.get("error"):
        raise OpenHandsError(str(result["error"]))
    status = result.get("status")
    if status != FINISHED:
        errors = conversation_errors(_events(attempt))
        last = f": {errors[-1]['code']}: {errors[-1]['detail']}" if errors else ""
        raise OpenHandsError(f"the conversation ended {status}, not {FINISHED}{last}")
    response = result.get("response")
    if not isinstance(response, str) or not response.strip():
        raise OpenHandsError(f"OpenHands gave no final response: {response!r}")
    return response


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
    their replies report, summed, chat completions' and the Responses API's alike
    (``TOKEN_FIELDS``), ``None`` when none reports any; the ``usd`` litellm prices those
    tokens at, ``None`` when it can't; and the number of ``calls``. None for no call
    sent on."""
    sent = [call for call in calls if call.get("refused") is None]
    if not sent:
        return {}
    reported = [
        call["response"]["usage"]
        for call in sent
        if isinstance(call.get("response"), dict)
        and isinstance(call["response"].get("usage"), dict)
    ]
    tokens = None
    if reported:
        tokens = {
            kind: sum(_reported(used, names) for used in reported)
            for kind, names in TOKEN_FIELDS.items()
        }
    return {model: {"tokens": tokens, "usd": _usd(model, tokens), "calls": len(sent)}}


def _reported(used: dict[str, Any], names: tuple[str, ...]) -> int:
    """The tokens ``used`` reports under the first of ``names`` it has, else 0."""
    return next((used[name] for name in names if isinstance(used.get(name), int)), 0)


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


def _events(attempt: Path) -> list[dict[str, Any]]:
    """The conversation's events as OpenHands saved them in ``attempt/out/``, a file
    each, in order; a file that is not a JSON object is skipped."""
    paths = sorted((attempt / OUT / CONVERSATION).glob(EVENT_FILES))
    return [
        event for path in paths if isinstance(event := _parsed(path.read_bytes()), dict)
    ]


def conversation_errors(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The conversation's errors among ``events``, each ``{code, detail}``, as when its
    iterations ran out or a call failed for good."""
    return [
        {"code": event.get("code"), "detail": event.get("detail")}
        for event in events
        if event.get("kind") == CONVERSATION_ERROR
    ]


def audit(
    attempt: Path,
    calls: list[dict[str, Any]],
    left: int,
    work: Path,
    killed: list[int],
) -> dict[str, Any]:
    """What OpenHands did, as its saved conversation shows it: the conversation's
    ``status`` when it ended; its ``steps``, the agent's model replies, each one or more
    tool calls or a message; its condensations; its tool calls by tool; every terminal
    command; the terminal commands that look like network use (``NETWORK``) and the
    terminal commands and file editor calls that name a path outside its working folder
    ``work`` (:func:`outside_paths`), with the count of each; the conversation's errors
    and the agent's (a tool call it could not run); then, as the relay's log shows
    them, what the calls sent on carried (:func:`call_settings`), the model calls sent
    on and refused, and the ``left`` still under way when the relay stopped waiting,
    whose usage is not counted; and the processes it left running, which were
    ``killed``."""
    events = _events(attempt)
    actions = [
        event
        for event in events
        if event.get("kind") == ACTION
        and event.get("source") == AGENT
        and isinstance(event.get("action"), dict)
    ]
    commands = [
        str(event["action"].get("command"))
        for event in actions
        if event.get("tool_name") == TERMINAL
    ]
    found = {
        "network_commands": [
            command for command in commands if NETWORK.search(command)
        ],
        "outside_paths": [
            {
                "tool_name": event.get("tool_name"),
                "command": event["action"].get("command"),
                "paths": paths,
            }
            for event in actions
            if (paths := outside_paths(event.get("tool_name"), event["action"], work))
        ],
    }
    replies = {
        event.get("llm_response_id")
        for event in events
        if event.get("source") == AGENT and event.get("kind") in (ACTION, MESSAGE)
    } - {None}
    return {
        "status": (_result(attempt) or {}).get("status"),
        "steps": len(replies),
        "condensations": sum(event.get("kind") == CONDENSATION for event in events),
        "tool_calls": dict(collections.Counter(e.get("tool_name") for e in actions)),
        "terminal_commands": commands,
        "counts": {name: len(entries) for name, entries in found.items()},
        **found,
        "errors": conversation_errors(events),
        "agent_errors": sum(event.get("kind") == AGENT_ERROR for event in events),
        "call_settings": call_settings(calls),
        "model_calls": sum(call.get("refused") is None for call in calls),
        "refused_calls": sum(call.get("refused") is not None for call in calls),
        "calls_left_under_way": left,
        "leftover_processes_killed": len(killed),
    }


def outside_paths(tool_name: Any, action: dict[str, Any], work: Path) -> list[str]:
    """The paths a tool call names outside ``work``: for the terminal, each word of its
    command that starts with ``/``, ``~`` or ``../``, or is ``..``, but in a web
    address; for the file editor, its ``path``. A relative path is taken from ``work``,
    and ``work`` is that folder as given or with its links resolved; the standard
    streams under ``/dev`` are not counted."""
    if tool_name == TERMINAL:
        named = _path_words(str(action.get("command", "")))
    elif tool_name == FILE_EDITOR and isinstance(action.get("path"), str):
        named = [action["path"]]
    else:
        named = []
    return [path for path in dict.fromkeys(named) if _outside(path, work)]


def _path_words(text: str) -> list[str]:
    words = PATH_SEPARATORS.split(WEB_ADDRESS.sub(" ", text))
    return [word for word in words if _names_a_path(word)]


def _names_a_path(word: str) -> bool:
    """Whether ``word`` is a path to check: it starts with ``~`` or ``../``, is ``..``,
    or starts with ``/`` and is more than slashes (so not a division)."""
    absolute = word.startswith("/") and bool(word.strip("/"))
    return absolute or word == ".." or word.startswith(("~", "../"))


def _outside(path: str, work: Path) -> bool:
    if path.startswith("~"):
        return True
    if path in STANDARD_STREAMS:
        return False
    return not any(
        Path(os.path.normpath(root / path)).is_relative_to(root)
        for root in (work, work.resolve())
    )


def call_settings(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What the calls the relay sent on carried besides their content: each distinct
    path and every field but those of ``CONTENT_FIELDS``, OpenHands' reasoning effort
    and cap of tokens among them, with the number of ``calls`` that carried them, in the
    order they first came."""
    counted = collections.Counter(
        json.dumps(
            {
                "path": call.get("path"),
                **{
                    name: value
                    for name, value in call["request"].items()
                    if name not in CONTENT_FIELDS
                },
            },
            sort_keys=True,
        )
        for call in calls
        if call.get("refused") is None and isinstance(call.get("request"), dict)
    )
    return [{**json.loads(key), "calls": count} for key, count in counted.items()]


def _attempt_folder(logs: Path) -> Path:
    """A new folder in ``logs`` for this attempt's files, numbered one past the highest
    number there, from 1."""
    logs.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.name) for path in logs.iterdir() if path.name.isdecimal()]
    attempt = logs / str(max(numbers, default=0) + 1)
    attempt.mkdir()
    return attempt


def versions() -> dict[str, Any]:
    """The OpenHands environment's openhands-sdk, openhands-tools and litellm, the
    client every call goes through, each ``None`` when it is not installed there."""
    paths = [str(path) for path in ENVIRONMENT.glob(SITE_PACKAGES)]
    found = {
        dist.metadata["Name"]: dist.version
        for dist in importlib.metadata.distributions(path=paths)
    }
    return {name: found.get(name) for name in DISTRIBUTIONS}
