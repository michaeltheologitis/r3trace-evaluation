import hashlib
import re
import ssl
import threading
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

import httpx
import structlog

log = structlog.get_logger()

SERVER_TIMEOUT_SECONDS = 10
SERVER_CONNECTIONS = 4
SERVER_POOL_TIMEOUT_SECONDS = 600
UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
NAME_CHARS = 200
HASH_CHARS = 8


@dataclass(frozen=True)
class Task:
    """One question over ``documents``; ``gold`` is the benchmark's answer as its data
    gives it, and ``metadata`` holds the labels results are broken down by."""

    id: str
    question: str
    instructions: str
    documents: dict[str, str]
    gold: Any
    metadata: dict[str, Any]

    @property
    def prompt(self) -> str:
        """The question, then a blank line and the instructions when there are any."""
        return "\n\n".join(part for part in (self.question, self.instructions) if part)


@dataclass(frozen=True)
class Verdict:
    """A judged answer; ``score`` runs from 0 to 1 for every benchmark. A benchmark that
    scores several ways puts each in ``metrics`` by name, also from 0 to 1."""

    score: float
    model: str | None
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Endpoint:
    """The model a method calls and where; ``seed`` and ``max_tokens``, when given,
    are sent on each of the method's calls. The judge's calls never go through an
    endpoint, so they never carry either."""

    model: str
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    seed: int | None = None
    max_tokens: int | None = None


def server_models(endpoint: Endpoint) -> Any:
    """What the server reports at ``GET <base_url>/models``, or the error it gave;
    ``None`` for an endpoint without a base URL."""
    if endpoint.base_url is None:
        return None
    try:
        return server_json(endpoint, f"{endpoint.base_url.rstrip('/')}/models")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
        log.warning("server_models_unreadable", error=str(error))
        return {"error": f"{type(error).__name__}: {error}"}


def server_json(
    endpoint: Endpoint,
    url: str,
    body: Any = None,
    timeout: float = SERVER_TIMEOUT_SECONDS,
) -> Any:
    """The JSON the endpoint's server replies at ``url`` to a ``GET``, or, with
    ``body``, to a ``POST`` of it as JSON, sent with the endpoint's key as a bearer
    token when it has one, through :func:`server_client`, following redirects; one
    that waits ``SERVER_POOL_TIMEOUT_SECONDS`` for a free connection gives up. A
    request that fails, or is answered with an error status, raises its
    ``httpx.HTTPError``, a URL that is not one its ``httpx.InvalidURL``, and a reply
    that is not JSON its ``ValueError``."""
    headers = (
        {"Authorization": f"Bearer {endpoint.api_key}"} if endpoint.api_key else {}
    )
    reply = server_client(url).request(
        "GET" if body is None else "POST",
        url,
        json=body,
        headers=headers,
        timeout=httpx.Timeout(timeout, pool=SERVER_POOL_TIMEOUT_SECONDS),
    )
    reply.raise_for_status()
    return reply.json()


_server_clients: dict[tuple[str, str], httpx.Client] = {}
_server_clients_lock = threading.Lock()


def server_client(url: str) -> httpx.Client:
    """The one HTTP client for the server at ``url``'s scheme, host and port, made on
    first use and shared by every thread: its requests reuse at most
    ``SERVER_CONNECTIONS`` keep-alive connections, and one that finds them all busy
    waits for one, so no number of tasks in parallel opens more. It trusts the
    system's certificates, as ``urllib`` does."""
    origin = urllib.parse.urlsplit(url)[:2]
    with _server_clients_lock:
        if origin not in _server_clients:
            limits = httpx.Limits(
                max_connections=SERVER_CONNECTIONS,
                max_keepalive_connections=SERVER_CONNECTIONS,
            )
            _server_clients[origin] = httpx.Client(
                limits=limits,
                follow_redirects=True,
                verify=ssl.create_default_context(),
            )
        return _server_clients[origin]


@dataclass(frozen=True)
class Answer:
    """A method's answer to a task; ``text`` is empty and ``error`` says why when the
    method failed. ``usage`` maps each model to its ``tokens`` and ``usd``. ``quotes``
    are the passages the answer rests on, each ``{document, start, end, text,
    document_text}``: the name of a task document, where the passage is in it, the
    method's copy of it, and the document's own words there,
    ``documents[document][start:end]``; ``start``, ``end`` and ``document_text`` are
    ``None`` when it was not found there.
    ``claims`` are the claims the answer makes, each with the quotes it rests on, each
    ``{text, start, end, documents, quotes}``: one of its sentences, list items or
    table rows, ``text[start:end]``, the names of the task documents behind it, and its
    quotes, each one of ``quotes``; for a method that finds them, else ``None``.
    ``relevant_trail`` is the evidence the answer cited, traced back, and
    ``evidence_trail`` the part of it the claims cite, ``from`` ``"claims"``, or all of
    it when no claim names a document, ``from`` ``"trail"``; each is ``{documents,
    quotes}``, the names of its task documents and its quotes in the form of ``quotes``,
    the evidence trail with its ``from``; for a method that keeps them, else ``None``.
    For such a method ``quotes`` are the evidence trail's.
    ``truncation`` is the record of how the documents were cut to fit the model's
    context window, for a method that cuts them, else ``None``. ``audit`` is a method's
    record of what it did, for review after the run, for a method that keeps one, else
    ``None``; it never changes the answer or its score."""

    text: str
    usage: dict[str, dict[str, Any]]
    error: str | None = None
    quotes: list[dict[str, Any]] = field(default_factory=list)
    claims: list[dict[str, Any]] | None = None
    relevant_trail: dict[str, Any] | None = None
    evidence_trail: dict[str, Any] | None = None
    truncation: dict[str, Any] | None = None
    audit: dict[str, Any] | None = None


def safe_name(text: str) -> str:
    """``text`` as a file name: unsafe characters replaced and the result cut to
    ``NAME_CHARS`` characters, all ASCII, and a hash of ``text`` added when either
    changed it (or ``text`` is empty, ``.`` or ``..``), so that two names never meet in
    one folder and a name with a suffix stays well under a file system's 255 bytes."""
    name = UNSAFE.sub("_", text)[:NAME_CHARS]
    if name == text and name.strip("."):
        return name
    return f"{name}-{hashlib.sha256(text.encode()).hexdigest()[:HASH_CHARS]}"
