"""The plain LLM baseline: the endpoint's model asked once, given everything.

Two parts. :func:`call` sends chat messages to the model and knows nothing of tasks;
a rendering turns a task into those messages. :func:`answer` joins them, with the
benchmark's own rendering if ``MESSAGES`` has one, a module beside this one, else
:func:`default_messages`, its documents first cut by :func:`fitted` when the request
would not fit the model's context window, as LongBench and LongBench v2 cut theirs. A
rendering with ``lines`` is sent numbered lines: its task is first split into them, one
document each, and only whole ones are cut, so that each keeps its number. A rendering
with ``never_cut`` never cuts the documents it names, only the others.
"""

import concurrent.futures
import dataclasses
import functools
import importlib.metadata
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import jinja2
import litellm
import structlog
from r3trace.masking import one_line, register_key
from r3trace.runtime.llm import raise_if_cancelled

from demo_evals.core import (
    SERVER_CONNECTIONS,
    Answer,
    Endpoint,
    Task,
    server_json,
    server_models,
)
from demo_evals.methods.llm import multihop_rag

log = structlog.get_logger()

PROMPTS = jinja2.Environment(
    loader=jinja2.PackageLoader("demo_evals.methods.llm", "prompts"),
    undefined=jinja2.StrictUndefined,
)
DEFAULT_USER_MESSAGE = PROMPTS.get_template("default_user.j2")
LOG_PREFIX = "call-"
TOKEN_KINDS = ("prompt", "completion", "total")
REQUEST_SHARE_OF_WINDOW = 0.9
UNKNOWN_WINDOW = "unknown"
VLLM_PROVIDER_PREFIX = "hosted_vllm/"
API_VERSION_PATH = "/v1"
SERVER_TOKENIZER = "server"
LITELLM_TOKENIZER = "litellm"
TOKENIZE_TIMEOUT_SECONDS = 60
TOKENIZE_GROUP_CHARACTERS = 1_000_000
SEPARATOR_PROBE_MESSAGE = "a"
SEPARATOR_PROBES = ("a ", " a", "a\n", "\na", "<|", "|>")
NO_TOKENIZER_STATUSES = frozenset({404, 405})
SERVER_CALL_ERRORS = (httpx.HTTPError, httpx.InvalidURL, ValueError)

type Messages = list[dict[str, str]]


def default_messages(task: Task) -> Messages:
    """A system message of ``task``'s instructions, then a blank line and its question,
    or the question alone when it has no instructions; then a user message of each of
    its documents under its name, in the task's order, a blank line between them."""
    system = "\n\n".join(part for part in (task.instructions, task.question) if part)
    user = DEFAULT_USER_MESSAGE.render(documents=task.documents)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class Rendering(NamedTuple):
    """How a benchmark's tasks become messages: ``messages`` renders a task, after
    ``lines``, if given, splits it into its numbered lines, one document each; a
    document whose name starts with one of ``never_cut`` is never cut."""

    messages: Callable[[Task], Messages]
    lines: Callable[[Task], Task] | None = None
    never_cut: tuple[str, ...] = ()


class RequestTooLongError(ValueError):
    """A request over the model's budget even with every document it may cut cut."""


class Tokenizer(NamedTuple):
    """How :func:`fitted` counts, named ``name`` in its record: ``count`` gives a
    request's tokens, ``encode`` each of some texts' token ids, as each alone is
    tokenized, and ``decode`` ids' text."""

    name: str
    count: Callable[[Messages], int]
    encode: Callable[[list[str]], list[list[int]]]
    decode: Callable[[list[int]], str]


class ServerTokenizerError(RuntimeError):
    """The server's tokenizer failed: no reply, or one without what was asked."""


# Base URL -> whether its server tokenizes: True once it has, False after a 404 or 405.
_tokenizing_servers: dict[str, bool] = {}
_tokenizing_servers_lock = threading.Lock()
# Endpoint -> its separator's text and id, or None for none, once probed.
_separators: dict[Endpoint, tuple[str, int] | None] = {}
_separator_locks: dict[Endpoint, threading.Lock] = {}
_separator_locks_lock = threading.Lock()


DEFAULT_RENDERING = Rendering(default_messages)
MESSAGES: dict[str, Rendering] = {
    "multihop-rag": Rendering(multihop_rag.messages, multihop_rag.lines),
}


def answer(
    task: Task,
    endpoint: Endpoint,
    folder: Path,
    cancel: threading.Event | None = None,
    completion: Callable[..., Any] | None = None,
    benchmark: str | None = None,
) -> Answer:
    """The model's reply to ``task`` as ``benchmark``'s rendering in ``MESSAGES`` makes
    it, or :func:`default_messages` for a benchmark without one, fitted to the model's
    window by :func:`fitted` and sent by :func:`call`; its ``truncation`` is the
    record of the fitting. A rendering with ``lines`` renders and fits the task split
    into its lines, which are cut only whole; one with ``never_cut`` never cuts the
    documents whose names start with one of its prefixes. A request that cannot be
    fitted, or whose server's tokenizer fails, is not sent: the answer is empty, with
    the error, and no truncation."""
    rendering = MESSAGES.get(benchmark, DEFAULT_RENDERING)
    whole = rendering.lines is not None
    if whole:
        task = rendering.lines(task)
    try:
        messages, truncation = fitted(
            task, rendering.messages, endpoint, whole, rendering.never_cut
        )
    except (RequestTooLongError, ServerTokenizerError) as error:
        return Answer(text="", usage={}, error=one_line(error))
    reply = call(messages, endpoint, folder, cancel=cancel, completion=completion)
    return dataclasses.replace(reply, truncation=truncation)


def fitted(
    task: Task,
    render: Callable[[Task], Messages],
    endpoint: Endpoint,
    whole: bool = False,
    never_cut: tuple[str, ...] = (),
) -> tuple[Messages, dict[str, Any]]:
    """``task`` rendered by ``render``, and the record of how it was fitted to the
    model's context window: whether it was cut, the window, the budget, the tokenizer
    that counted, the tokens of the request as sent and, for a request that was cut,
    the documents' tokens before and after, ``None`` for one sent whole, whose
    documents are not tokenized. A request fits when its tokens are at most
    ``REQUEST_SHARE_OF_WINDOW`` of the window, the budget, the rest left for the
    reply; one that does not has its documents cut from the middle, never its other
    text: the documents' budget, what the budget leaves once the task is rendered
    without documents, is kept half from their start and half from their end, by
    tokens, across documents, and, while the request is still over the budget, cut
    again with that budget less what it is over, with no count of a cut that would
    keep every document, as the request was. The documents are tokenized once, each
    as it alone is, and the request is counted after each cut. A document all in the
    cut middle is dropped and the two at its edges shortened, with no marker, or, if
    ``whole``, dropped too, so that every document sent is whole. A document whose
    name starts with one of ``never_cut`` is sent whole, in its place, and counted as
    other text: the cut is of the other documents alone. A request still over the
    budget with every document it may cut cut away, or with none to cut, raises
    :class:`RequestTooLongError`. Tokens are the server's, by
    :func:`server_tokenizer`, for an endpoint with a base URL, and litellm's for the
    model for one without, or whose server has no tokenizer: it answered a tokenizer
    call with a 404 or 405 before it ever tokenized, which is logged once and
    remembered for its base URL, so that it is asked no more. Any other failure of the
    server's tokenizer raises :class:`ServerTokenizerError`, never counting with
    litellm instead. The record's ``tokenizer`` is ``"server"`` or ``"litellm"``.
    With no window known, nothing is cut or counted and the window is recorded as
    ``"unknown"``."""
    window = context_window(endpoint)
    if window is None:
        return render(task), {"truncated": False, "window": UNKNOWN_WINDOW}
    fit = functools.partial(_fitted, task, render, window, whole, never_cut)
    base_url = endpoint.base_url
    if base_url is None or _tokenizing_servers.get(base_url) is False:
        return fit(litellm_tokenizer(endpoint.model))
    try:
        return fit(server_tokenizer(endpoint))
    except ServerTokenizerError:
        if _tokenizing_servers.get(base_url) is not False:
            raise
    return fit(litellm_tokenizer(endpoint.model))


def _fitted(
    task: Task,
    render: Callable[[Task], Messages],
    window: int,
    whole: bool,
    never_cut: tuple[str, ...],
    tokenizer: Tokenizer,
) -> tuple[Messages, dict[str, Any]]:
    """:func:`fitted` for a known ``window``, counted by ``tokenizer``."""
    messages = render(task)
    budget = int(window * REQUEST_SHARE_OF_WINDOW)
    record = {
        "truncated": False,
        "window": window,
        "budget": budget,
        "tokenizer": tokenizer.name,
        "request_tokens": tokenizer.count(messages),
        "document_tokens_before": None,
        "document_tokens_after": None,
    }
    if record["request_tokens"] <= budget:
        return messages, record
    texts = list(task.documents.values())
    tokens = dict(zip(task.documents, tokenizer.encode(texts), strict=True))
    uncut = {
        name: text
        for name, text in task.documents.items()
        if name.startswith(never_cut)
    }
    keep = budget - tokenizer.count(render(dataclasses.replace(task, documents=uncut)))
    over = record["request_tokens"] - budget
    cuttable = sum(len(ids) for name, ids in tokens.items() if name not in uncut)
    # A cut keeping every document is the request as counted, over by as much.
    while keep >= cuttable:
        keep -= over
    while True:
        documents, after = _middle_cut(
            task.documents, tokens, max(keep, 0), tokenizer.decode, whole, never_cut
        )
        messages = render(dataclasses.replace(task, documents=documents))
        sent = tokenizer.count(messages)
        over = sent - budget
        if over <= 0:
            record |= {
                "truncated": True,
                "request_tokens": sent,
                "document_tokens_before": sum(map(len, tokens.values())),
                "document_tokens_after": after,
            }
            return messages, record
        if keep <= 0:
            raise RequestTooLongError(
                "request does not fit the window even with the documents cut: "
                f"{over} tokens over its budget of {budget}"
            )
        keep -= over


def server_tokenizer(endpoint: Endpoint) -> Tokenizer:
    """The tokenizer of the endpoint's server, as vLLM serves it at
    :func:`server_root`: a request's tokens are the ``count`` of ``POST /tokenize`` of
    its messages, with the generation prompt its chat template adds for a reply, as a
    chat completion renders them; texts' ids are by :func:`_server_encoded`; and ids'
    text is the ``prompt`` of ``POST /detokenize``. Every call is by :func:`_ask`."""

    def count(messages: Messages) -> int:
        body = {"messages": messages, "add_generation_prompt": True}
        return _ask(endpoint, "tokenize", body, "count")["count"]

    def decode(tokens: list[int]) -> str:
        return _ask(endpoint, "detokenize", {"tokens": tokens}, "prompt")["prompt"]

    return Tokenizer(
        name=SERVER_TOKENIZER,
        count=count,
        encode=lambda texts: _server_encoded(endpoint, texts),
        decode=decode,
    )


def _server_encoded(endpoint: Endpoint, texts: list[str]) -> list[list[int]]:
    """Each of ``texts``' ids as the endpoint's server tokenizes it alone: for a
    server with a :func:`_separator`, from one call a group of the texts, by
    :func:`_groups` of ``TOKENIZE_GROUP_CHARACTERS``, joined by the separator's text
    and split at its id; or, for a server without one, texts one of which holds its
    text, or a group split into other than one part a text (logged), from one call a
    text. The calls run :func:`_in_parallel`."""
    separator = _separator(endpoint)
    if separator is not None and not any(separator[0] in text for text in texts):
        groups = _groups(texts, TOKENIZE_GROUP_CHARACTERS)
        parts = _in_parallel(
            functools.partial(_split_encoded, endpoint, separator), groups
        )
        if list(map(len, parts)) == list(map(len, groups)):
            return [ids for part in parts for ids in part]
        log.warning("separator_split_failed", base_url=endpoint.base_url)
    return _in_parallel(functools.partial(_encode, endpoint), texts)


def _groups(texts: list[str], characters: int) -> list[list[str]]:
    """``texts`` in order, in groups of at most ``characters`` characters in all, but
    for a text longer than that, alone in its group."""
    groups: list[list[str]] = []
    size = 0
    for text in texts:
        if not groups or size + len(text) > characters:
            groups.append([])
            size = 0
        groups[-1].append(text)
        size += len(text)
    return groups


def _split_encoded(
    endpoint: Endpoint, separator: tuple[str, int], texts: list[str]
) -> list[list[int]]:
    """``texts``' ids from one call, of them joined by ``separator``'s text, split at
    its id."""
    text, token = separator
    return _split(_encode(endpoint, text.join(texts)), token)


def _in_parallel[T, R](function: Callable[[T], R], items: list[T]) -> list[R]:
    """``function`` of each of ``items``, in order, at most ``SERVER_CONNECTIONS`` at
    once; on a failure, the items not yet started are not run."""
    pool = concurrent.futures.ThreadPoolExecutor(SERVER_CONNECTIONS)
    try:
        return list(pool.map(function, items))
    finally:
        pool.shutdown(cancel_futures=True)


def _separator(endpoint: Endpoint) -> tuple[str, int] | None:
    """The endpoint's :func:`_probed_separator`, probed once, by the first to ask,
    while any other asking of the same endpoint waits; ``None`` is kept too, and a
    probe that fails is not, so that the next to ask probes again."""
    with _separator_locks_lock:
        lock = _separator_locks.setdefault(endpoint, threading.Lock())
    with lock:
        if endpoint not in _separators:
            _separators[endpoint] = _probed_separator(endpoint)
        return _separators[endpoint]


def _probed_separator(endpoint: Endpoint) -> tuple[str, int] | None:
    """The text and id of the first token the server's chat template gives a message
    of ``SEPARATOR_PROBE_MESSAGE`` that ``SEPARATOR_PROBES`` joined by its text are
    tokenized around: into each probe's own tokens, as it alone is tokenized, with
    its id between them; or ``None``, logged, if none is, or the server gives no
    ``token_strs``, as vLLM before it did. A special token of a Hugging Face
    tokenizer, as the template's own are, is one: the tokenizer splits its input at
    special tokens before it normalizes, pre-tokenizes or merges anything, so each
    piece between them is tokenized as it is alone, unless the token strips the
    whitespace beside it or matches only whole words, or the tokenizer tokenizes the
    start of its input unlike the rest. The probes, which start and end with letters,
    spaces, line breaks and ``<|`` or ``|>``, show each of those, and a token of
    plain text, which the probes beside it merge with."""
    message = [{"role": "user", "content": SEPARATOR_PROBE_MESSAGE}]
    body = {
        "messages": message,
        "add_generation_prompt": True,
        "return_token_strs": True,
    }
    reply = _ask(endpoint, "tokenize", body, "tokens")
    strings = reply.get("token_strs") or []
    probes = [_encode(endpoint, probe) for probe in SEPARATOR_PROBES]
    for token, text in dict(zip(reply["tokens"], strings, strict=False)).items():
        joined = text.join(["", *SEPARATOR_PROBES, "", ""])
        expected = [token, *(t for probe in probes for t in [*probe, token]), token]
        if text and _encode(endpoint, joined) == expected:
            return text, token
    log.warning("server_tokenizer_has_no_separator", base_url=endpoint.base_url)
    return None


def _split(tokens: list[int], separator: int) -> list[list[int]]:
    """``tokens`` split at each ``separator``, which no part keeps."""
    parts: list[list[int]] = [[]]
    for token in tokens:
        if token == separator:
            parts.append([])
        else:
            parts[-1].append(token)
    return parts


def _encode(endpoint: Endpoint, text: str) -> list[int]:
    """``text``'s ids by the endpoint's server: the ``tokens`` of ``POST /tokenize``
    of it alone, with no special tokens added."""
    body = {"prompt": text, "add_special_tokens": False}
    return _ask(endpoint, "tokenize", body, "tokens")["tokens"]


def _ask(
    endpoint: Endpoint, path: str, body: dict[str, Any], field: str
) -> dict[str, Any]:
    """The reply of the endpoint's server to ``POST /<path>`` of ``body`` at
    :func:`server_root`, sent with the model as the server names it, by
    :func:`served_name`, and the endpoint's key. A call that fails, or whose reply is
    not a JSON object with ``field``, raises :class:`ServerTokenizerError`. A call
    answered marks the server as tokenizing; one answered 404 or 405 before that, as
    having none."""
    register_key(endpoint.api_key)
    url = f"{server_root(endpoint.base_url)}/{path}"
    body = {"model": served_name(endpoint.model), **body}
    try:
        reply = server_json(endpoint, url, body, timeout=TOKENIZE_TIMEOUT_SECONDS)
    except SERVER_CALL_ERRORS as error:
        _note_failure(endpoint.base_url, error)
        raise ServerTokenizerError(f"POST /{path}: {one_line(error)}") from error
    if not isinstance(reply, dict) or field not in reply:
        raise ServerTokenizerError(f"POST /{path}: the reply has no {field!r}")
    _tokenizing_servers[endpoint.base_url] = True
    return reply


def litellm_tokenizer(model: str) -> Tokenizer:
    """litellm's tokenizer for ``model``: the model's own if litellm has it, else
    its stand-in."""
    return Tokenizer(
        name=LITELLM_TOKENIZER,
        count=lambda messages: litellm.token_counter(model=model, messages=messages),
        encode=lambda texts: [litellm.encode(model=model, text=t) for t in texts],
        decode=lambda tokens: litellm.decode(model=model, tokens=tokens),
    )


def _note_failure(base_url: str, error: Exception) -> None:
    """Remembers the server at ``base_url`` as having no tokenizer, and logs it, if
    ``error`` is a 404 or 405 and it has never answered."""
    if not isinstance(error, httpx.HTTPStatusError):
        return
    if error.response.status_code not in NO_TOKENIZER_STATUSES:
        return
    with _tokenizing_servers_lock:
        if base_url in _tokenizing_servers:
            return
        _tokenizing_servers[base_url] = False
    log.warning(
        "server_has_no_tokenizer_counting_with_litellm",
        base_url=base_url,
        error=one_line(error),
    )


def server_root(base_url: str) -> str:
    """The root of the server at ``base_url``: the URL without its ``/v1``."""
    return base_url.rstrip("/").removesuffix(API_VERSION_PATH)


def served_name(model: str) -> str:
    """``model`` as its server names it: without litellm's ``hosted_vllm/`` prefix,
    if it has one, else as given."""
    return model.removeprefix(VLLM_PROVIDER_PREFIX)


def context_window(endpoint: Endpoint) -> int | None:
    """The model's context window in tokens: litellm's ``max_input_tokens`` for it,
    if litellm knows it, else, for an endpoint with a base URL, the ``max_model_len``
    its server reports for the model at ``GET <base_url>/models``, as vLLM does;
    ``None`` if neither is known."""
    try:
        window = litellm.get_model_info(endpoint.model)["max_input_tokens"]
    except Exception as error:  # noqa: BLE001
        log.info("window_not_in_litellm", model=endpoint.model, error=one_line(error))
        window = None
    if window is not None or endpoint.base_url is None:
        return window
    served = server_models(endpoint)
    models = served.get("data", []) if isinstance(served, dict) else []
    name = served_name(endpoint.model)
    return next((m.get("max_model_len") for m in models if m.get("id") == name), None)


def _middle_cut(
    documents: dict[str, str],
    tokens: dict[str, list[int]],
    keep: int,
    decode: Callable[[list[int]], str],
    whole: bool,
    never_cut: tuple[str, ...],
) -> tuple[dict[str, str], int]:
    """``documents``, whose ``tokens`` these are, those whose names start with one of
    ``never_cut`` kept whole and the others with all but ``keep`` of their tokens cut
    from the middle: the first ``keep // 2`` kept from their start and the rest from
    their end, each part's text by ``decode``; and the tokens kept, of both. A
    document left with none is dropped, as is one left with only some if ``whole``;
    one left whole keeps its text."""
    total = sum(
        len(ids) for name, ids in tokens.items() if not name.startswith(never_cut)
    )
    head_end = keep // 2
    tail_start = total - (keep - head_end)
    kept, kept_tokens, start = {}, 0, 0
    for name, text in documents.items():
        ids = tokens[name]
        if name.startswith(never_cut):
            kept[name] = text
            kept_tokens += len(ids)
            continue
        head = ids[: max(head_end - start, 0)]
        tail = ids[max(tail_start - start, 0) :]
        start += len(ids)
        if len(head) + len(tail) >= len(ids):
            kept[name] = text
            kept_tokens += len(ids)
        elif (head or tail) and not whole:
            kept[name] = "".join(decode(end) for end in (head, tail) if end)
            kept_tokens += len(head) + len(tail)
    return kept, kept_tokens


def call(
    messages: Messages,
    endpoint: Endpoint,
    folder: Path,
    cancel: threading.Event | None = None,
    completion: Callable[..., Any] | None = None,
) -> Answer:
    """The endpoint's model's reply to ``messages``, sent as they are with nothing but
    the endpoint's model, base URL and key, and its seed and ``max_tokens`` if it has
    them, so the server's sampling defaults apply, and ``num_retries=0``, so each call
    is one try
    and ``run`` alone retries a failed task. Each call writes ``call-<n>.json`` to
    ``folder``, numbered from 1 so a retry keeps the earlier attempts: the request
    without its key, the response and the usage. A failed call gives an empty answer
    with the error; a call is not sent once ``cancel`` is set. ``completion`` replaces
    ``litellm.completion``."""
    request = {
        "model": endpoint.model,
        "messages": messages,
        "api_base": endpoint.base_url,
        "num_retries": 0,
    }
    if endpoint.seed is not None:
        request["seed"] = endpoint.seed
    if endpoint.max_tokens is not None:
        request["max_tokens"] = endpoint.max_tokens
    register_key(endpoint.api_key)
    response, text, error = None, "", None
    try:
        raise_if_cancelled(cancel)
        send = completion or litellm.completion
        response = send(**request, api_key=endpoint.api_key)
        text = response.choices[0].message.content or ""
    except Exception as failure:  # noqa: BLE001
        error = one_line(failure)
    usage = {} if response is None else {endpoint.model: response_usage(response)}
    attempt = len(list(folder.glob(f"{LOG_PREFIX}*.json"))) + 1
    record = {
        "request": request,
        "response": None if response is None else response.model_dump(),
        "usage": usage,
        "error": error,
    }
    (folder / f"{LOG_PREFIX}{attempt}.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return Answer(text=text, usage=usage, error=error)


def response_usage(response: Any) -> dict[str, Any]:
    """The ``tokens`` ``response`` reports, ``None`` when it reports none, and its
    ``usd`` as litellm's cost function priced it, ``None`` when litellm could not or
    the response carries no price."""
    usage = getattr(response, "usage", None)
    tokens = None
    if usage is not None:
        tokens = {
            kind: getattr(usage, f"{kind}_tokens", 0) or 0 for kind in TOKEN_KINDS
        }
    costs = getattr(response, "_hidden_params", None) or {}
    return {"tokens": tokens, "usd": costs.get("response_cost")}


def versions() -> dict[str, Any]:
    """The installed litellm's version, the client every call goes through."""
    return {"litellm": importlib.metadata.version("litellm")}
