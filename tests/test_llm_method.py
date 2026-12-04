import concurrent.futures
import dataclasses
import http.server
import importlib.metadata
import json
import os
import re
import threading
import time

import dotenv
import litellm
import pytest
import structlog

from demo_evals import core, judge
from demo_evals.benchmarks.multihop_rag import multihop_rag as multihop_rag_benchmark
from demo_evals.core import Endpoint, Task, server_models
from demo_evals.methods.llm import llm as method
from demo_evals.methods.llm import multihop_rag

SERVER_ID_OFFSET = 1_000
SERVER_BOS = 2
SERVER_BOS_TEXT = "<bos>"
SERVER_LINE_BREAKS = 3
SERVER_LINE_BREAKS_TEXT = "\n\n"
SERVER_TOKEN = re.compile(r"<bos>|\n\n|.", re.DOTALL)
SERVER_PLAIN_TOKEN = re.compile(r"\n\n|.", re.DOTALL)
SERVER_BESIDE_BOS = re.compile(r"\s*<bos>\s*")
SERVER_REPLY_OPENING = "<model>"
CUT_SHORT_BYTES = 11
BAD_PORT_BASE_URL = "http://localhost:abc/v1"
REPLY_DELAY_SECONDS = 0.02
PARALLEL_TASKS = 32
PARALLEL_TASK_LINES = 850
PARALLEL_TASK_WINDOW = 10_000
FEW_LINES = 85
MANY_LINES = 8_500
MANY_LINES_WINDOW = 100_000
CUT_TOKENIZER_CALLS = 5
LINES_TASK_LINES = 300
LINES_TASK_WINDOW = 4_000
GROUP_CHARACTERS = 30
GROUPED_TEXTS = [f"text {n:05d}" for n in range(12)]
TEXT_OVER_A_GROUP = "x" * (GROUP_CHARACTERS + 1)
VLLM_URL_VARIABLE = "DEMO_EVALS_VLLM_URL"
VLLM_KEY_VARIABLE = "DEMO_EVALS_VLLM_API_KEY"
SAMPLING_PARAMETERS = {"temperature", "top_p", "top_k", "seed", "max_tokens", "n"}
REPLY = "Beta is larger."
USAGE = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
TASK = Task(
    id="cities",
    question="Which city is larger?",
    instructions="Answer in one sentence.",
    documents={"Beta": "Beta has 2 million people.", "Alpha": "Alpha has 1 million."},
    gold="GOLD-ANSWER",
    metadata={"label": "GOLD-LABEL"},
)
DOCUMENTS_AS_USER_MESSAGE = """<document name="Beta">
Beta has 2 million people.
</document>

<document name="Alpha">
Alpha has 1 million.
</document>"""
TASK_AS_MESSAGES = [
    {"role": "system", "content": "Answer in one sentence.\n\nWhich city is larger?"},
    {"role": "user", "content": DOCUMENTS_AS_USER_MESSAGE},
]
LONG_TASK = Task(
    id="long",
    question="What happened?",
    instructions="Answer in one sentence.",
    documents={
        name: "".join(f"{name[0]}{number:02d} " for number in range(25))
        for name in ("First", "Second", "Third", "Fourth")
    },
    gold="GOLD-ANSWER",
    metadata={"label": "GOLD-LABEL"},
)
NOVEL = "".join(f"{number:03d} " for number in range(100))
NOVEL_TASK = dataclasses.replace(LONG_TASK, documents={"Novel": NOVEL})
SHORT_DOCUMENTS_TASK = dataclasses.replace(
    LONG_TASK, documents={f"D{n}": f"{n:02d} " * 5 for n in range(12)}
)
SHORT_DOCUMENTS_WINDOW = 400
NEVER_CUT_WINDOW = 400
WINDOW = 240
BUDGET = 216
STANDIN_FITS_WINDOW = 680
LITELLM_KEPT_AT_EACH_END = 51
SERVED = {"object": "list", "data": [{"id": "test-model", "max_model_len": WINDOW}]}
DOCUMENT = re.compile(r'<document name="([^"]*)">\n(.*?)\n</document>', re.DOTALL)
CONVERSATION = [
    {"role": "system", "content": "You answer briefly."},
    {"role": "user", "content": "Is Beta larger?"},
    {"role": "assistant", "content": "Yes."},
    {"role": "user", "content": "By how much?"},
]


class FakeVllm(http.server.ThreadingHTTPServer):
    """A fake vLLM on a free local port, answering as :func:`serve` sets it: nothing
    served, every request a 404, until then. It keeps each request's path and body in
    ``requests`` and the most connections open at once in ``most_open``."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), FakeVllmHandler)
        self.lock = threading.Lock()
        self.served, self.failing, self.status, self.cut_short = None, (), 500, False
        self.specials, self.strips, self.token_strs, self.delay = True, False, True, 0
        self.requests, self.open, self.most_open = [], set(), 0

    def opened(self, connection):
        with self.lock:
            self.open.add(connection)
            self.most_open = max(self.most_open, len(self.open))

    def closed(self, connection):
        with self.lock:
            self.open.discard(connection)

    def answer(self, path, body, authorization):
        """The status and JSON of the reply to ``body`` at ``path``: ``served`` at
        ``/v1/models``, else the fake tokenizer's, by :func:`tokenizer_reply`, but
        the HTTP ``status`` at the paths in ``failing``; a 401 without the key and a
        404 for another model or with nothing served."""
        with self.lock:
            self.requests.append((path, body))
        if authorization != f"Bearer {ENDPOINT.api_key}":
            return 401, {"error": "Unauthorized"}
        if self.served is None:
            return 404, {"error": "Not Found"}
        if path == "/v1/models":
            return 200, self.served
        if path in self.failing:
            return self.status, {"error": "failing"}
        if body["model"] != "test-model":
            return 404, {"error": f"The model {body['model']} does not exist."}
        settings = {"specials": self.specials, "strips": self.strips}
        return 200, tokenizer_reply(path, body, token_strs=self.token_strs, **settings)


class FakeVllmHandler(http.server.BaseHTTPRequestHandler):
    """Answers each request on a connection, kept alive, as :class:`FakeVllm` says,
    after its ``delay`` in seconds, or, with its ``cut_short``, with a reply cut short
    and the connection closed."""

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def setup(self):
        super().setup()
        self.server.opened(self)

    def finish(self):
        super().finish()
        self.server.closed(self)

    def do_GET(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else None
        authorization = self.headers.get("Authorization")
        status, answer = self.server.answer(self.path, body, authorization)
        time.sleep(self.server.delay)
        data = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.server.cut_short:
            data, self.close_connection = data[:CUT_SHORT_BYTES], True
        self.wfile.write(data)

    do_POST = do_GET

    def log_message(self, *args):
        pass


FAKE_VLLM = FakeVllm()
SERVER_ROOT = f"http://127.0.0.1:{FAKE_VLLM.server_port}"
ENDPOINT = Endpoint("hosted_vllm/test-model", f"{SERVER_ROOT}/v1", "test-key")
NO_BASE_URL_ENDPOINT = Endpoint("hosted_vllm/test-model", api_key="test-key")


@pytest.fixture(scope="module", autouse=True)
def fake_vllm():
    threading.Thread(target=FAKE_VLLM.serve_forever, daemon=True).start()
    yield FAKE_VLLM
    FAKE_VLLM.shutdown()
    FAKE_VLLM.server_close()


@pytest.fixture(autouse=True)
def nothing_served(monkeypatch):
    """Unless a test serves something, the fake vLLM at ``ENDPOINT``'s base URL
    serves nothing, every request a 404, so that it reports no models and has no
    tokenizer; no server is known yet to tokenize or not, or has a separator; and
    every server is reached through a client of the test's own, closed after it."""
    monkeypatch.setattr(method, "_tokenizing_servers", {})
    monkeypatch.setattr(method, "_separators", {})
    monkeypatch.setattr(core, "_server_clients", {})
    monkeypatch.setattr(FAKE_VLLM, "requests", [])
    monkeypatch.setattr(FAKE_VLLM, "most_open", 0)
    yield
    for client in core._server_clients.values():
        client.close()


def server_prompt(messages, add_generation_prompt=True):
    """``messages`` as the fake server's chat template renders them: its BOS token,
    then each one's content between its role's tags, then the opening of the
    reply."""
    turns = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
    opening = SERVER_REPLY_OPENING if add_generation_prompt else ""
    return SERVER_BOS_TEXT + turns + opening


def server_tokens(text, specials=True):
    """``text``'s ids as the fake server's tokenizer gives them: ``<bos>`` its
    special token, split at before anything else, two line breaks one token, as a
    merge makes them, and any other character one token; with ``specials`` false,
    as a tokenizer that reads no special token in text, ``<bos>`` five."""
    pattern = SERVER_TOKEN if specials else SERVER_PLAIN_TOKEN
    return [server_id(token) for token in pattern.findall(text)]


def server_id(token):
    if token == SERVER_BOS_TEXT:
        return SERVER_BOS
    if token == SERVER_LINE_BREAKS_TEXT:
        return SERVER_LINE_BREAKS
    return ord(token) + SERVER_ID_OFFSET


def server_text(token):
    if token == SERVER_BOS:
        return SERVER_BOS_TEXT
    if token == SERVER_LINE_BREAKS:
        return SERVER_LINE_BREAKS_TEXT
    return chr(token - SERVER_ID_OFFSET)


def server_count(messages):
    """``messages``' tokens as the fake server counts a chat request."""
    return len(server_tokens(server_prompt(messages)))


def serve(
    monkeypatch,
    served=SERVED,
    failing=(),
    status=500,
    cut_short=False,
    specials=True,
    strips=False,
    token_strs=True,
    delay=0,
):
    """Makes the fake vLLM at ``ENDPOINT``'s base URL report ``served`` at
    ``GET /v1/models`` and answer ``POST /tokenize`` and ``POST /detokenize`` at its
    root as vLLM does, by :func:`server_prompt` and :func:`server_tokens`, but with
    the HTTP ``status`` at the paths in ``failing``, or every reply cut short with
    ``cut_short``, each reply after ``delay`` seconds; its tokenizer reads no special
    token in a prompt with ``specials`` false, and strips the whitespace beside one
    with ``strips``; its replies have no ``token_strs`` with ``token_strs`` false, as
    vLLM's did before it had them. Returns the path and body of each request it gets
    from then on."""
    settings = {"served": served, "failing": failing, "status": status}
    settings |= {"cut_short": cut_short, "specials": specials, "strips": strips}
    settings |= {"token_strs": token_strs, "delay": delay}
    for name, value in settings.items():
        monkeypatch.setattr(FAKE_VLLM, name, value)
    monkeypatch.setattr(FAKE_VLLM, "requests", [])
    return FAKE_VLLM.requests


def tokenizer_reply(path, body, specials=True, strips=False, token_strs=True):
    """The fake vLLM's reply to ``body`` at ``/tokenize`` or ``/detokenize``: with
    ``token_strs`` true, its ``token_strs`` are each token's text when asked, else
    ``None``; with it false, it has none."""
    if path == "/detokenize":
        return {"prompt": "".join(map(server_text, body["tokens"]))}
    if "messages" in body:
        add_generation_prompt = body.get("add_generation_prompt", True)
        tokens = server_tokens(server_prompt(body["messages"], add_generation_prompt))
    else:
        prompt = body["prompt"]
        if strips:
            prompt = SERVER_BESIDE_BOS.sub(SERVER_BOS_TEXT, prompt)
        bos = [SERVER_BOS] if body.get("add_special_tokens", True) else []
        tokens = bos + server_tokens(prompt, specials)
    reply = {"count": len(tokens), "max_model_len": WINDOW, "tokens": tokens}
    if token_strs:
        asked = body.get("return_token_strs")
        reply["token_strs"] = list(map(server_text, tokens)) if asked else None
    return reply


def request_tokens(request):
    """A request's tokens, one a character, as ``tokens_are_characters`` counts them."""
    return sum(len(message["content"]) for message in request["messages"])


def sent_documents(request):
    """The documents of a request's default user message, by name, in order."""
    return dict(DOCUMENT.findall(request["messages"][1]["content"]))


def failing(error):
    def completion(**request):
        raise error

    return completion


def test_the_default_system_message_is_the_instructions_then_the_question():
    system, _ = method.default_messages(TASK)

    assert system == {
        "role": "system",
        "content": "Answer in one sentence.\n\nWhich city is larger?",
    }


def test_the_default_user_message_is_the_documents_in_order_and_no_prompt():
    _, user = method.default_messages(TASK)

    assert user == {"role": "user", "content": DOCUMENTS_AS_USER_MESSAGE}
    assert TASK.question not in user["content"]
    assert TASK.instructions not in user["content"]


def test_without_instructions_the_system_message_is_the_question_alone():
    system, _ = method.default_messages(dataclasses.replace(TASK, instructions=""))

    assert system == {"role": "system", "content": "Which city is larger?"}


def test_answer_sends_the_default_rendering_and_returns_the_reply(model, tmp_path):
    completion = model(REPLY)

    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=completion)

    assert [request["messages"] for request in completion.requests] == [
        TASK_AS_MESSAGES
    ]
    assert answer.text == REPLY
    assert answer.error is None
    assert answer.quotes == []


@pytest.mark.parametrize(
    ("benchmark", "render"),
    [
        ("multihop-rag", lambda task: multihop_rag.messages(multihop_rag.lines(task))),
        ("running-example-2", method.default_messages),
        (None, method.default_messages),
    ],
)
def test_answer_sends_the_benchmarks_own_rendering_or_else_the_default(
    model, tmp_path, benchmark, render
):
    completion = model(REPLY)

    method.answer(TASK, ENDPOINT, tmp_path, completion=completion, benchmark=benchmark)

    (request,) = completion.requests
    assert request["messages"] == render(TASK)


def test_a_request_that_fits_is_sent_unchanged(
    model, tmp_path, tokens_are_characters, litellm_window
):
    completion = model(REPLY)
    litellm_window(1_000)

    answer = method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    assert request["messages"] == method.default_messages(LONG_TASK)
    assert answer.truncation == {
        "truncated": False,
        "window": 1_000,
        "budget": 900,
        "tokenizer": "litellm",
        "request_tokens": request_tokens(request),
        "document_tokens_before": None,
        "document_tokens_after": None,
    }


def test_a_request_too_long_keeps_its_documents_start_and_end_within_the_budget(
    model, tmp_path, tokens_are_characters, litellm_window
):
    completion = model(REPLY)
    litellm_window(WINDOW)

    method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    kept = sent_documents(request)
    start, end = kept["First"], kept["Fourth"]
    assert start == LONG_TASK.documents["First"][: len(start)]
    assert end == LONG_TASK.documents["Fourth"][-len(end) :]
    assert len(start) == len(end) > 0
    assert request_tokens(request) <= BUDGET
    assert int(WINDOW * method.REQUEST_SHARE_OF_WINDOW) == BUDGET


def test_the_instructions_and_question_are_never_cut(
    model, tmp_path, tokens_are_characters, litellm_window
):
    completion = model(REPLY)
    litellm_window(WINDOW)

    method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    system, _ = request["messages"]
    assert system == {
        "role": "system",
        "content": "Answer in one sentence.\n\nWhat happened?",
    }


def test_documents_all_in_the_cut_middle_are_dropped(
    model, tmp_path, tokens_are_characters, litellm_window
):
    completion = model(REPLY)
    litellm_window(WINDOW)

    method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    assert list(sent_documents(request)) == ["First", "Fourth"]


def test_no_marker_is_added_where_the_documents_are_cut(
    model, tmp_path, tokens_are_characters, litellm_window
):
    completion = model(REPLY)
    litellm_window(WINDOW)

    method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    kept = dataclasses.replace(LONG_TASK, documents=sent_documents(request))
    assert request["messages"] == method.default_messages(kept)


def test_one_document_is_cut_in_its_middle_its_two_ends_joined_with_nothing_between(
    model, tmp_path, tokens_are_characters, litellm_window
):
    completion = model(REPLY)
    litellm_window(WINDOW)

    method.answer(NOVEL_TASK, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    novel = sent_documents(request)["Novel"]
    half = len(novel) // 2
    assert novel == NOVEL[:half] + NOVEL[-(len(novel) - half) :]
    assert request_tokens(request) <= BUDGET


def test_with_whole_set_documents_partly_kept_are_dropped_and_the_rest_sent_whole(
    tokens_are_characters, litellm_window
):
    litellm_window(SHORT_DOCUMENTS_WINDOW)
    task = SHORT_DOCUMENTS_TASK

    shortened, _ = method.fitted(task, method.default_messages, ENDPOINT)
    whole, record = method.fitted(task, method.default_messages, ENDPOINT, whole=True)

    shortened_sent = sent_documents({"messages": shortened})
    whole_sent = sent_documents({"messages": whole})
    assert list(shortened_sent) == ["D0", "D1", "D10", "D11"]
    assert shortened_sent["D1"] != task.documents["D1"]
    assert shortened_sent["D10"] != task.documents["D10"]
    assert whole_sent == {name: task.documents[name] for name in ("D0", "D11")}
    assert record["truncated"] is True
    assert record["document_tokens_after"] == sum(map(len, whole_sent.values()))


def test_a_document_never_cut_is_sent_whole_in_its_place_and_the_rest_cut_around_it(
    tokens_are_characters, litellm_window
):
    litellm_window(NEVER_CUT_WINDOW)
    documents = LONG_TASK.documents

    messages, record = method.fitted(
        LONG_TASK, method.default_messages, ENDPOINT, never_cut=("Second",)
    )

    sent = sent_documents({"messages": messages})
    start, end = sent["First"], sent["Fourth"]
    budget = int(NEVER_CUT_WINDOW * method.REQUEST_SHARE_OF_WINDOW)
    assert list(sent) == ["First", "Second", "Fourth"]
    assert sent["Second"] == documents["Second"]
    assert start == documents["First"][: len(start)]
    assert end == documents["Fourth"][-len(end) :]
    assert 0 < len(start) <= len(end) < len(documents["Fourth"])
    assert request_tokens({"messages": messages}) <= budget
    assert record["truncated"] is True
    assert record["document_tokens_after"] == sum(map(len, sent.values()))


def test_a_request_over_the_budget_with_every_document_cut_away_is_not_sent(
    model, tmp_path, tokens_are_characters, litellm_window
):
    completion = model(REPLY)
    litellm_window(WINDOW)
    task = dataclasses.replace(LONG_TASK, question="What happened? " * 20)
    bare = method.default_messages(dataclasses.replace(task, documents={}))
    over = request_tokens({"messages": bare}) - BUDGET

    answer = method.answer(task, ENDPOINT, tmp_path, completion=completion)

    assert over > 0
    assert completion.requests == []
    assert not list(tmp_path.glob("call-*.json"))
    assert (answer.text, answer.usage, answer.truncation) == ("", {}, None)
    assert answer.error == (
        "RequestTooLongError: request does not fit the window even with the documents "
        f"cut: {over} tokens over its budget of {BUDGET}"
    )


def test_a_request_over_the_budget_with_no_document_it_may_cut_is_not_sent(
    model, tmp_path, tokens_are_characters, litellm_window, monkeypatch
):
    completion = model(REPLY)
    litellm_window(WINDOW)
    uncuttable = method.Rendering(
        method.default_messages, never_cut=tuple(LONG_TASK.documents)
    )
    monkeypatch.setitem(method.MESSAGES, "uncuttable", uncuttable)
    over = request_tokens({"messages": method.default_messages(LONG_TASK)}) - BUDGET

    answer = method.answer(
        LONG_TASK, ENDPOINT, tmp_path, completion=completion, benchmark="uncuttable"
    )

    assert over > 0
    assert completion.requests == []
    assert not list(tmp_path.glob("call-*.json"))
    assert (answer.text, answer.usage, answer.truncation) == ("", {}, None)
    assert answer.error == (
        "RequestTooLongError: request does not fit the window even with the documents "
        f"cut: {over} tokens over its budget of {BUDGET}"
    )


def test_the_record_gives_the_window_the_budget_and_the_documents_tokens(
    model, tmp_path, tokens_are_characters, litellm_window
):
    completion = model(REPLY)
    litellm_window(WINDOW)

    answer = method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    assert answer.truncation == {
        "truncated": True,
        "window": WINDOW,
        "budget": BUDGET,
        "tokenizer": "litellm",
        "request_tokens": request_tokens(request),
        "document_tokens_before": 400,
        "document_tokens_after": sum(map(len, sent_documents(request).values())),
    }


def test_with_no_window_known_nothing_is_cut_and_the_window_is_unknown(
    model, tmp_path, tokens_are_characters, litellm_window
):
    completion = model(REPLY)
    litellm_window(None)

    answer = method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    assert request["messages"] == method.default_messages(LONG_TASK)
    assert answer.truncation == {"truncated": False, "window": "unknown"}


def test_a_model_litellm_does_not_know_gets_the_window_its_server_reports(
    model, tmp_path, tokens_are_characters, litellm_window, monkeypatch
):
    completion = model(REPLY)
    litellm_window(None)
    served = [
        {"id": "other-model", "max_model_len": 1_000_000},
        {"id": "test-model", "max_model_len": WINDOW},
    ]
    serve(monkeypatch, {"object": "list", "data": served})

    answer = method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    assert answer.truncation["window"] == WINDOW
    assert request_tokens(request) <= BUDGET


def test_a_request_that_fits_by_litellms_count_but_not_the_servers_is_cut_to_fit_it(
    tokens_are_characters, litellm_window, monkeypatch
):
    litellm_window(STANDIN_FITS_WINDOW)
    serve(monkeypatch)
    budget = int(STANDIN_FITS_WINDOW * method.REQUEST_SHARE_OF_WINDOW)
    uncut = method.default_messages(LONG_TASK)

    messages, record = method.fitted(LONG_TASK, method.default_messages, ENDPOINT)

    documents, sent = LONG_TASK.documents, sent_documents({"messages": messages})
    assert request_tokens({"messages": uncut}) <= budget < server_count(uncut)
    assert server_count(messages) <= budget
    assert list(sent) == list(documents)
    assert sent["Second"] == documents["Second"][: len(sent["Second"])]
    assert sent["Third"] == documents["Third"][-len(sent["Third"]) :]
    assert sent["Second"] != documents["Second"]
    assert record == {
        "truncated": True,
        "window": STANDIN_FITS_WINDOW,
        "budget": budget,
        "tokenizer": "server",
        "request_tokens": server_count(messages),
        "document_tokens_before": 400,
        "document_tokens_after": sum(map(len, sent.values())),
    }


def test_an_uncut_request_makes_exactly_one_tokenize_call(
    tokens_are_characters, litellm_window, monkeypatch
):
    litellm_window(1_000)
    requests = serve(monkeypatch)

    messages, record = method.fitted(LONG_TASK, method.default_messages, ENDPOINT)

    assert messages == method.default_messages(LONG_TASK)
    assert requests == [
        (
            "/tokenize",
            {
                "model": "test-model",
                "messages": messages,
                "add_generation_prompt": True,
            },
        )
    ]
    assert record == {
        "truncated": False,
        "window": 1_000,
        "budget": 900,
        "tokenizer": "server",
        "request_tokens": server_count(messages),
        "document_tokens_before": None,
        "document_tokens_after": None,
    }


def test_a_cut_request_tokenizes_its_documents_in_one_call_and_counts_each_cut(
    tokens_are_characters, litellm_window, monkeypatch
):
    litellm_window(WINDOW)
    serve(monkeypatch)
    method.fitted(NOVEL_TASK, method.default_messages, ENDPOINT)
    requests = serve(monkeypatch)

    messages, _ = method.fitted(LONG_TASK, method.default_messages, ENDPOINT)

    tokenized = [body for path, body in requests if path == "/tokenize"]
    (prompt,) = [body["prompt"] for body in tokenized if "prompt" in body]
    counted = [body["messages"] for body in tokenized if "messages" in body]
    bare = dataclasses.replace(LONG_TASK, documents={})
    uncut_and_bare, tries = counted[:2], counted[2:]
    assert prompt == SERVER_BOS_TEXT.join(LONG_TASK.documents.values())
    assert uncut_and_bare == [
        method.default_messages(LONG_TASK),
        method.default_messages(bare),
    ]
    assert [server_count(tried) <= BUDGET for tried in tries] == [False, True]
    assert tries[-1] == messages


BOUNDARY_TEXTS = [
    ["First line.\n", "\nSecond line.", "", " third ", "\n\n", "fourth"],
    ["a\n"] * 5 + ["\n"] * 5,
    [f"{n}: line {n}" for n in range(50)],
    ["only one"],
]


def probed_tokenizer(monkeypatch, **settings):
    """``ENDPOINT``'s server tokenizer, the fake vLLM served by :func:`serve` with
    ``settings`` and its separator already probed; and the path and body of each
    request the server gets after the probe."""
    serve(monkeypatch, **settings)
    tokenizer = method.server_tokenizer(ENDPOINT)
    tokenizer.encode(["probe"])
    return tokenizer, serve(monkeypatch, **settings)


@pytest.mark.parametrize("texts", BOUNDARY_TEXTS)
def test_texts_are_tokenized_in_one_call_each_into_its_own_tokens_alone(
    monkeypatch, texts
):
    tokenizer, requests = probed_tokenizer(monkeypatch)

    encoded = tokenizer.encode(texts)

    assert encoded == [server_tokens(text) for text in texts]
    assert requests == [
        (
            "/tokenize",
            {
                "model": "test-model",
                "prompt": SERVER_BOS_TEXT.join(texts),
                "add_special_tokens": False,
            },
        )
    ]


def test_texts_over_a_group_are_tokenized_one_call_a_group_a_longer_text_alone(
    monkeypatch,
):
    monkeypatch.setattr(method, "TOKENIZE_GROUP_CHARACTERS", GROUP_CHARACTERS)
    tokenizer, requests = probed_tokenizer(monkeypatch)
    first, second = GROUPED_TEXTS[:3], GROUPED_TEXTS[3:6]
    texts = [*first, TEXT_OVER_A_GROUP, *second]

    encoded = tokenizer.encode(texts)

    prompts = [body["prompt"] for _, body in requests]
    groups = [
        SERVER_BOS_TEXT.join(first),
        TEXT_OVER_A_GROUP,
        SERVER_BOS_TEXT.join(second),
    ]
    assert sum(map(len, first)) == sum(map(len, second)) == GROUP_CHARACTERS
    assert encoded == [server_tokens(text) for text in texts]
    assert sorted(prompts) == sorted(groups)


@pytest.mark.parametrize(
    "server_settings",
    [{}, {"token_strs": False}],
    ids=["one-call-a-group", "one-call-a-text"],
)
def test_a_requests_tokenizer_calls_run_a_few_at_once(monkeypatch, server_settings):
    monkeypatch.setattr(method, "TOKENIZE_GROUP_CHARACTERS", GROUP_CHARACTERS)
    tokenizer, requests = probed_tokenizer(
        monkeypatch, delay=REPLY_DELAY_SECONDS, **server_settings
    )

    encoded = tokenizer.encode(GROUPED_TEXTS)

    assert encoded == [server_tokens(text) for text in GROUPED_TEXTS]
    assert len(requests) > 1
    assert 1 < FAKE_VLLM.most_open <= core.SERVER_CONNECTIONS


@pytest.mark.parametrize(
    "tokenizer_settings",
    [{"specials": False}, {"strips": True}],
    ids=["no-special-tokens-in-text", "strips-space-beside-special-tokens"],
)
def test_a_special_token_that_does_not_split_text_is_no_separator(
    monkeypatch, tokenizer_settings
):
    requests = serve(monkeypatch, **tokenizer_settings)
    texts = BOUNDARY_TEXTS[0]

    encoded = method.server_tokenizer(ENDPOINT).encode(texts)

    *_, (_, last) = requests
    separator_text, _ = method._separator(ENDPOINT)
    assert encoded == [server_tokens(text) for text in texts]
    assert separator_text != SERVER_BOS_TEXT
    assert last["prompt"] == separator_text.join(texts)


def test_a_server_without_token_strs_is_probed_once_and_tokenizes_a_text_a_call(
    monkeypatch,
):
    requests = serve(monkeypatch, token_strs=False)
    tokenizer = method.server_tokenizer(ENDPOINT)
    texts = BOUNDARY_TEXTS[0]

    with structlog.testing.capture_logs() as logs:
        first, second = tokenizer.encode(texts), tokenizer.encode(texts)

    prompts = [body["prompt"] for _, body in requests if "prompt" in body]
    probes = [body for _, body in requests if body.get("return_token_strs")]
    events = [log["event"] for log in logs]
    assert first == second == [server_tokens(text) for text in texts]
    assert sorted(prompts[-len(texts) :]) == sorted(texts)
    assert len(probes) == 1
    assert events.count("server_tokenizer_has_no_separator") == 1


def test_tasks_in_parallel_probe_a_server_for_its_separator_once(monkeypatch):
    requests = serve(monkeypatch, delay=REPLY_DELAY_SECONDS)
    tokenizer = method.server_tokenizer(ENDPOINT)

    with concurrent.futures.ThreadPoolExecutor(PARALLEL_TASKS) as pool:
        encoded = list(
            pool.map(lambda _: tokenizer.encode(GROUPED_TEXTS), range(PARALLEL_TASKS))
        )

    probes = [body for _, body in requests if body.get("return_token_strs")]
    assert encoded == [[server_tokens(t) for t in GROUPED_TEXTS]] * PARALLEL_TASKS
    assert len(probes) == 1


def test_texts_one_of_which_holds_the_separator_are_tokenized_one_text_a_call(
    monkeypatch,
):
    tokenizer, requests = probed_tokenizer(monkeypatch)
    texts = ["plain", f"holds {SERVER_BOS_TEXT} inside"]

    encoded = tokenizer.encode(texts)

    assert encoded == [server_tokens(text) for text in texts]
    assert sorted(body["prompt"] for _, body in requests) == sorted(texts)


def lines_task(count):
    """A task of ``count`` numbered lines, one document each, as MultiHop-RAG's
    :func:`multihop_rag.lines` gives them."""
    lines = {str(n): f"{n}: line {n} of the haystack, a fact" for n in range(count)}
    return dataclasses.replace(LONG_TASK, documents=lines)


def fit_three_ways(monkeypatch, task, render, window, **options):
    """``task`` fitted to ``window`` by a server with a separator, its documents
    tokenized together and in groups of ``GROUP_CHARACTERS``, and by one without,
    which tokenizes them one by one: each fit, or its error."""
    served = {"data": [{"id": "test-model", "max_model_len": window}]}
    whole_groups = method.TOKENIZE_GROUP_CHARACTERS
    fits = []
    for token_strs, group in [
        (True, whole_groups),
        (True, GROUP_CHARACTERS),
        (False, whole_groups),
    ]:
        serve(monkeypatch, served=served, token_strs=token_strs)
        monkeypatch.setattr(method, "TOKENIZE_GROUP_CHARACTERS", group)
        monkeypatch.setattr(method, "_tokenizing_servers", {})
        monkeypatch.setattr(method, "_separators", {})
        try:
            fits.append(method.fitted(task, render, ENDPOINT, **options))
        except method.RequestTooLongError as error:
            fits.append(str(error))
    return fits


@pytest.mark.parametrize(
    ("task", "render", "window", "options"),
    [
        (LONG_TASK, method.default_messages, WINDOW, {}),
        (NOVEL_TASK, method.default_messages, WINDOW, {}),
        (SHORT_DOCUMENTS_TASK, method.default_messages, SHORT_DOCUMENTS_WINDOW, {}),
        (
            SHORT_DOCUMENTS_TASK,
            method.default_messages,
            SHORT_DOCUMENTS_WINDOW,
            {"whole": True},
        ),
        (
            LONG_TASK,
            method.default_messages,
            NEVER_CUT_WINDOW,
            {"never_cut": ("Second",)},
        ),
        (
            lines_task(LINES_TASK_LINES),
            multihop_rag.messages,
            LINES_TASK_WINDOW,
            {"whole": True},
        ),
        (lines_task(LINES_TASK_LINES), multihop_rag.messages, LINES_TASK_WINDOW, {}),
        (
            dataclasses.replace(LONG_TASK, question="What happened? " * 20),
            method.default_messages,
            WINDOW,
            {},
        ),
    ],
    ids=[
        "partial",
        "one-document",
        "short-documents",
        "whole",
        "never-cut",
        "lines-whole",
        "lines-partial",
        "cannot-fit",
    ],
)
def test_a_fit_is_the_same_with_documents_tokenized_together_in_groups_or_one_by_one(
    litellm_window, monkeypatch, task, render, window, options
):
    litellm_window(None)

    together, in_groups, one_by_one = fit_three_ways(
        monkeypatch, task, render, window, **options
    )

    assert together == in_groups == one_by_one
    assert isinstance(together, str) or together[1]["truncated"] is True


@pytest.mark.parametrize("count", [FEW_LINES, MANY_LINES])
def test_a_cut_makes_the_same_few_tokenizer_calls_however_many_documents(
    litellm_window, monkeypatch, count
):
    task = lines_task(count)
    litellm_window(MANY_LINES_WINDOW * count // MANY_LINES)
    _, requests = probed_tokenizer(monkeypatch)

    messages, record = method.fitted(task, multihop_rag.messages, ENDPOINT, whole=True)

    paths = [path for path, _ in requests]
    assert record["truncated"] is True
    assert server_count(messages) == record["request_tokens"] <= record["budget"]
    assert set(paths) == {"/tokenize"}
    assert len(paths) <= CUT_TOKENIZER_CALLS


def test_tasks_in_parallel_get_the_same_fit_as_one_alone(litellm_window, monkeypatch):
    litellm_window(PARALLEL_TASK_WINDOW)
    serve(monkeypatch)
    task = lines_task(PARALLEL_TASK_LINES)
    expected = method.fitted(task, multihop_rag.messages, ENDPOINT, whole=True)

    with concurrent.futures.ThreadPoolExecutor(PARALLEL_TASKS) as pool:
        fits = list(
            pool.map(
                lambda _: method.fitted(
                    task, multihop_rag.messages, ENDPOINT, whole=True
                ),
                range(PARALLEL_TASKS),
            )
        )

    assert expected[1]["truncated"] is True
    assert fits == [expected] * PARALLEL_TASKS


def test_a_server_without_a_tokenizer_is_asked_once_and_litellm_counts_every_task(
    tokens_are_characters, litellm_window, monkeypatch
):
    litellm_window(WINDOW)
    requests = serve(monkeypatch, failing=("/tokenize", "/detokenize"), status=404)

    with structlog.testing.capture_logs() as logs:
        fits = [
            method.fitted(task, method.default_messages, ENDPOINT)
            for task in (LONG_TASK, NOVEL_TASK)
        ]

    tokenized = [path for path, _ in requests if path == "/tokenize"]
    warnings = [log for log in logs if log["log_level"] == "warning"]
    assert tokenized == ["/tokenize"]
    assert fits == [
        method.fitted(task, method.default_messages, NO_BASE_URL_ENDPOINT)
        for task in (LONG_TASK, NOVEL_TASK)
    ]
    assert [warning["event"] for warning in warnings] == [
        "server_has_no_tokenizer_counting_with_litellm"
    ]
    assert warnings[0]["base_url"] == ENDPOINT.base_url


def test_a_server_that_has_tokenized_and_then_fails_gives_an_error_not_litellms_count(
    model, tmp_path, tokens_are_characters, litellm_window, monkeypatch
):
    completion = model(REPLY)
    litellm_window(WINDOW)
    serve(monkeypatch)
    method.fitted(TASK, method.default_messages, ENDPOINT)
    serve(monkeypatch, failing=("/tokenize",), status=404)

    answer = method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    assert completion.requests == []
    assert (answer.text, answer.usage, answer.truncation) == ("", {}, None)
    assert answer.error.startswith(
        "ServerTokenizerError: POST /tokenize: "
        "HTTPStatusError: Client error '404 Not Found'"
    )


def test_a_tokenizer_failing_partway_through_a_cut_gives_an_error_answer(
    model, tmp_path, tokens_are_characters, litellm_window, monkeypatch
):
    completion = model(REPLY)
    litellm_window(WINDOW)
    serve(monkeypatch, failing=("/detokenize",))

    answer = method.answer(NOVEL_TASK, ENDPOINT, tmp_path, completion=completion)

    assert completion.requests == []
    assert answer.error.startswith(
        "ServerTokenizerError: POST /detokenize: "
        "HTTPStatusError: Server error '500 Internal Server Error'"
    )


def test_a_server_failing_before_it_ever_tokenized_fails_the_task_and_is_asked_again(
    model, tmp_path, tokens_are_characters, litellm_window, monkeypatch
):
    completion = model(REPLY)
    litellm_window(WINDOW)
    serve(monkeypatch, failing=("/tokenize",))

    failed = method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)
    serve(monkeypatch)
    answered = method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    assert failed.error.startswith(
        "ServerTokenizerError: POST /tokenize: "
        "HTTPStatusError: Server error '500 Internal Server Error'"
    )
    assert answered.error is None
    assert answered.truncation["tokenizer"] == "server"


def test_a_tokenizer_reply_cut_short_gives_an_error_answer(
    model, tmp_path, tokens_are_characters, litellm_window, monkeypatch
):
    completion = model(REPLY)
    litellm_window(WINDOW)
    serve(monkeypatch, cut_short=True)

    answer = method.answer(LONG_TASK, ENDPOINT, tmp_path, completion=completion)

    assert completion.requests == []
    assert answer.error.startswith(
        "ServerTokenizerError: POST /tokenize: RemoteProtocolError: "
        "peer closed connection without sending complete message body "
        f"(received {CUT_SHORT_BYTES} bytes"
    )


def test_a_base_url_with_a_bad_port_gives_an_error_answer(
    model, tmp_path, litellm_window
):
    completion = model(REPLY)
    litellm_window(WINDOW)
    endpoint = dataclasses.replace(ENDPOINT, base_url=BAD_PORT_BASE_URL)

    answer = method.answer(LONG_TASK, endpoint, tmp_path, completion=completion)

    assert completion.requests == []
    assert answer.error.startswith("ServerTokenizerError: POST /tokenize: InvalidURL")


@pytest.mark.parametrize(
    ("model_name", "served"),
    [
        ("hosted_vllm/google/gemma-4-31B-it", "google/gemma-4-31B-it"),
        ("google/gemma-4-31B-it", "google/gemma-4-31B-it"),
        ("openai/gpt-oss-120b", "openai/gpt-oss-120b"),
        ("test-model", "test-model"),
    ],
)
def test_a_model_is_sent_to_its_server_without_litellms_vllm_prefix_only(
    model_name, served
):
    assert method.served_name(model_name) == served


def test_a_model_named_without_a_prefix_gets_its_window_and_tokens_from_its_server(
    tokens_are_characters, litellm_window, monkeypatch
):
    litellm_window(None)
    requests = serve(monkeypatch)
    endpoint = dataclasses.replace(ENDPOINT, model="test-model")

    _, record = method.fitted(LONG_TASK, method.default_messages, endpoint)

    assert record["window"] == WINDOW
    assert record["tokenizer"] == "server"
    assert {body["model"] for _, body in requests if body} == {"test-model"}


def test_an_endpoint_without_a_base_url_is_cut_by_litellm_and_asks_no_server(
    model, tmp_path, tokens_are_characters, litellm_window, monkeypatch
):
    completion = model(REPLY)
    litellm_window(WINDOW)
    requests = serve(monkeypatch)
    documents = LONG_TASK.documents

    answer = method.answer(
        LONG_TASK, NO_BASE_URL_ENDPOINT, tmp_path, completion=completion
    )

    (request,) = completion.requests
    assert requests == []
    assert sent_documents(request) == {
        "First": documents["First"][:LITELLM_KEPT_AT_EACH_END],
        "Fourth": documents["Fourth"][-LITELLM_KEPT_AT_EACH_END:],
    }
    assert answer.truncation == {
        "truncated": True,
        "window": WINDOW,
        "budget": BUDGET,
        "tokenizer": "litellm",
        "request_tokens": request_tokens(request),
        "document_tokens_before": 400,
        "document_tokens_after": 2 * LITELLM_KEPT_AT_EACH_END,
    }


def test_gold_and_metadata_are_in_neither_message(model, tmp_path):
    completion = model(REPLY)

    method.answer(TASK, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    system, user = request["messages"]
    assert "GOLD" not in system["content"]
    assert "GOLD" not in user["content"]


def test_a_call_sends_the_messages_unchanged_and_in_order(model, tmp_path):
    completion = model(REPLY)

    method.call(CONVERSATION, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    assert request["messages"] == CONVERSATION


def test_a_request_is_one_try_at_the_endpoint_without_sampling_parameters(
    model, tmp_path
):
    completion = model(REPLY)

    method.call(CONVERSATION, ENDPOINT, tmp_path, completion=completion)

    (request,) = completion.requests
    assert request == {
        "model": "hosted_vllm/test-model",
        "messages": CONVERSATION,
        "api_base": ENDPOINT.base_url,
        "api_key": "test-key",
        "num_retries": 0,
    }
    assert not SAMPLING_PARAMETERS & request.keys()


def test_an_endpoints_seed_is_sent_and_logged_with_nothing_else_added(model, tmp_path):
    completion = model(REPLY)
    seeded = dataclasses.replace(ENDPOINT, seed=3)

    method.call(CONVERSATION, seeded, tmp_path, completion=completion)

    (request,) = completion.requests
    assert request == {
        "model": "hosted_vllm/test-model",
        "messages": CONVERSATION,
        "api_base": ENDPOINT.base_url,
        "api_key": "test-key",
        "num_retries": 0,
        "seed": 3,
    }
    log = json.loads((tmp_path / "call-1.json").read_text(encoding="utf-8"))
    assert log["request"]["seed"] == 3


def test_an_endpoints_max_tokens_is_sent_and_logged_with_nothing_else_added(
    model, tmp_path
):
    completion = model(REPLY)
    capped = dataclasses.replace(ENDPOINT, max_tokens=8192)

    method.call(CONVERSATION, capped, tmp_path, completion=completion)

    (request,) = completion.requests
    assert request == {
        "model": "hosted_vllm/test-model",
        "messages": CONVERSATION,
        "api_base": ENDPOINT.base_url,
        "api_key": "test-key",
        "num_retries": 0,
        "max_tokens": 8192,
    }
    log = json.loads((tmp_path / "call-1.json").read_text(encoding="utf-8"))
    assert log["request"]["max_tokens"] == 8192


def gpt_4o_price():
    prices = litellm.model_cost["gpt-4o"]
    return (
        USAGE["prompt_tokens"] * prices["input_cost_per_token"]
        + USAGE["completion_tokens"] * prices["output_cost_per_token"]
    )


@pytest.mark.parametrize(
    ("model_name", "usd"),
    [("hosted_vllm/test-model", None), ("openai/gpt-4o", gpt_4o_price())],
    ids=["unpriced", "priced"],
)
def test_usage_is_the_reported_tokens_and_litellms_price(
    model, tmp_path, model_name, usd
):
    completion = model(REPLY)
    endpoint = Endpoint(model_name, "http://localhost:1/v1", "test-key")

    answer = method.call(CONVERSATION, endpoint, tmp_path, completion=completion)

    assert answer.usage == {
        model_name: {
            "tokens": {"prompt": 10, "completion": 20, "total": 30},
            "usd": pytest.approx(usd),
        }
    }


def test_a_reply_without_litellms_cost_keeps_its_text_and_has_no_usd(model, tmp_path):
    replying = model(REPLY)

    def completion(**request):
        response = replying(**request)
        del response._hidden_params
        return response

    priced = Endpoint("openai/gpt-4o", "http://localhost:1/v1", "test-key")

    answer = method.call(CONVERSATION, priced, tmp_path, completion=completion)

    assert answer.text == REPLY
    assert answer.error is None
    assert answer.usage["openai/gpt-4o"]["usd"] is None
    log = json.loads((tmp_path / "call-1.json").read_text(encoding="utf-8"))
    assert log["response"]["choices"][0]["message"]["content"] == REPLY


def test_the_call_is_logged_in_the_folder_without_the_key(model, tmp_path):
    completion = model(REPLY)

    answer = method.call(CONVERSATION, ENDPOINT, tmp_path, completion=completion)

    text = (tmp_path / "call-1.json").read_text(encoding="utf-8")
    log = json.loads(text)
    assert log["request"] == {
        "model": "hosted_vllm/test-model",
        "messages": CONVERSATION,
        "api_base": ENDPOINT.base_url,
        "num_retries": 0,
    }
    assert log["response"]["choices"][0]["message"]["content"] == REPLY
    assert log["response"]["usage"]["total_tokens"] == 30
    assert log["usage"] == answer.usage
    assert log["error"] is None
    assert "test-key" not in text


def test_each_attempt_is_logged_in_a_file_of_its_own(model, tmp_path):
    completion = model(REPLY)

    method.call(CONVERSATION, ENDPOINT, tmp_path, completion=failing(TimeoutError()))
    method.call(CONVERSATION, ENDPOINT, tmp_path, completion=completion)

    first, second = (
        json.loads((tmp_path / name).read_text(encoding="utf-8"))
        for name in ("call-1.json", "call-2.json")
    )
    assert first["error"] == "TimeoutError" and first["response"] is None
    assert second["error"] is None


def test_a_failed_call_gives_an_empty_answer_with_the_error(tmp_path):
    completion = failing(RuntimeError("the prompt is too long"))

    answer = method.call(CONVERSATION, ENDPOINT, tmp_path, completion=completion)

    assert answer.text == ""
    assert answer.error == "RuntimeError: the prompt is too long"
    assert answer.usage == {}
    log = json.loads((tmp_path / "call-1.json").read_text(encoding="utf-8"))
    assert log["error"] == answer.error


def test_a_key_the_server_echoes_is_masked_in_the_error(tmp_path):
    endpoint = Endpoint(
        "hosted_vllm/test-model", "http://localhost:1/v1", "sk-12345678"
    )
    completion = failing(RuntimeError("401: bad key sk-12345678"))

    answer = method.call(CONVERSATION, endpoint, tmp_path, completion=completion)

    assert answer.error == "RuntimeError: 401: bad key REDACTED"


def test_a_cancelled_call_is_not_sent(model, tmp_path):
    completion = model(REPLY)
    cancel = threading.Event()
    cancel.set()

    answer = method.answer(
        TASK, ENDPOINT, tmp_path, cancel=cancel, completion=completion
    )

    assert completion.requests == []
    assert answer.text == ""
    assert answer.error.startswith("Cancelled")


def test_an_interrupt_stops_the_call(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        method.call(
            CONVERSATION, ENDPOINT, tmp_path, completion=failing(KeyboardInterrupt())
        )


def test_versions_name_the_installed_litellm():
    assert method.versions() == {"litellm": importlib.metadata.version("litellm")}


@pytest.mark.live
def test_a_real_model_answers_from_the_documents(tmp_path):
    dotenv.load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")
    endpoint = Endpoint(judge.model(), api_key=os.environ["OPENAI_API_KEY"])
    task = Task(
        id="students",
        question="How many students does Alpha University have?",
        instructions="Reply with the number only.",
        documents={"Alpha University": "Alpha University has 1,203 students."},
        gold=None,
        metadata={},
    )

    answer = method.answer(task, endpoint, tmp_path)

    assert answer.error is None
    assert "1203" in answer.text.replace(",", "")
    assert answer.usage[endpoint.model]["tokens"]["total"] > 0


def real_vllm_endpoint():
    """The endpoint of the vLLM server whose URL, with or without its ``/v1``,
    ``DEMO_EVALS_VLLM_URL`` gives, with the key ``DEMO_EVALS_VLLM_API_KEY`` gives, if
    any, and the model it serves; skips the test without one."""
    dotenv.load_dotenv()
    url = os.environ.get(VLLM_URL_VARIABLE)
    if not url:
        pytest.skip(f"{VLLM_URL_VARIABLE} is not set")
    base_url = f"{method.server_root(url)}{method.API_VERSION_PATH}"
    key = os.environ.get(VLLM_KEY_VARIABLE)
    served = server_models(Endpoint(model="", base_url=base_url, api_key=key))
    if not served.get("data"):
        pytest.skip(f"no vLLM server answers at {base_url}: {served}")
    return Endpoint(f"hosted_vllm/{served['data'][0]['id']}", base_url, key)


def long_multihop_rag_task():
    """MultiHop-RAG's first ``nall`` task: every article of the corpus, about 1.4M
    tokens, so its request is over a served model's window and has to be cut."""
    return next(multihop_rag_benchmark.tasks("nall"))


@pytest.mark.live
def test_a_real_vllm_server_splits_joined_documents_into_each_ones_own_tokens():
    endpoint = real_vllm_endpoint()
    task = long_multihop_rag_task()
    lines = multihop_rag.lines(task)
    texts = [
        *(text for boundary in BOUNDARY_TEXTS for text in boundary),
        *task.documents.values(),
        *list(lines.documents.values())[:2_000],
    ]

    encoded = method.server_tokenizer(endpoint).encode(texts)

    assert method._separator(endpoint) is not None
    assert encoded == [method._encode(endpoint, text) for text in texts]


@pytest.mark.live
def test_a_real_vllm_server_counts_a_long_multihop_rag_request_to_fit_its_window(
    tmp_path,
):
    endpoint = real_vllm_endpoint()
    task = long_multihop_rag_task()

    answer = method.answer(task, endpoint, tmp_path, benchmark="multihop-rag")

    log = json.loads((tmp_path / "call-1.json").read_text(encoding="utf-8"))
    prompt_tokens = log["usage"][endpoint.model]["tokens"]["prompt"]
    assert answer.error is None
    assert answer.truncation["tokenizer"] == "server"
    assert answer.truncation["request_tokens"] == prompt_tokens
    assert prompt_tokens <= answer.truncation["budget"]
