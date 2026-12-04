import contextlib
import http.server
import importlib.metadata
import inspect
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import dotenv
import httpx
import litellm
import pytest
from gpt_researcher.config.variables.default import DEFAULT_CONFIG
from gpt_researcher.context.lexical import bm25_scores, tokenize
from gpt_researcher.utils.llm import create_chat_completion

from demo_evals import judge, run, score
from demo_evals.benchmarks.multihop_rag import multihop_rag
from demo_evals.config import DOTENV
from demo_evals.core import Endpoint, Task, safe_name
from demo_evals.methods.gpt_researcher import child
from demo_evals.methods.gpt_researcher import gpt_researcher as method
from demo_evals.methods.gpt_researcher import multihop_rag as form
from demo_evals.methods.llm import multihop_rag as llm_multihop_rag

LOOPBACK = "127.0.0.1"
MODEL = "test-model"
KEY, JUDGE_KEY = "test-key", "judge-key"
SEED, MAX_TOKENS = 7, 512
SAMPLING_PARAMETERS = {
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
    "logit_bias",
    "n",
}
AGENT, PLANNER, REPORT = "agent", "planner", "report"
STEP_USAGE = {
    AGENT: {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
    PLANNER: {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
    REPORT: {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050},
}
# The max_tokens GPT-Researcher ships for each of its calls: create_chat_completion's
# default for the agent, none for the planner, its SMART_TOKEN_LIMIT for the report.
STEP_MAX_TOKENS = {AGENT: 4000, PLANNER: None, REPORT: 12000}
ROLE = "You are a seasoned news analyst."
SUB_QUERIES = ["Delta chip 2024", "Alpha factory Ohio", "chip customers"]
REPORT_TEXT = "Delta Co expects its new chip to ship in 2024 (line 4)."
TASK = Task(
    id="chips",
    question="Which company expects its new chip to ship in 2024?",
    instructions="Reply with the company's name.",
    documents={
        "Alpha": "[DOC] Alpha | Wire | 2023-10-01\nAlpha Corp opened a factory in Ohio.",
        "Delta Co: chips": "[DOC] Delta Co: chips | Herald | 2023-12-24\nProfits rose."
        "\nDelta Co expects its new chip to ship to customers in 2024.",
        "Epsilon": "[DOC] Epsilon | Wire | 2023-08-01\nIt rained.",
    },
    gold="GOLD-ANSWER",
    metadata={"label": "GOLD-LABEL"},
)
JUDGE_MODEL = method.served_name(judge.model())
CHIP_TASK = "4"
CITING_REPLY = (
    "Delta Co: it expects its new chip to ship to customers in 2024 (lines 13-14). "
    "Line 5: it will employ 500 people."
)
CITED_RANGES = [{"start": 13, "end": 14}, {"start": 5, "end": 5}]
CHAT = "/v1/chat/completions"
TEXT_MESSAGE = {"role": "user", "content": "How many?"}
SLOW_SECONDS = 2
SHORT_TIMEOUT_SECONDS = 1
LITELLM_COMPLETION_TIMEOUT_SECONDS = 600
LITELLM_UNSET_TIMEOUT_SECONDS = 6000
LONG_REQUEST_TIMEOUT_SECONDS = 3600
GRACE_SECONDS = 60
CHUNKS = 3


def step_of(body):
    """The GPT-Researcher call a chat request is: choosing the agent, whose system
    message asks for an ``agent_role_prompt``; planning, which asks for search queries;
    else writing the report."""
    if "agent_role_prompt" in body["messages"][0]["content"]:
        return AGENT
    if "search queries to research" in body["messages"][-1]["content"]:
        return PLANNER
    return REPORT


def is_judged(body):
    return body["model"] == JUDGE_MODEL


def server_sent(text, model, usage):
    """``text`` as a stream of server-sent events, in ``CHUNKS`` chunks, then one with
    ``usage`` when it is given."""
    size = -(-len(text) // CHUNKS)
    pieces = [text[at : at + size] for at in range(0, len(text), size)]
    head = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0}
    chunks = [
        head | {"model": model, "choices": [{"index": 0, "delta": {"content": piece}}]}
        for piece in pieces
    ]
    chunks[-1]["choices"][0]["finish_reason"] = "stop"
    if usage:
        chunks.append(head | {"model": model, "choices": [], "usage": usage})
    events = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    return "".join([*events, "data: [DONE]\n\n"]).encode()


class FakeOpenAI(http.server.ThreadingHTTPServer):
    """A fake OpenAI-compatible server on a free local port: the judge's requests are
    answered with ``judge``'s reply to their body; GPT-Researcher's by the call they are
    (:func:`step_of`): the agent ``ROLE``, the planner ``SUB_QUERIES`` and the report
    ``report``, streamed when asked, each with its ``STEP_USAGE``, after ``delay``
    seconds; but a step in ``failing``, ``{step: (status, times)}``, with an error of
    that status its first ``times`` times, every time for ``None``. It keeps each
    request's path, ``Authorization`` header, body and step in ``requests``, and
    answers ``GET /v1/models``."""

    daemon_threads = True

    def __init__(self):
        super().__init__((LOOPBACK, 0), FakeOpenAIHandler)
        self.lock = threading.Lock()
        self.requests, self.delay, self.judge, self.report = [], 0, None, REPORT_TEXT
        self.failing = {}

    def answer(self, path, authorization, body):
        step = None if is_judged(body) else step_of(body)
        with self.lock:
            self.requests.append((path, authorization, body, step))
            tries = sum(at == step for *_, at in self.requests)
        status, times = self.failing.get(step, (200, 0))
        if times is None or tries <= times:
            error = {"error": {"message": f"failing {step}"}}
            return status, "application/json", json.dumps(error).encode()
        texts = {
            None: lambda: self.judge(body),
            AGENT: lambda: json.dumps({"server": "News", "agent_role_prompt": ROLE}),
            PLANNER: lambda: json.dumps(SUB_QUERIES),
            REPORT: lambda: self.report,
        }
        text, usage = texts[step](), STEP_USAGE.get(step)
        if body.get("stream"):
            wanted = (body.get("stream_options") or {}).get("include_usage")
            return (
                200,
                "text/event-stream",
                server_sent(text, body["model"], wanted and usage),
            )
        message = {"role": "assistant", "content": text}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        completion = {"id": "chatcmpl-1", "object": "chat.completion", "created": 0}
        reply = completion | {"model": body["model"], "choices": [choice]}
        return 200, "application/json", json.dumps(reply | {"usage": usage}).encode()


class FakeOpenAIHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        status, kind, data = self.server.answer(
            self.path, self.headers.get("Authorization"), body
        )
        time.sleep(self.server.delay)
        self.reply(kind, data, status)

    def do_GET(self):
        self.reply("application/json", json.dumps({"data": [{"id": MODEL}]}).encode())

    def reply(self, kind, data, status=200):
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def log_message(self, *args):
        pass


FAKE_OPENAI = FakeOpenAI()
BASE_URL = f"http://{LOOPBACK}:{FAKE_OPENAI.server_port}/v1"
ENDPOINT = Endpoint(f"hosted_vllm/{MODEL}", BASE_URL, KEY, SEED)
CAPPED_ENDPOINT = Endpoint(f"hosted_vllm/{MODEL}", BASE_URL, KEY, SEED, MAX_TOKENS)
BARE_ENDPOINT = Endpoint(f"hosted_vllm/{MODEL}", BASE_URL)


@pytest.fixture(scope="module", autouse=True)
def fake_openai():
    threading.Thread(target=FAKE_OPENAI.serve_forever, daemon=True).start()
    yield FAKE_OPENAI
    FAKE_OPENAI.shutdown()
    FAKE_OPENAI.server_close()


def answered_at(endpoint, folder, failing=None, **environment):
    """The method's answer to ``TASK`` as MultiHop-RAG asks it at ``endpoint``, the fake
    server ``failing`` those steps, with ``environment`` set in this process, the
    requests the fake server got for it and the attempt folder."""
    with pytest.MonkeyPatch.context() as patch:
        for name, value in environment.items():
            patch.setenv(name, value)
        patch.setattr(FAKE_OPENAI, "requests", [])
        patch.setattr(FAKE_OPENAI, "failing", failing or {})
        answer = method.answer(TASK, endpoint, folder, benchmark="multihop-rag")
        return answer, FAKE_OPENAI.requests, folder / "gpt-researcher" / "1"


@pytest.fixture(scope="module")
def answered(tmp_path_factory):
    """The method's answer to ``TASK`` at ``ENDPOINT``, with a seed and no
    ``max_tokens``, while this process has the judge's key as ``OPENAI_API_KEY`` and
    settings GPT-Researcher would read (fewer sub-queries, a web retriever and its key)
    in its environment."""
    return answered_at(
        ENDPOINT,
        tmp_path_factory.mktemp("answered"),
        OPENAI_API_KEY=JUDGE_KEY,
        MAX_ITERATIONS="1",
        RETRIEVER="tavily",
        TAVILY_API_KEY="a-tavily-key",
    )


@pytest.fixture(scope="module")
def capped(tmp_path_factory):
    """The method's answer to ``TASK`` at ``CAPPED_ENDPOINT``, with ``max_tokens``."""
    return answered_at(CAPPED_ENDPOINT, tmp_path_factory.mktemp("capped"))


def bodies(requests, step=None):
    return [
        body for _, _, body, at in requests if at is not None and step in (None, at)
    ]


def report_request(requests):
    (body,) = bodies(requests, REPORT)
    return body


def test_the_answer_is_the_report_gpt_researcher_writes(answered):
    answer, _, _ = answered

    assert answer.error is None
    assert answer.text == REPORT_TEXT
    assert answer.quotes == []
    assert answer.audit["agent"] == "News"
    assert answer.audit["sub_queries"] == SUB_QUERIES
    assert answer.audit["context_characters"] > 0
    assert answer.audit["empty_context"] is False
    assert answer.audit["failed_calls"] == []
    assert answer.audit["calls_left_under_way"] == 0
    (search,) = answer.audit["searches"]
    assert (search["query"], search["results"], search["error"]) == (
        TASK.question,
        1,
        None,
    )


def test_it_chooses_an_agent_plans_its_queries_and_streams_its_report(answered):
    _, requests, _ = answered

    assert [step for *_, step in requests] == [AGENT, PLANNER, REPORT]
    assert report_request(requests)["stream"] is True
    assert report_request(requests)["messages"][0] == {
        "role": "system",
        "content": ROLE,
    }


@pytest.mark.parametrize("fixture", ["answered", "capped"])
def test_every_call_goes_to_the_endpoint_with_its_model_key_and_seed(fixture, request):
    _, requests, _ = request.getfixturevalue(fixture)

    assert requests
    for path, authorization, body, _ in requests:
        assert path == CHAT
        assert authorization == f"Bearer {KEY}"
        assert body["model"] == MODEL
        assert body["seed"] == SEED


def test_each_call_has_the_max_tokens_gpt_researcher_ships_for_it(answered):
    _, requests, _ = answered

    sent = {
        step: [body.get("max_completion_tokens") for body in bodies(requests, step)]
        for step in STEP_MAX_TOKENS
    }
    assert sent == {step: [tokens] for step, tokens in STEP_MAX_TOKENS.items()}


def test_the_max_tokens_the_relay_lets_through_are_those_gpt_researcher_ships():
    default = inspect.signature(create_chat_completion).parameters["max_tokens"]
    limits = ("FAST_TOKEN_LIMIT", "SMART_TOKEN_LIMIT", "STRATEGIC_TOKEN_LIMIT")

    shipped = {default.default} | {DEFAULT_CONFIG[limit] for limit in limits}

    assert method.SHIPPED_MAX_TOKENS == shipped


def test_a_runs_max_tokens_replaces_gpt_researchers_own_on_every_call(capped):
    _, requests, _ = capped

    assert len(bodies(requests)) == len(STEP_MAX_TOKENS)
    for body in bodies(requests):
        assert body["max_completion_tokens"] == MAX_TOKENS


@pytest.mark.parametrize("fixture", ["answered", "capped"])
def test_no_call_sends_a_sampling_parameter_or_max_tokens_by_another_name(
    fixture, request
):
    _, requests, _ = request.getfixturevalue(fixture)

    for body in bodies(requests):
        assert not SAMPLING_PARAMETERS & set(body)
        assert "max_tokens" not in body
        assert set(body) <= method.RELAYED_FIELDS


def test_usage_is_the_tokens_every_reply_reported_the_streamed_one_included(answered):
    answer, requests, attempt = answered

    used = answer.usage[ENDPOINT.model]
    assert used["tokens"] == {
        kind: sum(usage[f"{kind}_tokens"] for usage in STEP_USAGE.values())
        for kind in ("prompt", "completion", "total")
    }
    assert (
        used["calls"]
        == len(requests)
        == len(method.read_calls(attempt / "calls.jsonl"))
    )


def test_nothing_leaves_the_process_but_its_calls_to_the_model(answered):
    answer, requests, attempt = answered

    calls = method.read_calls(attempt / "calls.jsonl")
    assert [call["request"] for call in calls] == [body for _, _, body, _ in requests]
    assert method.network(answer.audit["guard_refused"]) == []
    result = json.loads((attempt / "out" / "result.json").read_text(encoding="utf-8"))
    assert result["native_clients"] == []


def test_its_first_search_is_its_own_bm25_over_the_tasks_articles(answered):
    _, requests, _ = answered

    (planning,) = bodies(requests, PLANNER)
    asked = planning["messages"][-1]["content"]
    files = method.file_names(TASK.documents)
    assert f"'url': '{files['Delta Co: chips']}'" in asked
    assert f"'url': '{files['Epsilon']}'" not in asked


def test_the_runs_environment_reaches_none_of_gpt_researchers_settings(answered):
    _, requests, attempt = answered

    (planning,) = bodies(requests, PLANNER)
    assert planning["messages"][-1]["content"].startswith("Write 3 search queries")
    command = json.loads((attempt / "command.json").read_text(encoding="utf-8"))
    assert set(command["environment"]["kept"]) <= set(method.SYSTEM_VARIABLES)
    assert command["environment"]["set"]["RETRIEVER"] == "custom"
    assert "TAVILY_API_KEY" not in json.dumps(command)
    assert JUDGE_KEY not in json.dumps(command)


def test_the_documents_are_one_file_an_article_its_lines_numbered(answered):
    _, requests, attempt = answered

    command = json.loads((attempt / "command.json").read_text(encoding="utf-8"))
    files = method.file_names(TASK.documents)
    numbered = form.documents(TASK)
    assert command["documents"] == {
        files[name]: len(text) for name, text in numbered.items()
    }
    context = report_request(requests)["messages"][-1]["content"]
    assert f"Source: {files['Delta Co: chips']}" in context
    assert "4: Delta Co expects its new chip to ship to customers in 2024." in context


def test_the_report_is_written_to_the_llm_instruction_and_the_question(answered):
    _, requests, attempt = answered

    asked = report_request(requests)["messages"][-1]["content"]
    custom_prompt = f"{llm_multihop_rag.SYSTEM_MESSAGE}\n\nQuestion: {TASK.question}"
    assert form.custom_prompt(TASK) == custom_prompt
    assert asked.startswith(f"{custom_prompt}\n\nContext: Source: ")
    command = json.loads((attempt / "command.json").read_text(encoding="utf-8"))
    assert command["request"]["custom_prompt"] == custom_prompt


def test_its_agent_and_planner_are_given_the_bare_question_not_the_instruction(
    answered,
):
    _, requests, attempt = answered

    (agent,) = bodies(requests, AGENT)
    (planning,) = bodies(requests, PLANNER)
    assert agent["messages"][-1] == {
        "role": "user",
        "content": f"task: {TASK.question}",
    }
    assert planning["messages"][-1]["content"].startswith(
        f'Write 3 search queries to research the following task: "{TASK.question}"'
    )
    for body in (agent, planning):
        assert llm_multihop_rag.SYSTEM_MESSAGE not in json.dumps(body)
    command = json.loads((attempt / "command.json").read_text(encoding="utf-8"))
    assert command["request"]["query"] == form.query(TASK) == TASK.question


def test_the_documents_are_removed_after_the_run(answered):
    _, _, attempt = answered

    command = json.loads((attempt / "command.json").read_text(encoding="utf-8"))
    assert not Path(command["request"]["documents"]).exists()


def test_a_web_search_is_refused_and_fails_the_task(tmp_path, monkeypatch):
    shipped = method.settings

    def with_a_web_retriever(*arguments):
        return shipped(*arguments) | {"RETRIEVER": "tavily", "TAVILY_API_KEY": "key"}

    monkeypatch.setattr(method, "settings", with_a_web_retriever)

    answer, requests, _ = answered_at(ENDPOINT, tmp_path)

    assert answer.error.startswith(
        "GPTResearcherError: GPT-Researcher tried to reach beyond the model"
    )
    assert "api.tavily.com" in answer.error
    assert method.network(answer.audit["guard_refused"])[0] == {
        "event": "socket.getaddrinfo",
        "target": "'api.tavily.com'",
    }
    assert all(path == CHAT for path, *_ in requests)


GUARDED = """
import json, socket, subprocess, sys
sys.path.insert(0, sys.argv[1])
import child
relay, allowed, other = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
refused = []
child.guard(relay, ("127.0.0.1", allowed), refused)
tried = {}
def attempt(name, action):
    try:
        action()
        tried[name] = "done"
    except PermissionError:
        tried[name] = "refused"
attempt("relay", lambda: socket.socket(socket.AF_UNIX).connect(relay))
attempt("search", lambda: socket.create_connection(("127.0.0.1", allowed)))
attempt("other port", lambda: socket.create_connection(("127.0.0.1", other)))
attempt("web name", lambda: socket.getaddrinfo("example.com", 443))
attempt("other socket", lambda: socket.socket(socket.AF_UNIX).connect(relay + "x"))
numeric = socket.NI_NUMERICHOST | socket.NI_NUMERICSERV
attempt("loopback name", lambda: socket.getnameinfo(("127.0.0.1", allowed), numeric))
attempt("web address's name", lambda: socket.getnameinfo(("192.0.2.1", 443), 0))
attempt("process", lambda: subprocess.run(["true"]))
print(json.dumps({"tried": tried, "refused": refused}))
"""


def test_the_guard_refuses_all_but_the_relays_socket_and_the_search():
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as name,
        socket.socket(socket.AF_UNIX) as relay,
        socket.create_server((LOOPBACK, 0)) as search,
        socket.create_server((LOOPBACK, 0)) as other,
    ):
        path = str(Path(name) / "relay.sock")
        relay.bind(path)
        relay.listen()
        ports = [str(server.getsockname()[1]) for server in (search, other)]
        given = [sys.executable, "-I", "-c", GUARDED, str(method.RUNNER.parent)]

        done = subprocess.run(
            [*given, path, *ports], capture_output=True, text=True, check=True
        )

    result = json.loads(done.stdout)
    assert result["tried"] == {
        "relay": "done",
        "search": "done",
        "other port": "refused",
        "web name": "refused",
        "other socket": "refused",
        "loopback name": "done",
        "web address's name": "refused",
        "process": "refused",
    }
    events = [entry["event"] for entry in result["refused"]]
    assert events == [
        "socket.connect",
        "socket.getaddrinfo",
        "socket.connect",
        "socket.getnameinfo",
        "subprocess.Popen",
    ]
    assert method.network(result["refused"]) == result["refused"][:4]


def test_the_searches_scores_are_gpt_researchers_bm25_its_pages_tokenized_once(
    multihop_rag_fillers,
):
    task = next(t for t in multihop_rag.tasks("nall") if t.id == CHIP_TASK)
    pages = form.documents(task)
    asked = [t.question for t in multihop_rag.tasks()] + SUB_QUERIES
    queries = [*asked, "Filler tides happened Alpha", "no such words", ""]
    search = child.Search(pages)
    try:
        search.serve(tokenize, 5)

        for query in queries:
            assert search.scores(query) == bm25_scores(query, list(pages.values()))
    finally:
        search.shutdown()
        search.server_close()


def test_a_call_that_fails_then_succeeds_on_its_retry_is_not_a_failure(tmp_path):
    answer, _, attempt = answered_at(ENDPOINT, tmp_path, failing={AGENT: (500, 1)})

    calls = method.read_calls(attempt / "calls.jsonl")
    assert answer.error is None
    assert answer.audit["agent"] == "News"
    assert [call["status"] for call in calls][:2] == [500, 200]
    assert answer.audit["failed_calls"] == []


@pytest.fixture(scope="module")
def agent_never_answered(tmp_path_factory):
    """The method's answer to ``TASK`` while the fake server refuses every agent call
    with a 400, which GPT-Researcher tries 10 times, about a minute of its waits."""
    folder = tmp_path_factory.mktemp("agent_never_answered")
    return answered_at(ENDPOINT, folder, failing={AGENT: (400, None)})


def test_a_call_that_never_succeeds_fails_the_task_though_gpt_researcher_carried_on(
    agent_never_answered,
):
    answer, requests, _ = agent_never_answered

    assert answer.error.startswith(
        "GPTResearcherError: 10 model calls failed and no later try of theirs "
        "succeeded, first with status 400: failing agent"
    )
    assert answer.text == ""
    assert answer.audit["agent"] == "Default Agent"
    assert [call["status"] for call in answer.audit["failed_calls"]] == [400] * 10
    assert [step for *_, step in requests][-2:] == [PLANNER, REPORT]


# Run as child.py, given its path first; loaded from it, so that its folder, where
# gpt_researcher.py would hide the library, is not on sys.path.
FAILING_SEARCH = """
import importlib.util
import sys
spec = importlib.util.spec_from_file_location("child", CHILD)
child = importlib.util.module_from_spec(spec)
spec.loader.exec_module(child)
def failing(self, query):
    raise RuntimeError("the search broke")
child.Search.search = failing
child.main(sys.argv[1])
"""


def test_a_search_that_fails_fails_the_task_though_gpt_researcher_carried_on(
    tmp_path, monkeypatch
):
    runner = tmp_path / "child_with_a_failing_search.py"
    first = f"CHILD = {str(method.RUNNER)!r}\n"
    runner.write_text(first + FAILING_SEARCH, encoding="utf-8")
    monkeypatch.setattr(method, "RUNNER", runner)

    answer, requests, _ = answered_at(ENDPOINT, tmp_path / "task")

    assert answer.error == (
        "GPTResearcherError: GPT-Researcher's search failed: a search failed: "
        "RuntimeError: the search broke"
    )
    (search,) = answer.audit["searches"]
    assert search["error"] == "RuntimeError: the search broke"
    (planning,) = bodies(requests, PLANNER)
    assert "Context:" not in planning["messages"][-1]["content"]
    assert [step for *_, step in requests] == [AGENT, PLANNER, REPORT]


def chat(**fields):
    """A chat request the relay lets through for ``CAPPED_ENDPOINT``, with ``fields``
    over its own."""
    return {
        "messages": [TEXT_MESSAGE],
        "model": MODEL,
        "seed": SEED,
        "max_completion_tokens": MAX_TOKENS,
        **fields,
    }


@contextlib.contextmanager
def serving_relay(endpoint=CAPPED_ENDPOINT, timeout=None):
    """A relay to ``endpoint`` on a socket in a short folder under ``/tmp``, each call
    waiting up to ``timeout`` seconds (``call_timeout()``'s unless given), a client of
    it, and its log."""
    with tempfile.TemporaryDirectory(dir="/tmp") as name:
        path = Path(name) / "relay.sock"
        logged = Path(name) / "calls.jsonl"
        transport = httpx.HTTPTransport(uds=str(path))
        with (
            method._relay(
                path, endpoint, logged, timeout or method.call_timeout(), None
            ),
            httpx.Client(transport=transport, base_url="http://relay") as client,
        ):
            yield client, logged


@pytest.mark.parametrize(
    "request_body",
    [
        chat(temperature=0.4),
        chat(top_p=0.9),
        chat(reasoning_effort="medium"),
        chat(model="another-model"),
        chat(seed=SEED + 1),
        chat(max_completion_tokens=MAX_TOKENS + 1),
        chat(max_tokens=MAX_TOKENS),
        chat(messages=[{"role": "user", "content": [{"type": "image_url"}]}]),
    ],
)
def test_the_relay_refuses_what_gpt_researcher_would_not_send(request_body):
    with serving_relay() as (client, logged):
        reply = client.post(CHAT, json=request_body)
        calls = method.read_calls(logged)

    assert reply.status_code == 403
    assert calls[0]["refused"]


@pytest.mark.parametrize("tokens", sorted(method.SHIPPED_MAX_TOKENS))
def test_without_max_tokens_the_relay_lets_through_each_gpt_researcher_ships(tokens):
    expected = method.expected_fields(ENDPOINT)
    allowed = method.allowed_max_tokens(ENDPOINT)
    asked = chat(max_completion_tokens=tokens)

    assert method.refusal(CHAT, asked, expected, allowed) is None
    assert (
        method.refusal(CHAT, chat(max_completion_tokens=None), expected, allowed)
        is None
    )


def test_an_endpoint_without_a_seed_is_sent_none_and_no_temperature():
    sent = method.llm_kwargs(BARE_ENDPOINT, method.call_timeout())

    assert sent == {
        "temperature": None,
        "timeout": method.call_timeout() + GRACE_SECONDS,
    }
    assert method.expected_fields(BARE_ENDPOINT) == {"model": MODEL, "seed": None}


def test_a_streamed_reply_is_logged_with_its_text_and_usage(fake_openai, monkeypatch):
    monkeypatch.setattr(fake_openai, "requests", [])
    streamed = chat(
        messages=[{"role": "system", "content": ROLE}, TEXT_MESSAGE],
        stream=True,
        stream_options={"include_usage": True},
    )

    with serving_relay() as (client, logged):
        reply = client.post(CHAT, json=streamed)
        (call,) = method.read_calls(logged)

    assert reply.headers["content-type"] == "text/event-stream"
    assert call["response"] == {
        "chunks": CHUNKS + 1,
        "content": REPORT_TEXT,
        "finish_reason": "stop",
        "usage": STEP_USAGE[REPORT],
    }
    assert (
        method.usage([call], ENDPOINT.model)[ENDPOINT.model]["tokens"]["total"]
        == (STEP_USAGE[REPORT]["total_tokens"])
    )


def test_a_call_over_its_timeout_is_answered_504_not_to_be_retried(
    fake_openai, monkeypatch
):
    monkeypatch.setattr(fake_openai, "delay", SLOW_SECONDS)
    monkeypatch.setattr(fake_openai, "requests", [])

    with serving_relay(timeout=SHORT_TIMEOUT_SECONDS) as (client, logged):
        reply = client.post(CHAT, json=chat())
        calls = method.read_calls(logged)

    assert reply.status_code == 504
    assert reply.headers["x-should-retry"] == "false"
    assert [call["status"] for call in calls] == [504]


def test_each_call_may_take_what_litellm_gives_the_other_methods_calls(monkeypatch):
    monkeypatch.setattr(litellm, "request_timeout_explicitly_set", False)
    monkeypatch.setattr(litellm, "request_timeout", LITELLM_UNSET_TIMEOUT_SECONDS)
    unset = method.call_timeout()
    monkeypatch.setattr(litellm, "request_timeout", LONG_REQUEST_TIMEOUT_SECONDS)

    assert unset == LITELLM_COMPLETION_TIMEOUT_SECONDS
    assert method.call_timeout() == LONG_REQUEST_TIMEOUT_SECONDS


def test_gpt_researchers_waits_outlast_the_relays(answered):
    _, _, attempt = answered

    command = json.loads((attempt / "command.json").read_text(encoding="utf-8"))
    past = method.call_timeout() + GRACE_SECONDS
    assert float(command["environment"]["set"]["LLM_TIMEOUT"]) == past
    assert command["request"]["llm_kwargs"]["timeout"] == past


def test_a_model_without_a_base_url_is_refused_unless_openais(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", JUDGE_KEY)

    answer = method.answer(
        TASK, Endpoint(f"hosted_vllm/{MODEL}"), tmp_path, benchmark="multihop-rag"
    )
    called = method.resolved(Endpoint("openai/gpt-4.1-mini"))

    assert answer.error.startswith(
        f"GPTResearcherError: hosted_vllm/{MODEL} needs a base URL"
    )
    assert not (tmp_path / "gpt-researcher").exists()
    assert (called.base_url, called.api_key) == (method.DEFAULT_BASE_URL, JUDGE_KEY)


def test_a_cancelled_run_starts_no_process(fake_openai, tmp_path, monkeypatch):
    monkeypatch.setattr(fake_openai, "requests", [])
    cancel = threading.Event()
    cancel.set()

    answer = method.answer(
        TASK, ENDPOINT, tmp_path, cancel=cancel, benchmark="multihop-rag"
    )

    assert answer.error == f"GPTResearcherError: {method.CANCELLED}"
    assert answer.usage == {}
    assert fake_openai.requests == []


@pytest.mark.parametrize(
    "benchmark",
    [name for name in run.benchmark_choices() if not name.startswith("multihop-rag")],
)
def test_run_refuses_every_benchmark_but_multihop_rag(benchmark, tmp_path):
    with pytest.raises(
        SystemExit, match="^gpt-researcher is connected only to multihop-rag, not "
    ):
        run.main(
            [
                f"--benchmark={benchmark}",
                "--method=gpt-researcher",
                f"--model={ENDPOINT.model}",
                f"--runs-dir={tmp_path / 'runs'}",
            ]
        )

    assert not (tmp_path / "runs").exists()


def parsing_and_judging(body):
    """Luna's reply to a request of the parse, the lines ``CITING_REPLY`` cites, or of
    the judge, correct."""
    schema = body["response_format"]["json_schema"]["name"]
    if schema == "Citations":
        return json.dumps({"ranges": CITED_RANGES})
    return json.dumps({"verdict": "correct"})


def test_a_multihop_rag_report_is_parsed_and_scored_on_exactly_the_lines_it_cites(
    multihop_rag_downloads, tmp_path, monkeypatch
):
    monkeypatch.setattr(FAKE_OPENAI, "requests", [])
    monkeypatch.setattr(FAKE_OPENAI, "judge", parsing_and_judging)
    monkeypatch.setattr(FAKE_OPENAI, "report", CITING_REPLY)
    monkeypatch.setenv("OPENAI_BASE_URL", BASE_URL)
    monkeypatch.setenv("OPENAI_API_KEY", JUDGE_KEY)
    monkeypatch.setattr(run, "DOTENV", tmp_path / ".env")
    ids = tmp_path / "ids.txt"
    ids.write_text(f"{CHIP_TASK}\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"

    run.main(
        [
            "--benchmark=multihop-rag",
            "--method=gpt-researcher",
            f"--model={ENDPOINT.model}",
            f"--base-url={BASE_URL}",
            f"--runs-dir={runs_dir}",
            f"--ids={ids}",
        ]
    )
    folder = runs_dir / "multihop-rag" / "gpt-researcher" / safe_name(ENDPOINT.model)
    score.main([str(folder)])

    task = next(t for t in multihop_rag.tasks() if t.id == CHIP_TASK)
    answer = json.loads((folder / CHIP_TASK / "answer.json").read_text())
    verdict = json.loads((folder / CHIP_TASK / "verdict.json").read_text())
    assert task.gold["evidence_lines"] == [5, 13]
    assert answer["error"] is None
    assert answer["text"] == CITING_REPLY
    assert json.loads(answer["answer_parsed"]) == {
        "answer": CITING_REPLY,
        "lines": [5, 13, 14],
    }
    assert verdict["metrics"] == {
        "ans": 1,
        "evid": 1,
        "joint": 1,
        "citation_recall": 1.0,
        "citation_precision": pytest.approx(2 / 3),
        "citation_f1": pytest.approx(0.8),
    }
    judged = [body for _, _, body, step in FAKE_OPENAI.requests if step is None]
    parse, verdict_request = judged
    assert CITING_REPLY in parse["messages"][-1]["content"]
    assert "seed" not in parse and "seed" not in verdict_request


def test_versions_name_the_installed_gpt_researcher_and_its_client():
    assert method.versions() == {
        name: importlib.metadata.version(name)
        for name in ("gpt-researcher", "langchain-openai")
    }


@pytest.mark.live
def test_a_real_model_answers_from_the_articles_citing_their_lines(tmp_path):
    key = os.environ.get("OPENAI_API_KEY") or dotenv.dotenv_values(DOTENV).get(
        "OPENAI_API_KEY"
    )
    if not key:
        pytest.skip("OPENAI_API_KEY is not set")
    endpoint = Endpoint("openai/gpt-4.1-mini", api_key=key)

    answer = method.answer(TASK, endpoint, tmp_path, benchmark="multihop-rag")

    assert answer.error is None
    assert "Delta" in answer.text
    assert answer.usage[endpoint.model]["tokens"]["total"] > 0
