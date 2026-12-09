import contextlib
import http.server
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import litellm
import pytest

from demo_evals import run
from demo_evals.core import Endpoint, Task
from demo_evals.methods.openhands import multihop_rag as form
from demo_evals.methods.openhands import openhands as method

LOOPBACK = "127.0.0.1"
MODEL = "test-model"
KEY, JUDGE_KEY = "test-key", "judge-key"
SEED, MAX_TOKENS = 7, 512
SHIPPED_CAP = 16_384
CHAT, RESPONSES = "/v1/chat/completions", "/v1/responses"
CHAT_USAGE = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
RESPONSES_USAGE = {
    "input_tokens": 1000,
    "input_tokens_details": {"cached_tokens": 900},
    "output_tokens": 50,
    "output_tokens_details": {"reasoning_tokens": 40},
    "total_tokens": 1050,
}
FINAL = "Delta Co expects its new chip to ship in 2024 (line 4)."
TASK = Task(
    id="chips",
    question="Which company expects its new chip to ship in 2024?",
    instructions="",
    documents={
        "Alpha": "[DOC] Alpha | Wire | 2023-10-01\nAlpha Corp opened a factory.",
        "Delta Co: chips": "[DOC] Delta Co: chips | Herald | 2023-12-24\nProfits rose."
        "\nDelta Co expects its new chip to ship to customers in 2024.",
    },
    gold="GOLD-ANSWER",
    metadata={"label": "GOLD-LABEL"},
)
SAMPLING = ("temperature", "top_p", "top_k", "presence_penalty", "frequency_penalty")
SLOW_SECONDS = 2
SHORT_TIMEOUT_SECONDS = 1
CANCEL_AFTER_SECONDS = 1.5
WAIT_FOREVER_SECONDS = 600
QUIT_SECONDS = 30
SECRET = "the-tasks-secret"


def tool_call(name, arguments, number):
    """A model's message that calls the tool ``name`` with ``arguments``, its call
    numbered ``number``, and its finish reason."""
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{number}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }
    return message, "tool_calls"


class FakeOpenAI(http.server.ThreadingHTTPServer):
    """A fake OpenAI-compatible server on a free local port: a chat completion is
    answered with the next of ``steps``, each a tool call ``(name, arguments)``, the
    last again once they run out, or with the message ``FINAL`` when there are none; a
    Responses API request with a message and ``RESPONSES_USAGE``; each after ``delay``
    seconds. It keeps each request's path, headers and body in ``requests``, and calls
    ``on_request`` with each."""

    daemon_threads = True

    def __init__(self):
        super().__init__((LOOPBACK, 0), FakeOpenAIHandler)
        self.lock = threading.Lock()
        self.requests, self.steps, self.delay = [], [], 0
        self.on_request = None

    def answer(self, path, headers, body):
        with self.lock:
            self.requests.append({"path": path, "headers": headers, "body": body})
            number = len(self.requests)
        if self.on_request:
            self.on_request(number)
        if path == RESPONSES:
            text = {"type": "output_text", "text": FINAL, "annotations": []}
            output = {"type": "message", "id": "msg_1", "role": "assistant"}
            return {
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": body["model"],
                "output": [output | {"status": "completed", "content": [text]}],
                "usage": RESPONSES_USAGE,
            }
        if self.steps:
            name, arguments = self.steps[min(number, len(self.steps)) - 1]
            message, finished = tool_call(name, arguments, number)
        else:
            message, finished = {"role": "assistant", "content": FINAL}, "stop"
        choice = {"index": 0, "message": message, "finish_reason": finished}
        return {
            "id": f"chatcmpl-{number}",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [choice],
            "usage": CHAT_USAGE,
        }


class FakeOpenAIHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = self.server.answer(self.path, dict(self.headers), body)
        time.sleep(self.server.delay)
        data = json.dumps(reply).encode()
        with contextlib.suppress(OSError):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def log_message(self, *args):
        pass


FAKE_OPENAI = FakeOpenAI()
BASE_URL = f"http://{LOOPBACK}:{FAKE_OPENAI.server_port}/v1"
ENDPOINT = Endpoint(f"hosted_vllm/{MODEL}", BASE_URL, KEY, SEED)
UNSEEDED = Endpoint(f"hosted_vllm/{MODEL}", BASE_URL, KEY)
CAPPED = Endpoint(f"hosted_vllm/{MODEL}", BASE_URL, KEY, SEED, MAX_TOKENS)


@pytest.fixture(scope="module", autouse=True)
def fake_openai():
    threading.Thread(target=FAKE_OPENAI.serve_forever, daemon=True).start()
    yield FAKE_OPENAI
    FAKE_OPENAI.shutdown()
    FAKE_OPENAI.server_close()


@pytest.fixture
def serve(monkeypatch):
    """Sets the fake server's tool calls and delay for one test; it forgets the
    requests of the tests before."""
    monkeypatch.setattr(FAKE_OPENAI, "requests", [])

    def replying(*steps, delay=0, on_request=None):
        monkeypatch.setattr(FAKE_OPENAI, "steps", list(steps))
        monkeypatch.setattr(FAKE_OPENAI, "delay", delay)
        monkeypatch.setattr(FAKE_OPENAI, "on_request", on_request)
        return FAKE_OPENAI

    return replying


def chat(**fields):
    """A chat completion as OpenHands sends it for ``ENDPOINT``, with ``fields`` over
    its own; a field given as ``None`` is left out."""
    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are OpenHands."}],
            },
            {"role": "user", "content": [{"type": "text", "text": TASK.question}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "arguments": '{"command": "ls"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "terminal",
                "content": [{"type": "text", "text": "Alpha.txt"}],
            },
        ],
        "tools": [{"type": "function", "function": {"name": "terminal"}}],
        "seed": SEED,
        "max_completion_tokens": SHIPPED_CAP,
        "prompt_cache_key": "a-conversation",
    }
    return {name: value for name, value in (body | fields).items() if value is not None}


def responses(**fields):
    """A Responses API request as OpenHands sends it to a reasoning model of OpenAI's
    for ``UNSEEDED``, with ``fields`` over its own; a field given as ``None`` is left
    out."""
    body = {
        "model": MODEL,
        "instructions": "You are OpenHands.",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": TASK.question}],
            }
        ],
        "tools": [{"type": "function", "name": "terminal"}],
        "tool_choice": "auto",
        "include": ["reasoning.encrypted_content"],
        "store": False,
        "max_output_tokens": SHIPPED_CAP,
        "reasoning": {"effort": "high"},
        "prompt_cache_key": "a-conversation",
    }
    return {name: value for name, value in (body | fields).items() if value is not None}


@contextlib.contextmanager
def serving_relay(endpoint=ENDPOINT, timeout=None, secret=SECRET):
    """A relay to ``endpoint`` on a socket in a short folder under ``/tmp``, each call
    waiting up to ``timeout`` seconds (``call_timeout()``'s unless given), a client of
    it that sends ``secret`` as the task's, and its log."""
    with tempfile.TemporaryDirectory(dir="/tmp") as name:
        path = Path(name) / "relay.sock"
        logged = Path(name) / "calls.jsonl"
        transport = httpx.HTTPTransport(uds=str(path))
        headers = {method.SECRET_HEADER: secret}
        waits = timeout or method.call_timeout()
        with (
            method._relay(path, endpoint, logged, SECRET, waits, None),
            httpx.Client(
                transport=transport, base_url="http://relay", headers=headers
            ) as client,
        ):
            yield client, logged


def test_the_relay_sends_on_a_chat_completion_as_openhands_sends_it(serve):
    server = serve()

    with serving_relay() as (client, logged):
        reply = client.post(CHAT, json=chat())
        (call,) = method.read_calls(logged)

    assert reply.status_code == 200
    (sent,) = server.requests
    assert (sent["path"], sent["body"]) == (CHAT, chat())
    assert sent["headers"]["Authorization"] == f"Bearer {KEY}"
    assert method.SECRET_HEADER.lower() not in map(str.lower, sent["headers"])
    assert (call["refused"], call["request"]) == (None, chat())


def test_the_relay_sends_on_openhands_own_reasoning_effort_on_either_api(serve):
    server = serve()

    with serving_relay(UNSEEDED) as (client, _):
        replies = [
            client.post(CHAT, json=chat(seed=None, reasoning_effort="high")),
            client.post(RESPONSES, json=responses()),
        ]

    assert [reply.status_code for reply in replies] == [200, 200]
    assert [sent["path"] for sent in server.requests] == [CHAT, RESPONSES]
    assert server.requests[0]["body"]["reasoning_effort"] == "high"
    assert server.requests[1]["body"]["reasoning"] == {"effort": "high"}


@pytest.mark.parametrize(
    ("path", "body", "endpoint"),
    [
        *[(CHAT, chat(**{name: 0.5}), ENDPOINT) for name in SAMPLING],
        *[(RESPONSES, responses(**{name: 0.5}), UNSEEDED) for name in SAMPLING],
        (CHAT, chat(stream=True), ENDPOINT),
        (CHAT, chat(max_tokens=MAX_TOKENS), ENDPOINT),
        (CHAT, chat(model="another-model"), ENDPOINT),
        (CHAT, chat(seed=SEED + 1), ENDPOINT),
        (CHAT, chat(seed=None), ENDPOINT),
        (CHAT, chat(), UNSEEDED),
        (CHAT, chat(reasoning_effort="low"), ENDPOINT),
        (CHAT, chat(max_completion_tokens=SHIPPED_CAP + 1), ENDPOINT),
        (CHAT, chat(messages=None), ENDPOINT),
        (RESPONSES, responses(reasoning={"effort": "medium"}), UNSEEDED),
        (
            RESPONSES,
            responses(reasoning={"effort": "high", "summary": "auto"}),
            UNSEEDED,
        ),
        (RESPONSES, responses(), ENDPOINT),
        ("/v1/completions", {"model": MODEL, "prompt": TASK.question}, ENDPOINT),
    ],
)
def test_the_relay_refuses_what_openhands_does_not_send(serve, path, body, endpoint):
    server = serve()

    with serving_relay(endpoint) as (client, logged):
        reply = client.post(path, json=body)
        (call,) = method.read_calls(logged)

    assert reply.status_code == 403
    assert call["refused"]
    assert server.requests == []


def test_a_run_with_a_seed_is_told_the_responses_api_takes_none(serve):
    serve()

    with serving_relay(ENDPOINT) as (client, logged):
        client.post(RESPONSES, json=responses())
        (call,) = method.read_calls(logged)

    assert call["refused"] == (
        "the Responses API takes no seed and the run has one: run it without one"
    )


def test_a_runs_max_tokens_is_the_only_cap_let_through(serve):
    serve()

    with serving_relay(CAPPED) as (client, _):
        statuses = [
            client.post(CHAT, json=chat(max_completion_tokens=tokens)).status_code
            for tokens in (MAX_TOKENS, SHIPPED_CAP, None)
        ]

    assert statuses == [200, 403, 403]


def test_a_request_without_the_tasks_secret_is_refused(serve):
    server = serve()

    with serving_relay(secret="not-the-tasks") as (client, logged):
        reply = client.post(CHAT, json=chat())
        (call,) = method.read_calls(logged)

    assert reply.status_code == 403
    assert method.SECRET_HEADER in call["refused"]
    assert server.requests == []


def test_a_call_over_its_timeout_is_answered_504(serve):
    serve(delay=SLOW_SECONDS)

    with serving_relay(timeout=SHORT_TIMEOUT_SECONDS) as (client, logged):
        reply = client.post(CHAT, json=chat())
        calls = method.read_calls(logged)

    assert reply.status_code == 504
    assert [call["status"] for call in calls] == [504]


def test_usage_sums_the_tokens_of_chat_and_responses_replies_and_prices_them():
    calls = [
        {"refused": None, "response": {"usage": CHAT_USAGE}},
        {"refused": None, "response": {"usage": RESPONSES_USAGE}},
        {"refused": "a sampling parameter", "response": {"error": {}}},
    ]

    used = method.usage(calls, "openai/gpt-6-luna")["openai/gpt-6-luna"]

    assert used["tokens"] == {"prompt": 1100, "completion": 60, "total": 1160}
    assert used["calls"] == 2
    prices = litellm.cost_per_token(
        model="openai/gpt-6-luna", prompt_tokens=1100, completion_tokens=60
    )
    assert used["usd"] == pytest.approx(sum(prices))


@pytest.mark.parametrize(
    ("tool_name", "action", "outside"),
    [
        ("terminal", {"command": "grep -rn 'Delta Co' ."}, []),
        ("terminal", {"command": "cat WORK/Alpha.txt 2>/dev/null"}, []),
        ("terminal", {"command": "cat /etc/passwd | head"}, ["/etc/passwd"]),
        (
            "terminal",
            {"command": "ls ../ && cat ~/.ssh/id_rsa"},
            ["../", "~/.ssh/id_rsa"],
        ),
        ("terminal", {"command": "echo $((4 / 2))"}, []),
        ("terminal", {"command": "curl -s https://example.com/a/b"}, []),
        ("file_editor", {"command": "view", "path": "WORK/Alpha.txt"}, []),
        (
            "file_editor",
            {"command": "create", "path": "/tmp/notes.txt"},
            ["/tmp/notes.txt"],
        ),
        ("task_tracker", {"command": "plan", "task_list": []}, []),
    ],
)
def test_outside_paths_are_those_a_call_names_beyond_the_working_folder(
    tmp_path, tool_name, action, outside
):
    work = tmp_path / "work"
    given = json.loads(json.dumps(action).replace("WORK", str(work)))

    assert method.outside_paths(tool_name, given, work) == outside


def test_the_working_folder_counts_as_inside_by_its_resolved_path_too(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    action = {"command": "view", "path": str(tmp_path / "real" / "Alpha.txt")}

    assert method.outside_paths("file_editor", action, tmp_path / "link") == []


@pytest.mark.parametrize(
    "command",
    [
        "curl -s https://example.com",
        "wget example.com/file",
        "python3 -c 'import requests; requests.get(\"x\")'",
        "python3 -c 'import urllib.request'",
        "pip install beautifulsoup4",
        "uv pip install httpx",
        "git clone some/repo",
        "nc -l 8080",
        "cat notes.txt | grep http://",
    ],
)
def test_a_command_that_looks_like_network_use_is_flagged(command):
    assert method.NETWORK.search(command)


@pytest.mark.parametrize(
    "command",
    ["grep -rn 'Delta Co' .", "nl -ba Alpha.txt", "find . -name '*.txt'", "wc -l *"],
)
def test_a_command_reading_the_documents_is_not_flagged(command):
    assert not method.NETWORK.search(command)


# OpenHands' process faked at its boundary, acting as BEHAVIOR (the test's file) says.
FAKE_OPENHANDS = """
import json, os, subprocess, sys, time
from pathlib import Path
import httpx
behavior = json.loads(Path(BEHAVIOR).read_text())
request = json.loads(Path(sys.argv[1]).read_text())
transport = httpx.HTTPTransport(uds=request["socket"])
with httpx.Client(transport=transport, base_url="http://relay", timeout=60) as relay:
    statuses = [
        relay.post(path, json=body, headers=request["headers"]).status_code
        for path, body in behavior["calls"]
    ]
saved = Path(request["persistence"], "conversation-id")
(saved / "events").mkdir(parents=True)
state = {"agent": {"llm": {"extra_headers": request["headers"]}}}
(saved / "base_state.json").write_text(json.dumps(state))
for number, event in enumerate(behavior["events"]):
    text = json.dumps(event).replace("WORK", request["workspace"])
    (saved / "events" / f"event-{number:05d}-id.json").write_text(text)
seen = {
    "environment": dict(os.environ),
    "workspace": sorted(os.listdir(request["workspace"])),
    "request": request,
    "statuses": statuses,
}
Path(request["out"], "seen.json").write_text(json.dumps(seen))
for argv in behavior["left_running"]:
    subprocess.Popen(argv, start_new_session=True)
time.sleep(behavior["wait"])
if behavior["result"] is not None:
    Path(request["out"], "result.json").write_text(json.dumps(behavior["result"]))
sys.stderr.write("FIRST\\nthe fake's last words\\n")
sys.exit(behavior["exit"])
"""
FINISHED = {"response": FINAL, "status": "finished", "error": None}


def action(tool_name, reply, **fields):
    """An agent's tool call as OpenHands saves it, made in its model reply ``reply``."""
    return {
        "kind": "ActionEvent",
        "source": "agent",
        "tool_name": tool_name,
        "llm_response_id": reply,
        "action": fields,
    }


EVENTS = [
    {"kind": "SystemPromptEvent", "source": "agent"},
    {"kind": "MessageEvent", "source": "user", "llm_response_id": None},
    action("terminal", "reply-1", command="grep -rln 'new chip' ."),
    action("terminal", "reply-1", command="curl -s https://example.com"),
    action("terminal", "reply-2", command="cat /etc/hostname 2>/dev/null"),
    {"kind": "ObservationEvent", "source": "environment", "tool_name": "terminal"},
    {"kind": "Condensation", "source": "environment"},
    action("file_editor", "reply-3", command="view", path="WORK/Delta_Co_chips.txt"),
    action("file_editor", "reply-3", command="view", path="/home/someone/notes.txt"),
    {"kind": "AgentErrorEvent", "source": "agent", "error": "bad arguments"},
    action("finish", "reply-4", message=FINAL),
]


def answered_by_a_fake(
    tmp_path,
    monkeypatch,
    *,
    calls=(),
    events=EVENTS,
    result=FINISHED,
    left_running=(),
    wait=0,
    exit_status=0,
    endpoint=ENDPOINT,
    cancel=None,
    relative=False,
):
    """The method's answer to ``TASK`` as MultiHop-RAG asks it at ``endpoint``, its
    OpenHands process the fake, behaving as told, and the attempt folder; with
    ``relative``, the task folder is given relative to the working directory, as a run
    with a relative runs folder gives it."""
    behavior = tmp_path / "behavior.json"
    behavior.write_text(
        json.dumps(
            {
                "calls": list(calls),
                "events": list(events),
                "result": result,
                "left_running": list(left_running),
                "wait": wait,
                "exit": exit_status,
            }
        )
    )
    runner = tmp_path / "fake_openhands.py"
    runner.write_text(f"BEHAVIOR = {str(behavior)!r}\n{FAKE_OPENHANDS}")
    monkeypatch.setattr(method, "PYTHON", Path(sys.executable))
    monkeypatch.setattr(method, "RUNNER", runner)
    folder = tmp_path / "task"
    if relative:
        monkeypatch.chdir(tmp_path)
    given = folder.relative_to(tmp_path) if relative else folder
    answer = method.answer(
        TASK, endpoint, given, cancel=cancel, benchmark="multihop-rag"
    )
    return answer, folder / "openhands" / "1"


def seen(attempt):
    """What the fake was given, as it recorded it."""
    return json.loads((attempt / "out" / "seen.json").read_text())


def marker_of(attempt):
    command = json.loads((attempt / "command.json").read_text())
    return command["environment"]["set"][method.MARKER_VARIABLE]


def running_with(marker):
    """The ids of the processes whose environment holds the task's ``marker``."""
    wanted = f"{method.MARKER_VARIABLE}={marker}".encode()
    found = []
    for environ in Path("/proc").glob("[0-9]*/environ"):
        with contextlib.suppress(OSError):
            if wanted in environ.read_bytes().split(b"\0"):
                found.append(int(environ.parent.name))
    return found


def test_the_answer_is_the_final_response_and_usage_counts_every_call_sent_on(
    serve, tmp_path, monkeypatch
):
    serve()

    answer, _ = answered_by_a_fake(
        tmp_path,
        monkeypatch,
        calls=[(CHAT, chat(seed=None)), (RESPONSES, responses())],
        endpoint=UNSEEDED,
    )

    assert answer.error is None
    assert answer.text == FINAL
    assert answer.quotes == []
    used = answer.usage[UNSEEDED.model]
    assert used["tokens"] == {"prompt": 1100, "completion": 60, "total": 1160}
    assert (used["calls"], answer.audit["model_calls"]) == (2, 2)
    assert answer.audit["refused_calls"] == 0


def test_the_audit_reads_what_the_agent_did_from_its_saved_conversation(
    serve, tmp_path, monkeypatch
):
    serve()

    answer, _ = answered_by_a_fake(tmp_path, monkeypatch, calls=[(CHAT, chat())])

    audit = answer.audit
    assert (audit["status"], audit["steps"], audit["condensations"]) == (
        "finished",
        4,
        1,
    )
    assert audit["tool_calls"] == {"terminal": 3, "file_editor": 2, "finish": 1}
    assert audit["terminal_commands"] == [
        "grep -rln 'new chip' .",
        "curl -s https://example.com",
        "cat /etc/hostname 2>/dev/null",
    ]
    assert audit["network_commands"] == ["curl -s https://example.com"]
    assert audit["outside_paths"] == [
        {
            "tool_name": "terminal",
            "command": "cat /etc/hostname 2>/dev/null",
            "paths": ["/etc/hostname"],
        },
        {
            "tool_name": "file_editor",
            "command": "view",
            "paths": ["/home/someone/notes.txt"],
        },
    ]
    assert audit["counts"] == {"network_commands": 1, "outside_paths": 2}
    assert (audit["errors"], audit["agent_errors"]) == ([], 1)


def test_the_audit_shows_what_each_call_carried_but_its_content(
    serve, tmp_path, monkeypatch
):
    serve()

    answer, _ = answered_by_a_fake(
        tmp_path,
        monkeypatch,
        calls=[(RESPONSES, responses()), (RESPONSES, responses())],
        endpoint=UNSEEDED,
    )

    assert answer.audit["call_settings"] == [
        {
            "path": RESPONSES,
            "model": MODEL,
            "tool_choice": "auto",
            "include": ["reasoning.encrypted_content"],
            "store": False,
            "max_output_tokens": SHIPPED_CAP,
            "reasoning": {"effort": "high"},
            "prompt_cache_key": "a-conversation",
            "calls": 2,
        }
    ]
    assert answer.usage[UNSEEDED.model]["tokens"]["prompt"] == 2000


def test_a_call_the_relay_refused_fails_the_task(serve, tmp_path, monkeypatch):
    server = serve()

    answer, attempt = answered_by_a_fake(
        tmp_path, monkeypatch, calls=[(CHAT, chat(temperature=0.2))]
    )

    assert answer.text == ""
    assert answer.error == (
        "OpenHandsError: the relay refused 1 calls: the request has fields OpenHands "
        "does not send: ['temperature']"
    )
    assert seen(attempt)["statuses"] == [403]
    assert server.requests == []


@pytest.mark.parametrize(
    ("result", "events", "error"),
    [
        (
            {"response": "", "status": "stuck", "error": None},
            EVENTS,
            "the conversation ended stuck, not finished",
        ),
        (
            {"response": "", "status": "error", "error": None},
            [
                {
                    "kind": "ConversationErrorEvent",
                    "code": "MaxIterationsReached",
                    "detail": "Agent reached maximum iterations limit (500).",
                }
            ],
            (
                "the conversation ended error, not finished: MaxIterationsReached: "
                "Agent reached maximum iterations limit (500)."
            ),
        ),
        (
            {"response": "", "status": "error", "error": "ConversationRunError: 400"},
            EVENTS,
            "ConversationRunError: 400",
        ),
        (
            {"response": " ", "status": "finished", "error": None},
            EVENTS,
            "OpenHands gave no final response: ' '",
        ),
    ],
)
def test_a_conversation_that_did_not_finish_with_a_response_fails_the_task(
    serve, tmp_path, monkeypatch, result, events, error
):
    serve()

    answer, _ = answered_by_a_fake(tmp_path, monkeypatch, result=result, events=events)

    assert answer.text == ""
    assert answer.error == f"OpenHandsError: {error}"


@pytest.mark.parametrize(
    ("exit_status", "error"),
    [
        (0, "the OpenHands process gave no result: FIRST | the fake's last words"),
        (
            3,
            "the OpenHands process exited with status 3: FIRST | the fake's last words",
        ),
    ],
)
def test_a_process_without_a_result_fails_the_task_saying_its_last_words(
    serve, tmp_path, monkeypatch, exit_status, error
):
    serve()

    answer, _ = answered_by_a_fake(
        tmp_path, monkeypatch, result=None, exit_status=exit_status
    )

    assert answer.error == f"OpenHandsError: {error}"
    assert answer.audit["terminal_commands"]


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="reads /proc")
def test_what_the_process_left_running_is_killed_and_counted(
    serve, tmp_path, monkeypatch
):
    serve()

    answer, attempt = answered_by_a_fake(
        tmp_path, monkeypatch, left_running=[["sleep", str(WAIT_FOREVER_SECONDS)]]
    )

    assert answer.error is None
    assert answer.audit["leftover_processes_killed"] == 1
    assert running_with(marker_of(attempt)) == []


def test_the_working_folder_holds_only_the_documents_and_is_removed_after(
    serve, tmp_path, monkeypatch
):
    serve()

    _, attempt = answered_by_a_fake(tmp_path, monkeypatch)

    given = seen(attempt)
    files = method.file_names(TASK.documents)
    assert given["workspace"] == sorted(files.values())
    command = json.loads((attempt / "command.json").read_text())
    assert command["documents"] == {
        files[name]: len(text) for name, text in form.documents(TASK).items()
    }
    assert given["request"]["prompt"] == form.prompt(TASK)
    assert not Path(given["request"]["workspace"]).parent.exists()


# A run's key, another secret and a proxy, none of which the process may be given.
PLANTED = {
    "OPENAI_API_KEY": JUDGE_KEY,
    "SOME_SERVICE_TOKEN": "a-token-never-given",
    "HTTPS_PROXY": "http://proxy.invalid:3128",
}


def test_none_of_the_runs_keys_or_other_variables_reach_the_process(
    serve, tmp_path, monkeypatch
):
    serve()
    for name, value in PLANTED.items():
        monkeypatch.setenv(name, value)

    _, attempt = answered_by_a_fake(tmp_path, monkeypatch)

    environment = seen(attempt)["environment"]
    root = Path(seen(attempt)["request"]["workspace"]).parent
    expected = method.environment(method.settings(root, marker_of(attempt)))
    assert {name: environment[name] for name in expected} == expected
    assert not set(PLANTED) & set(environment)
    assert not any(value in json.dumps(environment) for value in PLANTED.values())
    assert environment["HOME"] == str(root / "home")


def test_the_relay_secret_is_in_no_file_of_the_attempt(serve, tmp_path, monkeypatch):
    serve()

    _, attempt = answered_by_a_fake(tmp_path, monkeypatch)

    given = seen(attempt)["request"]["headers"]
    state = json.loads(
        (
            attempt / "out" / "conversation" / "conversation-id" / "base_state.json"
        ).read_text()
    )
    assert given == {method.SECRET_HEADER: method.REDACTED}
    assert state["agent"]["llm"]["extra_headers"] == given
    assert (
        "headers" not in json.loads((attempt / "command.json").read_text())["request"]
    )


def test_a_cancel_kills_the_process_and_returns_without_its_answer(
    serve, tmp_path, monkeypatch
):
    serve()
    cancel = threading.Event()
    threading.Timer(CANCEL_AFTER_SECONDS, cancel.set).start()
    start = time.monotonic()

    answer, attempt = answered_by_a_fake(
        tmp_path, monkeypatch, wait=WAIT_FOREVER_SECONDS, cancel=cancel
    )

    assert time.monotonic() - start < QUIT_SECONDS
    assert answer.error == f"OpenHandsError: {method.CANCELLED}"
    assert running_with(marker_of(attempt)) == []


def test_a_cancelled_run_starts_nothing(serve, tmp_path, monkeypatch):
    monkeypatch.setattr(method, "PYTHON", Path(sys.executable))
    server = serve()
    cancel = threading.Event()
    cancel.set()

    answer = method.answer(
        TASK, ENDPOINT, tmp_path, cancel=cancel, benchmark="multihop-rag"
    )

    assert answer.error == f"OpenHandsError: {method.CANCELLED}"
    assert (answer.usage, answer.audit) == ({}, None)
    assert server.requests == []
    assert not (tmp_path / "openhands").exists()


def test_a_missing_environment_fails_the_task_naming_the_command_to_make_it(
    serve, tmp_path, monkeypatch
):
    server = serve()
    missing = tmp_path / "envs" / "openhands" / ".venv" / "bin" / "python"
    monkeypatch.setattr(method, "PYTHON", missing)

    answer = method.answer(TASK, ENDPOINT, tmp_path, benchmark="multihop-rag")

    assert answer.error == (
        f"OpenHandsError: the OpenHands environment is missing ({missing}): run "
        "`uv sync --project envs/openhands`"
    )
    assert answer.audit is None
    assert server.requests == []
    assert not (tmp_path / "openhands").exists()


def test_a_task_folder_given_relative_to_the_working_directory_works(
    serve, tmp_path, monkeypatch
):
    serve()

    answer, attempt = answered_by_a_fake(tmp_path, monkeypatch, relative=True)

    assert answer.error is None
    assert answer.text == FINAL
    assert (attempt / "out" / "result.json").is_file()


def test_each_attempt_logs_to_a_folder_of_its_own(serve, tmp_path, monkeypatch):
    serve()

    answered_by_a_fake(tmp_path, monkeypatch)
    answered_by_a_fake(tmp_path, monkeypatch)

    attempts = sorted(path.name for path in (tmp_path / "task" / "openhands").iterdir())
    assert attempts == ["1", "2"]


def test_a_model_without_a_base_url_is_refused_unless_openais(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", JUDGE_KEY)

    answer = method.answer(
        TASK, Endpoint(f"hosted_vllm/{MODEL}"), tmp_path, benchmark="multihop-rag"
    )
    called = method.resolved(Endpoint("openai/gpt-6-luna"))

    assert answer.error.startswith(
        f"OpenHandsError: hosted_vllm/{MODEL} needs a base URL"
    )
    assert (called.base_url, called.api_key) == (method.DEFAULT_BASE_URL, JUDGE_KEY)


@pytest.mark.parametrize(
    "benchmark",
    [name for name in run.benchmark_choices() if not name.startswith("multihop-rag")],
)
def test_run_refuses_every_benchmark_but_multihop_rag(benchmark, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DOTENV", tmp_path / ".env")

    with pytest.raises(
        SystemExit, match="^openhands is connected only to multihop-rag, not "
    ):
        run.main(
            [
                f"--benchmark={benchmark}",
                "--method=openhands",
                f"--model={ENDPOINT.model}",
                f"--runs-dir={tmp_path / 'runs'}",
            ]
        )

    assert not (tmp_path / "runs").exists()


def test_versions_name_the_openhands_environments_packages_none_when_missing(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(method, "ENVIRONMENT", tmp_path)

    assert method.versions() == {
        "openhands-sdk": None,
        "openhands-tools": None,
        "litellm": None,
    }


REAL = pytest.mark.skipif(
    not method.PYTHON.is_file(),
    reason="the OpenHands environment is missing: uv sync --project envs/openhands",
)
LOOK = ("terminal", {"command": "grep -rn 'new chip' .", "summary": "search"})
LOOKS_ONLINE = (
    "terminal",
    {"command": "echo 'curl is not run' > /dev/null", "summary": "echo"},
)
FINISH = ("finish", {"message": FINAL})
WAIT = ("terminal", {"command": f"sleep {WAIT_FOREVER_SECONDS}", "summary": "wait"})


@pytest.fixture(scope="module")
def openhands_answered(tmp_path_factory):
    """Real OpenHands' answer to ``TASK`` at ``ENDPOINT``, the fake server's model
    searching, running a command that names curl, then finishing; with the requests the
    fake server got and the attempt folder."""
    folder = tmp_path_factory.mktemp("openhands")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(FAKE_OPENAI, "requests", [])
        patch.setattr(FAKE_OPENAI, "steps", [LOOK, LOOKS_ONLINE, FINISH])
        answer = method.answer(TASK, ENDPOINT, folder, benchmark="multihop-rag")
        return answer, FAKE_OPENAI.requests, folder / "openhands" / "1"


@REAL
def test_real_openhands_answers_with_its_finish_message_through_the_relay(
    openhands_answered,
):
    answer, requests, _ = openhands_answered

    assert answer.error is None
    assert answer.text == FINAL
    assert answer.usage[ENDPOINT.model]["calls"] == len(requests) == 3
    audit = answer.audit
    assert (audit["status"], audit["steps"]) == ("finished", 3)
    assert audit["terminal_commands"] == [
        LOOK[1]["command"],
        LOOKS_ONLINE[1]["command"],
    ]
    assert audit["network_commands"] == [LOOKS_ONLINE[1]["command"]]


@REAL
def test_real_openhands_sends_the_seed_its_own_cap_and_no_sampling_parameter(
    openhands_answered,
):
    _, requests, _ = openhands_answered

    for request in requests:
        body = request["body"]
        assert request["path"] == CHAT
        assert request["headers"]["Authorization"] == f"Bearer {KEY}"
        assert method.SECRET_HEADER.lower() not in map(str.lower, request["headers"])
        assert (body["model"], body["seed"]) == (MODEL, SEED)
        assert body["max_completion_tokens"] == SHIPPED_CAP
        assert not set(SAMPLING) & set(body)
        assert set(body) <= method.FIELDS[method.CHAT]


@REAL
def test_real_openhands_is_asked_the_prompt_in_a_folder_of_the_documents(
    openhands_answered,
):
    _, requests, attempt = openhands_answered

    messages = requests[0]["body"]["messages"]
    assert messages[-1]["content"] == [{"type": "text", "text": form.prompt(TASK)}]
    observation = requests[1]["body"]["messages"][-1]["content"][0]["text"]
    file = method.file_names(TASK.documents)["Delta Co: chips"]
    assert f"./{file}:3:4: Delta Co expects its new chip" in observation
    command = json.loads((attempt / "command.json").read_text())
    assert not Path(command["request"]["workspace"]).exists()
    assert running_with(marker_of(attempt)) == []


@REAL
def test_a_cancelled_real_openhands_leaves_nothing_running(serve, tmp_path):
    cancel = threading.Event()

    def cancel_once_it_waits(number):
        if number == 1:
            threading.Timer(SLOW_SECONDS, cancel.set).start()

    serve(WAIT, on_request=cancel_once_it_waits)

    answer = method.answer(
        TASK, ENDPOINT, tmp_path, cancel=cancel, benchmark="multihop-rag"
    )

    attempt = tmp_path / "openhands" / "1"
    assert answer.error == f"OpenHandsError: {method.CANCELLED}"
    assert running_with(marker_of(attempt)) == []


@REAL
def test_versions_name_the_pinned_openhands_packages():
    versions = method.versions()

    assert (versions["openhands-sdk"], versions["openhands-tools"]) == (
        "1.66.0",
        "1.66.0",
    )
    assert versions["litellm"]
