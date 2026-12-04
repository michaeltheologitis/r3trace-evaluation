import http.server
import json
import threading

import httpx
import pytest

from demo_evals.methods.dr_tulu import child

LOOPBACK = "127.0.0.1"
GIVEN = {"served_model": "test-model", "seed": 7, "max_tokens": 64}
ALLOWED = {
    "model": "test-model",
    "messages": [{"role": "user", "content": "Hi"}],
    "stop": ["</call_tool>", "</call>"],
    "seed": 7,
    "max_tokens": 64,
}
REPLY = {"choices": [], "usage": {"prompt_tokens": 1}}


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"temperature": 1.0}, "fields DR Tulu's client sends no other way"),
        ({"top_p": 1.0}, "fields DR Tulu's client sends no other way"),
        ({"extra_body": {"top_k": 20}}, "fields DR Tulu's client sends no other way"),
        ({"model": "another-model"}, "is for another-model"),
        ({"seed": 8}, "seed 8 is not 7"),
        ({"max_tokens": 30_000}, "max tokens 30000 are not the run's 64"),
        (
            {"max_completion_tokens": 64},
            "has both max_tokens and max_completion_tokens",
        ),
    ],
)
def test_a_request_dr_agent_sends_only_with_a_sampling_parameter_is_refused(
    change, why
):
    assert why in child.refusal({**ALLOWED, **change}, GIVEN)


def test_a_request_of_the_runs_model_seed_and_max_tokens_is_sent():
    assert child.refusal(ALLOWED, GIVEN) is None
    text = {**ALLOWED, "prompt": "Hi", "include_stop_str_in_output": True}
    del text["messages"]
    assert child.refusal(text, GIVEN) is None


def test_max_tokens_may_be_sent_as_max_completion_tokens_as_litellm_renames_them():
    renamed = {key: value for key, value in ALLOWED.items() if key != "max_tokens"}

    assert child.refusal({**renamed, "max_completion_tokens": 64}, GIVEN) is None
    assert "max tokens 63 are not" in child.refusal(
        {**renamed, "max_completion_tokens": 63}, GIVEN
    )


def test_without_a_seed_none_may_be_sent():
    given = {**GIVEN, "seed": None, "max_tokens": None}
    unseeded = {key: value for key, value in ALLOWED.items() if key != "seed"}

    assert child.refusal({**unseeded, "max_tokens": 123}, given) is None
    assert "seed 7 is not None" in child.refusal(ALLOWED, given)


class Endpoint(http.server.ThreadingHTTPServer):
    """A fake endpoint on a free local port that answers every POST with ``REPLY``
    and keeps each body it received in ``bodies``."""

    daemon_threads = True

    def __init__(self):
        super().__init__((LOOPBACK, 0), EndpointHandler)
        self.bodies = []


class EndpointHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.bodies.append(
            json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        )
        data = json.dumps(REPLY).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def endpoint(monkeypatch):
    """A fake endpoint, and httpx's clients put back as they were after the test."""
    monkeypatch.setattr(httpx.Client, "send", httpx.Client.send)
    monkeypatch.setattr(httpx.AsyncClient, "send", httpx.AsyncClient.send)
    server = Endpoint()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_the_watch_logs_a_sent_call_and_answers_a_refused_one_403_unsent(
    endpoint, tmp_path
):
    base_url = f"http://{LOOPBACK}:{endpoint.server_port}/v1"
    calls = tmp_path / "calls.jsonl"
    child.watch({**GIVEN, "base_url": base_url, "calls": str(calls)})
    url = f"{base_url}/chat/completions"

    sent = httpx.post(url, json=ALLOWED)
    refused = httpx.post(url, json={**ALLOWED, "temperature": 0.0})

    assert sent.status_code == 200
    assert refused.status_code == 403
    assert endpoint.bodies == [ALLOWED]
    first, second = (json.loads(line) for line in calls.read_text().splitlines())
    assert first["refused"] is None
    assert first["response"] == REPLY
    assert first["request"] == {
        key: value for key, value in ALLOWED.items() if key != "messages"
    } | {"messages_characters": len(json.dumps(ALLOWED["messages"]))}
    assert "temperature" in second["refused"]
    assert second["status"] == 403


def test_the_watch_logs_any_other_request_by_its_method_and_url(endpoint, tmp_path):
    calls = tmp_path / "calls.jsonl"
    child.watch({**GIVEN, "base_url": "http://model.invalid/v1", "calls": str(calls)})
    elsewhere = f"http://{LOOPBACK}:{endpoint.server_port}/other"

    httpx.post(elsewhere, json={})

    assert json.loads(calls.read_text()) == {"other": f"POST {elsewhere}"}
