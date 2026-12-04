import concurrent.futures
import http.server
import json
import threading
import time

import pytest

from demo_evals import core
from demo_evals.core import (
    Endpoint,
    Task,
    safe_name,
    server_json,
)


@pytest.mark.parametrize(
    ("instructions", "prompt"),
    [("Answer in full.", "How many?\n\nAnswer in full."), ("", "How many?")],
)
def test_prompt_adds_the_instructions_after_a_blank_line(instructions, prompt):
    task = Task("t", "How many?", instructions, {}, gold=1, metadata={})

    assert task.prompt == prompt


@pytest.mark.parametrize(
    ("text", "name"),
    [("task_1", "task_1"), ("a-b.c", "a-b.c")],
)
def test_safe_name_keeps_a_safe_name(text, name):
    assert safe_name(text) == name


def test_safe_names_of_different_texts_differ():
    assert safe_name("a/b") != safe_name("a_b")


@pytest.mark.parametrize("text", ["", ".", ".."])
def test_safe_name_never_names_the_folder_itself_or_its_parent(text):
    assert safe_name(text) not in {"", ".", ".."}


def test_a_long_name_is_cut_and_hashed_well_under_255_bytes():
    title = ("A very long article title " * 12)[:300]

    name = safe_name(title)

    assert len(title) == 300
    assert len(f"{name}.txt".encode()) <= 220
    assert safe_name(title + " (cont.)") != name


REPLY = {"ok": True}
REPLY_DELAY_SECONDS = 0.02
SEQUENTIAL_REQUESTS = 10
PARALLEL_THREADS = 32
REQUESTS_A_THREAD = 3


class LocalServer(http.server.ThreadingHTTPServer):
    """A local server on a free port that answers ``GET /reply`` with ``REPLY``
    after ``delay`` seconds and redirects ``GET /moved`` there, over connections kept
    alive; it counts the connections opened in ``connections``."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), LocalServerHandler)
        self.lock = threading.Lock()
        self.delay, self.connections = 0, 0

    def opened(self):
        with self.lock:
            self.connections += 1


class LocalServerHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.server.opened()

    def do_GET(self):
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", "/reply")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        time.sleep(self.server.delay)
        data = json.dumps(REPLY).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def local_server(monkeypatch):
    """A :class:`LocalServer`, reached through clients of the test's own."""
    monkeypatch.setattr(core, "_server_clients", {})
    server = LocalServer()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    for client in core._server_clients.values():
        client.close()
    server.shutdown()
    server.server_close()


def local_url(server, path):
    return f"http://127.0.0.1:{server.server_port}{path}"


def test_requests_one_after_another_reuse_one_connection(local_server):
    url = local_url(local_server, "/reply")

    replies = [server_json(Endpoint("m"), url) for _ in range(SEQUENTIAL_REQUESTS)]

    assert replies == [REPLY] * SEQUENTIAL_REQUESTS
    assert local_server.connections == 1


def test_requests_from_many_threads_open_at_most_server_connections(local_server):
    local_server.delay = REPLY_DELAY_SECONDS
    url = local_url(local_server, "/reply")

    def ask(_):
        return [server_json(Endpoint("m"), url) for _ in range(REQUESTS_A_THREAD)]

    with concurrent.futures.ThreadPoolExecutor(PARALLEL_THREADS) as pool:
        replies = list(pool.map(ask, range(PARALLEL_THREADS)))

    assert replies == [[REPLY] * REQUESTS_A_THREAD] * PARALLEL_THREADS
    assert local_server.connections <= core.SERVER_CONNECTIONS


def test_a_redirect_is_followed(local_server):
    assert server_json(Endpoint("m"), local_url(local_server, "/moved")) == REPLY
