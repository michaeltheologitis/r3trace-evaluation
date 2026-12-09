"""What openhands' process for a task runs (see ``openhands.py``), one task a process,
with the OpenHands environment's Python: OpenHands' default agent as its CLI makes it,
``get_default_agent(llm, cli_mode=True)``, in a local conversation on the request's
``workspace``, persisted to its ``persistence`` folder, sent the request's ``prompt``
and run until it ends, every setting as OpenHands ships it but the model's: the
request's ``model`` by OpenHands' ``openai`` route, with the request's ``llm`` settings
(the run's seed and cap of tokens, those it has), at
``http://127.0.0.1:<port><api_path>``, a free loopback port forwarded to the relay's
Unix socket at ``socket``, every call carrying the request's ``headers``. Writes
``result.json`` to the request's ``out`` folder: the final response, as OpenHands gives
it (its finish tool's message, or its last message without a tool call), the
conversation's status, and the error the run failed with, if any. It imports OpenHands
and the standard library, and logs through OpenHands' own logger."""

import contextlib
import json
import socket
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any

from openhands.sdk import LLM, Conversation
from openhands.sdk.conversation import get_agent_final_response
from openhands.sdk.logger import get_logger
from openhands.tools.preset.default import get_default_agent

log = get_logger(__name__)

LOOPBACK = "127.0.0.1"
PROVIDER = "openai"
NO_KEY = "none-the-relay-adds-it"
USAGE_ID = "agent"
CHUNK_BYTES = 65_536
RESULT = "result.json"


class Forwarder(socketserver.ThreadingTCPServer):
    """Forwards each connection to a free port on the loopback to the Unix socket
    ``relay``."""

    daemon_threads = True

    def __init__(self, relay: str):
        super().__init__((LOOPBACK, 0), Pipe)
        self.relay = relay


class Pipe(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        with socket.socket(socket.AF_UNIX) as relay:
            relay.connect(self.server.relay)
            back = threading.Thread(
                target=copy, args=(relay, self.request), daemon=True
            )
            back.start()
            copy(self.request, relay)
            back.join()


def copy(source: socket.socket, target: socket.socket) -> None:
    """Copies what ``source`` sends to ``target`` until it stops, then ends
    ``target``'s sending side; a side that is gone ends it too."""
    with contextlib.suppress(OSError):
        while chunk := source.recv(CHUNK_BYTES):
            target.sendall(chunk)
        target.shutdown(socket.SHUT_WR)


def main(path: str) -> None:
    request = json.loads(Path(path).read_text(encoding="utf-8"))
    forwarder = Forwarder(request["socket"])
    threading.Thread(target=forwarder.serve_forever, daemon=True).start()
    port = forwarder.server_address[1]
    result = run(request, f"http://{LOOPBACK}:{port}{request['api_path']}")
    Path(request["out"], RESULT).write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8"
    )


def run(request: dict[str, Any], base_url: str) -> dict[str, Any]:
    """OpenHands' answer as ``result.json`` keeps it: its final ``response``, empty when
    it gave none, the conversation's ``status`` and the ``error`` its run failed with,
    ``None`` for none. The conversation is closed whatever happens, which ends its
    terminals."""
    llm = LLM(
        model=f"{PROVIDER}/{request['model']}",
        base_url=base_url,
        api_key=NO_KEY,
        extra_headers=request["headers"],
        usage_id=USAGE_ID,
        **request["llm"],
    )
    conversation = Conversation(
        agent=get_default_agent(llm=llm, cli_mode=True),
        workspace=request["workspace"],
        persistence_dir=request["persistence"],
    )
    error = None
    try:
        conversation.send_message(request["prompt"])
        conversation.run()
    except Exception as failure:
        log.exception("openhands_failed")
        error = f"{type(failure).__name__}: {failure}"
    try:
        state = conversation.state
        return {
            "response": get_agent_final_response(state.events),
            "status": state.execution_status.value,
            "error": error,
        }
    finally:
        conversation.close()


if __name__ == "__main__":
    main(sys.argv[1])
