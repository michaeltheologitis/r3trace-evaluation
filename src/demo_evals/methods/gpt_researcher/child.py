"""What gpt-researcher's process for a task runs (see ``gpt_researcher.py``), one task a
process: GPT-Researcher's standard research as its documentation runs it on local
documents with a custom prompt, ``GPTResearcher(query, report_type="research_report",
report_source="local")`` (``research_report`` its default, the report type of its
custom-prompt example), then ``conduct_research()`` and
``write_report(custom_prompt=...)``, over the files in ``DOC_PATH``, configured by the
environment the process is given. The first search of its planner, which goes to its
first retriever, goes to its ``custom`` retriever, served here (:class:`Search`):
GPT-Researcher's own BM25 (``gpt_researcher.context.lexical``) over the same files,
each a page, tokenized once, the top ``MAX_SEARCH_RESULTS_PER_QUERY`` (its default, 5)
of those that score. Each model call goes, through the HTTP clients given with the
request's ``llm_kwargs`` (GPT-Researcher's ``LLM_KWARGS``, which it applies last to
every call), to the relay's Unix socket.

Before GPT-Researcher is imported, :func:`guard` refuses every connection and name
lookup but to the relay's socket and the search server, and starting any process,
recording each it refuses. Writes ``result.json`` (the report or the error, the agent
GPT-Researcher chose, the research events it emitted, its context's size, the searches
it served, what the guard refused, and any HTTP client in native code loaded, which the
guard can't see)
and ``context.txt``, the research context the report was written from, to the request's
``out`` folder. It imports GPT-Researcher, httpx, structlog and the standard library.
"""

import asyncio
import http.server
import json
import math
import os
import socket
import sys
import threading
import time
import urllib.parse
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import structlog

log = structlog.get_logger()

LOOPBACK = "127.0.0.1"
SEARCH_PATH = "/search"
REPORT_TYPE = "research_report"
REPORT_SOURCE = "local"
RESULTS_SETTING = "MAX_SEARCH_RESULTS_PER_QUERY"
ENDPOINT_VARIABLE = "RETRIEVER_ENDPOINT"
RESULT, CONTEXT = "result.json", "context.txt"
JSON = "application/json"
SECONDS_DIGITS = 3
# The BM25 parameters of GPT-Researcher's context.lexical.bm25_scores, its defaults.
K1, B = 1.5, 0.75
TARGET_CHARACTERS = 500
CONNECTS = frozenset({"socket.connect", "socket.sendto", "socket.sendmsg"})
LOOKUPS = frozenset(
    {
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyname_ex",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
    }
)
PROCESSES = frozenset(
    {"subprocess.Popen", "os.system", "os.posix_spawn", "os.spawn", "os.exec"}
)
# HTTP clients written in native code, whose connections no audit hook sees
# (duckduckgo-search's primp among them).
NATIVE_CLIENTS = frozenset(
    {"primp", "ddgs", "duckduckgo_search", "curl_cffi", "pycurl", "hf_xet"}
)


class Search(http.server.ThreadingHTTPServer):
    """The search engine of GPT-Researcher's ``custom`` retriever: on a free loopback
    port, answers ``GET /search?query=...`` with those of the ``pages`` (file names to
    texts) that score above 0 by GPT-Researcher's BM25, at most ``results`` of them, the
    best first, ties in the pages' order, as ``[{url, raw_content}]``, the retriever's
    contract, once :meth:`serve` gives it GPT-Researcher's tokenizer. It records each
    search it answers in ``searches``, as ``{query, seconds, results, error}``: a search
    that fails is answered with a 500, which the retriever takes for no results."""

    daemon_threads = True

    def __init__(self, pages: dict[str, str]):
        super().__init__((LOOPBACK, 0), SearchHandler)
        self.pages = pages
        self.tokenize: Callable[[str], list[str]] | None = None
        self.counts: list[Counter[str]] = []
        self.lengths: list[int] = []
        self.average = 1.0
        self.results = 0
        self.searches: list[dict[str, Any]] = []

    def serve(self, tokenize: Callable[[str], list[str]], results: int) -> str:
        """Tokenizes the pages once with ``tokenize``, then starts answering, at most
        ``results`` pages a search; the URL to search at."""
        self.tokenize, self.results = tokenize, results
        self.counts = [Counter(tokenize(text)) for text in self.pages.values()]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / len(self.counts) or 1.0
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return f"http://{LOOPBACK}:{self.server_address[1]}{SEARCH_PATH}"

    def scores(self, query: str) -> list[float]:
        """Each page's BM25 score for ``query``, as GPT-Researcher's
        ``context.lexical.bm25_scores`` gives it, IDF from the pages, but with the
        pages tokenized once, not on every search."""
        terms = set(self.tokenize(query))
        pages = len(self.counts)
        found = {term: sum(term in count for count in self.counts) for term in terms}
        idf = {t: math.log((pages - n + 0.5) / (n + 0.5) + 1) for t, n in found.items()}
        return [
            _score(count, length, self.average, terms, idf)
            for count, length in zip(self.counts, self.lengths, strict=True)
        ]

    def search(self, query: str) -> list[dict[str, str]]:
        scored = self.scores(query)
        order = sorted(
            (i for i, score in enumerate(scored) if score > 0), key=lambda i: -scored[i]
        )
        names = list(self.pages)
        chosen = [names[i] for i in order[: self.results]]
        return [{"url": name, "raw_content": self.pages[name]} for name in chosen]


def _score(
    count: Counter[str],
    length: int,
    average: float,
    terms: set[str],
    idf: dict[str, float],
) -> float:
    """A page's BM25 score, computed and added up term by term as ``bm25_scores``
    does, so that it is the same float (``sum`` would add more exactly, and
    differently)."""
    score = 0.0
    for term in terms:
        tf = count.get(term, 0)
        if tf:
            score += (
                idf[term] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / average))
            )
    return score


class SearchHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        start = time.monotonic()
        asked = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(asked.query).get("query", [""])[0]
        record = {"query": query, "results": None, "error": None}
        try:
            found = self.server.search(query)
        except Exception as failure:
            log.exception("gpt_researcher_search_failed")
            record["error"] = f"{type(failure).__name__}: {failure}"
            status, body = 500, {"error": record["error"]}
        else:
            record["results"] = len(found)
            status, body = 200, found
        record["seconds"] = round(time.monotonic() - start, SECONDS_DIGITS)
        self.server.searches.append(record)
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", JSON)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def guard(relay: str, search: tuple[str, int], refused: list[dict[str, str]]) -> None:
    """From now on, refuses in this process every connection but to the Unix socket
    ``relay`` and the loopback address ``search``, every name lookup but of the
    loopback, and starting any process, each with a ``PermissionError`` and recorded in
    ``refused`` as ``{event, target}``. An audit hook, it sees what Python's ``socket``
    and process functions do, which every HTTP client in Python goes through."""

    def check(event: str, args: tuple[Any, ...]) -> None:
        if event in CONNECTS:
            if _allowed(args[0], args[1], relay, search):
                return
        elif event in LOOKUPS:
            if _host(event, args) in (LOOPBACK, LOOPBACK.encode()):
                return
        elif event not in PROCESSES:
            return
        refused.append({"event": event, "target": _target(event, args)})
        raise PermissionError(f"gpt-researcher reaches only the model: {event} refused")

    sys.addaudithook(check)


def _host(event: str, args: tuple[Any, ...]) -> Any:
    """The name or address ``event``, a lookup, looks up: ``getnameinfo``'s is the
    first item of its socket address."""
    given = args[0]
    return given[0] if event == "socket.getnameinfo" and given else given


def _target(event: str, args: tuple[Any, ...]) -> str:
    """What ``event`` tried to reach or start: the address, the name or the command."""
    given = args[1] if event in CONNECTS or event == "subprocess.Popen" else args[0]
    return repr(given)[:TARGET_CHARACTERS]


def _allowed(sock: Any, address: Any, relay: str, search: tuple[str, int]) -> bool:
    if address is None:
        return True
    if sock.family == socket.AF_UNIX:
        return os.fsdecode(address) == relay
    return sock.family == socket.AF_INET and tuple(address[:2]) == search


def main(path: str) -> None:
    request = json.loads(Path(path).read_text(encoding="utf-8"))
    folder = Path(request["documents"])
    pages = {
        name: (folder / name).read_text(encoding="utf-8") for name in request["files"]
    }
    search = Search(pages)
    refused: list[dict[str, str]] = []
    guard(request["socket"], search.server_address[:2], refused)
    result = asyncio.run(research(request, search))
    loaded = {name.partition(".")[0] for name in sys.modules}
    result |= {
        "searches": search.searches,
        "refused": refused,
        "native_clients": sorted(loaded & NATIVE_CLIENTS),
    }
    Path(request["out"], RESULT).write_text(
        json.dumps(result, ensure_ascii=False, default=str), encoding="utf-8"
    )


async def research(request: dict[str, Any], search: Search) -> dict[str, Any]:
    """GPT-Researcher's report for the request's query, written to its custom prompt,
    its research served by ``search``, with what it chose and found; or the ``error``
    it failed with, with ``report`` ``None``."""
    events: list[dict[str, Any]] = []

    def observe(event: str, **fields: Any) -> None:
        events.append({"event": event, **fields})

    try:
        # Imported once the guard is up, so that nothing it does reaches the network.
        from gpt_researcher import GPTResearcher
        from gpt_researcher.config.variables.default import DEFAULT_CONFIG
        from gpt_researcher.context.lexical import tokenize

        results = DEFAULT_CONFIG[RESULTS_SETTING]
        os.environ[ENDPOINT_VARIABLE] = search.serve(tokenize, results)
        researcher = GPTResearcher(
            query=request["query"],
            report_type=REPORT_TYPE,
            report_source=REPORT_SOURCE,
            research_observer=observe,
        )
        uds = request["socket"]
        async with httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=uds)
        ) as relay:
            with httpx.Client(transport=httpx.HTTPTransport(uds=uds)) as relay_sync:
                researcher.cfg.llm_kwargs.update(
                    request["llm_kwargs"],
                    http_async_client=relay,
                    http_client=relay_sync,
                )
                await researcher.conduct_research()
                report = await researcher.write_report(
                    custom_prompt=request["custom_prompt"]
                )
    except Exception as failure:
        log.exception("gpt_researcher_failed")
        return {
            "report": None,
            "error": f"{type(failure).__name__}: {failure}",
            "events": events,
        }
    context = researcher.context
    text = "\n".join(map(str, context)) if isinstance(context, list) else str(context)
    Path(request["out"], CONTEXT).write_text(text, encoding="utf-8")
    return {
        "report": report,
        "error": None,
        "agent": researcher.agent,
        "role": researcher.role,
        "events": events,
        "context_characters": len(text),
        "costs": researcher.get_costs(),
    }


if __name__ == "__main__":
    main(sys.argv[1])
