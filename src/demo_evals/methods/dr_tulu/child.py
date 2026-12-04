"""What dr-tulu's process for a task runs (see ``dr_tulu.py``), one task a process: DR
Tulu's auto_search workflow, as it ships (``auto_search_sft.py``, vendored word for
word, with its shipped config, ``auto_search_sft.yaml``), asked the input's
``question`` in its exact-answer mode (``EXACT_ANSWER_DATASET``), with only what our
setup needs changed (:class:`LocalSearchWorkflow`, :func:`overrides`):

- the run's model at its base URL, with the run's key (in the variable the input's
  ``key_variable`` names) or the config's dummy one, and the model's own tokenizer for
  a model dr-agent calls by text completion, which fails without it or its chat
  template rather than fall back to a plain prompt (:class:`Client`);
- no temperature or top_p, the run's seed on every call, and the run's max tokens, if
  any, on every call in place of the budget left;
- dr-agent's own local search and browse tools, ``LocalSearchTool`` as
  ``snippet_search`` and ``google_search`` and ``LocalBrowseTool`` as
  ``browse_webpage``, the prompt's tool names, as the authors' RL code registers them
  (``rl/open-instruct/open_instruct/search_utils/mcp_tools.py``), calling dr-agent's
  own MCP backend (``dr_agent.mcp_backend.main``'s ``local_search`` and
  ``local_browse``, with its default 100-token snippets), served in memory, over the
  input's corpus, BM25 by ``bm25`` in place of pyserini's (:class:`Searcher`).

Every HTTP request it makes goes through :func:`watch`, installed once it has read its
input, before it loads a tokenizer or calls anything: one to the model's endpoint is
logged with its reply to the input's ``calls`` log, or, when it is not one DR Tulu's
client sends without a sampling parameter (:func:`refusal`), answered 403 without
being sent and logged as refused; any other's method and URL are logged. Nothing it
imports makes a request before then: litellm is told to use its bundled cost map,
which it would otherwise fetch on import. It writes
the input's ``result``, ``result.json``: the workflow's final response, the text the
response was taken from, the search agent's text and tool calls, each document with
the text it showed under its id, and the first messages; or the error it failed with.
"""

import asyncio
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

# litellm, which dr-agent imports, fetches its model cost map on import, before the
# watch is in place, unless told to use its bundled one; this process prices nothing.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import httpx
import structlog
import tenacity
from dr_agent.client import GenerationConfig, LLMToolClient
from dr_agent.mcp_backend import main as mcp_backend
from dr_agent.mcp_backend.local.search.base import BaseSearcher
from dr_agent.tool_interface.data_types import Document
from dr_agent.tool_interface.mcp_tools import LocalBrowseTool, LocalSearchTool
from transformers import AutoTokenizer

# Its siblings alone: demo_evals.methods would import every method.
sys.path.insert(0, str(Path(__file__).parent))
import auto_search_sft
import bm25

log = structlog.get_logger()

CONFIG = Path(__file__).with_name("auto_search_sft.yaml")
# A dataset the workflow asks in its exact-answer mode, for the search agent and the
# closing answer agent alike: 2Wiki, its multi-hop QA set.
EXACT_ANSWER_DATASET = "2wiki"
LOCAL = "local"
TRANSPORT = "FastMCPTransport"
SEARCH_NAMES = ("snippet_search", "google_search")
BROWSE_NAME = "browse_webpage"
# dr_agent/mcp_backend/main.py's --local-search-max-tokens default, and its tokenizer.
SNIPPET_MAX_TOKENS = 100
SNIPPET_TOKENIZER = "Qwen/Qwen3-0.6B"
MODEL_PATHS = ("/chat/completions", "/completions")
# All a request of dr-agent's client may hold: its call, the tool calls' stop
# sequences, vLLM's option to keep them in the text, the seed and max_tokens, which
# litellm sends as max_completion_tokens to an OpenAI reasoning model.
MAX_TOKENS_FIELDS = ("max_tokens", "max_completion_tokens")
ALLOWED_FIELDS = frozenset(
    {
        "model",
        "messages",
        "prompt",
        "stop",
        "include_stop_str_in_output",
        "seed",
        *MAX_TOKENS_FIELDS,
    }
)
PROMPT_FIELDS = ("messages", "prompt")
REFUSED_STATUS = 403
REFUSED_LOGGED_BYTES = 10_000
SECONDS_DIGITS = 3


class TemplateError(RuntimeError):
    """A model dr-agent calls by text completion has no tokenizer or chat template to
    build its prompt with."""


class Client(LLMToolClient):
    """dr-agent's client, but with ``call_max_tokens`` set, each call is sent it as its
    ``max_tokens`` in place of the budget left (32,000 tokens less the context so far,
    at least 100); the budget still ends the run. A model it calls by text completion
    must have its tokenizer and chat template: where dr-agent would fall back to a
    plain ``System:``/``User:``/``Assistant:`` prompt, it fails."""

    call_max_tokens: int | None = None

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        if not self.is_commercial_api_model and self.tokenizer is None:
            name = kwargs.get("tokenizer_name") or kwargs.get("model_name")
            raise TemplateError(
                f"dr-agent could not load the tokenizer {name} (its warning is in "
                "stdout.txt), and would prompt the model without its chat template"
            )

    def _fallback_messages_to_prompt(self, messages):
        raise TemplateError(
            "the tokenizer's chat template failed (dr-agent's warning is in "
            "stdout.txt), and dr-agent would prompt the model without it"
        )

    def _calculate_dynamic_max_tokens(self, current_context, base_max_tokens):
        if self.call_max_tokens is not None:
            return self.call_max_tokens
        return super()._calculate_dynamic_max_tokens(current_context, base_max_tokens)

    def _calculate_dynamic_max_tokens_messages(self, current_messages, base_max_tokens):
        if self.call_max_tokens is not None:
            return self.call_max_tokens
        return super()._calculate_dynamic_max_tokens_messages(
            current_messages, base_max_tokens
        )


class LocalSearchWorkflow(auto_search_sft.AutoReasonSearchWorkflow):
    """The shipped workflow, its pipeline (``__call__``) unchanged, with its components
    set up for local search: dr-agent's local tools under the prompt's tool names, and
    a client that sends no temperature or top_p, and the seed and max tokens given."""

    class Configuration(auto_search_sft.AutoReasonSearchWorkflow.Configuration):
        search_agent_temperature: float | None = None
        mcp_executable: Any = None
        search_agent_seed: int | None = None
        search_agent_call_max_tokens: int | None = None

    def setup_components(self, *args: Any, **kwargs: Any) -> None:
        cfg = self.configuration
        shared = {
            "tool_parser": cfg.tool_parser,
            "transport_type": cfg.mcp_transport_type,
            "mcp_executable": cfg.mcp_executable,
            "mcp_port": cfg.mcp_port,
        }
        self.search_tool, self.search_tool2 = (
            LocalSearchTool(
                number_documents_to_search=cfg.number_documents_to_search,
                timeout=cfg.search_timeout,
                name=name,
                **shared,
            )
            for name in SEARCH_NAMES
        )
        self.browse_tool = LocalBrowseTool(
            max_pages_to_fetch=cfg.browse_max_pages_to_fetch,
            timeout=cfg.browse_timeout,
            name=BROWSE_NAME,
            context_chars=cfg.browse_context_char_length,
            **shared,
        )
        self.composed_browse_tool = self.browse_tool
        generation = GenerationConfig(
            temperature=None, top_p=None, seed=cfg.search_agent_seed
        )
        with Client(
            model_name=cfg.search_agent_model_name,
            tokenizer_name=cfg.search_agent_tokenizer_name,
            base_url=cfg.search_agent_base_url,
            api_key=cfg.search_agent_api_key,
            generation_config=generation,
        ) as client:
            client.call_max_tokens = cfg.search_agent_call_max_tokens
            tools = [self.search_tool, self.search_tool2, self.composed_browse_tool]
            self.search_agent = auto_search_sft.SearchAgent(
                client=client, tools=tools, prompt_version=cfg.prompt_version
            )
            self.answer_agent = auto_search_sft.AnswerAgent(
                client=client, prompt_version=cfg.prompt_version
            )


class Searcher(BaseSearcher):
    """dr-agent's ``BM25Searcher`` over ``rows``, each ``{"id", "url", "contents"}``,
    with ``bm25``'s search of ``index`` in place of pyserini's: a hit's snippet is its
    passage's contents, and a URL's text the contents of its passage."""

    def __init__(self, rows: list[dict[str, str]], index: bm25.Index):
        self.index = index
        self.docid_to_metadata = {
            row["id"]: {"snippet": row["contents"], "url": row["url"]} for row in rows
        }
        self.url_to_text = {row["url"]: row["contents"] for row in rows}
        self.url_to_docid = {row["url"]: row["id"] for row in rows}

    def search(self, query: str, k: int = 10) -> dict[str, Any]:
        results = []
        for docid, score in bm25.search(self.index, query, k):
            metadata = self.docid_to_metadata[docid]
            results.append(
                {
                    "docid": docid,
                    "score": score,
                    "snippet": metadata["snippet"],
                    "url": metadata["url"],
                }
            )
        return {"results": results}

    def get_text_by_url(self, url: str) -> str | None:
        return self.url_to_text.get(url)

    @property
    def search_type(self) -> str:
        return "BM25"


def overrides(given: dict[str, Any]) -> dict[str, Any]:
    """What the shipped config is given for the input ``given``: the run's model,
    endpoint, tokenizer and key (the config's dummy key without one), no temperature,
    the seed and max tokens, and the local tools over the in-memory MCP backend."""
    key = os.environ.get(given["key_variable"])
    return {
        "search_agent_base_url": given["base_url"],
        "search_agent_model_name": given["model"],
        "search_agent_tokenizer_name": given["tokenizer"],
        **({"search_agent_api_key": key} if key else {}),
        "search_agent_temperature": None,
        "search_agent_seed": given["seed"],
        "search_agent_call_max_tokens": given["max_tokens"],
        "search_tool_name": LOCAL,
        "browse_tool_name": LOCAL,
        "mcp_transport_type": TRANSPORT,
        "mcp_executable": mcp_backend.mcp,
    }


def refusal(body: Any, given: dict[str, Any]) -> str | None:
    """Why a request of ``body``, parsed, to the model's endpoint is refused, or
    ``None`` when it is sent: it must be a JSON object of ``ALLOWED_FIELDS`` alone, for
    the served model, with exactly the run's seed, none without one, and at most one of
    ``max_tokens`` and ``max_completion_tokens``, the run's max tokens when it has
    them."""
    if not isinstance(body, dict):
        return "the request is not a JSON object"
    others = sorted(set(body) - ALLOWED_FIELDS)
    if others:
        return f"the request has fields DR Tulu's client sends no other way: {others}"
    if body.get("model") != given["served_model"]:
        return f"the request is for {body.get('model')}, not the run's model"
    if body.get("seed") != given["seed"]:
        return f"the request's seed {body.get('seed')} is not {given['seed']}"
    limits = [name for name in MAX_TOKENS_FIELDS if name in body]
    if len(limits) > 1:
        return f"the request has both {' and '.join(limits)}"
    sent = body.get(limits[0]) if limits else None
    if given["max_tokens"] is not None and sent != given["max_tokens"]:
        return (
            f"the request's max tokens {sent} are not the run's {given['max_tokens']}"
        )
    return None


class Watch:
    """The log of every request the process makes: a call to the model's endpoint at
    ``base_url``, with its reply, or refused (:func:`refusal`); any other's method and
    URL. Each is a line of the calls log at ``path``."""

    def __init__(self, given: dict[str, Any]):
        self.given = given
        self.base_url = given["base_url"].rstrip("/")
        self.path = Path(given["calls"])
        self.lock = threading.Lock()

    def is_model_call(self, request: httpx.Request) -> bool:
        return str(request.url).startswith(f"{self.base_url}/")

    def check(self, request: httpx.Request) -> tuple[Any, str | None]:
        """The request's body, parsed, and why it is refused, or ``None``."""
        body = _parsed(request.content)
        path = str(request.url)[len(self.base_url) :]
        if request.method != "POST" or path not in MODEL_PATHS:
            return body, f"only POST to {', '.join(MODEL_PATHS)} is sent, not {path}"
        return body, refusal(body, self.given)

    def refused(self, request: httpx.Request, body: Any, why: str) -> httpx.Response:
        logged = _parsed(request.content[:REFUSED_LOGGED_BYTES])
        self.log(
            {"url": str(request.url), "request": logged, "refused": why},
            status=REFUSED_STATUS,
        )
        message = {"error": {"message": f"refused: {why}"}}
        return httpx.Response(REFUSED_STATUS, json=message, request=request)

    def called(
        self,
        request: httpx.Request,
        body: Any,
        started: str,
        start: float,
        response: httpx.Response | None,
        failure: Exception | None,
    ) -> None:
        self.log(
            {
                "started": started,
                "seconds": round(time.monotonic() - start, SECONDS_DIGITS),
                "url": str(request.url),
                "request": _without_prompt(body),
                "refused": None,
                "error": None if failure is None else repr(failure),
            },
            status=None if response is None else response.status_code,
            response=None if response is None else _parsed(response.content),
        )

    def other(self, request: httpx.Request) -> None:
        self.log({"other": f"{request.method} {request.url}"})

    def log(self, record: dict[str, Any], **reply: Any) -> None:
        line = json.dumps({**record, **reply}, ensure_ascii=False) + "\n"
        with self.lock, self.path.open("a", encoding="utf-8") as calls:
            calls.write(line)


def watch(given: dict[str, Any]) -> Watch:
    """Sends every request of every httpx client through a :class:`Watch`, the
    process's clients and litellm's alike."""
    watcher = Watch(given)
    sync_send, async_send = httpx.Client.send, httpx.AsyncClient.send

    def send(client: httpx.Client, request: httpx.Request, **kwargs: Any):
        if not watcher.is_model_call(request):
            watcher.other(request)
            return sync_send(client, request, **kwargs)
        body, why = watcher.check(request)
        if why is not None:
            return watcher.refused(request, body, why)
        started, start = _now(), time.monotonic()
        response = failure = None
        try:
            response = sync_send(client, request, **kwargs)
            response.read()
            return response
        except Exception as error:
            failure = error
            raise
        finally:
            watcher.called(request, body, started, start, response, failure)

    async def asend(client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any):
        if not watcher.is_model_call(request):
            watcher.other(request)
            return await async_send(client, request, **kwargs)
        body, why = watcher.check(request)
        if why is not None:
            return watcher.refused(request, body, why)
        started, start = _now(), time.monotonic()
        response = failure = None
        try:
            response = await async_send(client, request, **kwargs)
            await response.aread()
            return response
        except Exception as error:
            failure = error
            raise
        finally:
            watcher.called(request, body, started, start, response, failure)

    httpx.Client.send, httpx.AsyncClient.send = send, asend
    return watcher


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def _parsed(data: bytes) -> Any:
    try:
        return json.loads(data)
    except ValueError:
        return data.decode(errors="replace")


def _without_prompt(body: Any) -> Any:
    """``body`` without its messages or prompt, their characters in their place."""
    if not isinstance(body, dict):
        return body
    kept = {name: value for name, value in body.items() if name not in PROMPT_FIELDS}
    for name in PROMPT_FIELDS:
        if name in body:
            kept[f"{name}_characters"] = len(json.dumps(body[name], ensure_ascii=False))
    return kept


def tool_records(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each of the search agent's tool ``calls``, as dumped: its tool, id, query and
    error, and each of its documents with the text dr-agent shows under its id,
    ``shown``, and its passage's id, ``docid``."""
    by_url = mcp_backend.local_searcher.url_to_docid
    records = []
    for call in calls:
        documents = []
        for found in call.get("documents") or []:
            document = Document.model_validate(found)
            browsed = call["tool_name"] == BROWSE_NAME
            documents.append(
                {
                    "id": document.id,
                    "url": document.url,
                    "title": document.title,
                    "docid": by_url.get(document.url) if browsed else document.id,
                    "shown": document.stringify(),
                }
            )
        records.append(
            {
                "tool": call["tool_name"],
                "call_id": call["call_id"],
                "query": call.get("query"),
                "error": call["error"],
                "documents": documents,
            }
        )
    return records


async def ask(workflow: LocalSearchWorkflow, question: str) -> dict[str, Any]:
    """The workflow's answer to ``question``, as ``result.json`` keeps it."""
    messages = workflow.search_agent.prompt(
        question=question, dataset_name=EXACT_ANSWER_DATASET
    )
    outcome = await workflow(
        problem=question, dataset_name=EXACT_ANSWER_DATASET, verbose=False
    )
    traces = outcome["full_traces"]
    # The workflow counts the tool calls only when the search agent gave the answer.
    by_search = "total_tool_calls" in outcome
    search = traces.model_dump() if by_search else traces.tool_calls[0]
    return {
        "final_response": outcome["final_response"],
        "answered_by": "search_agent" if by_search else "answer_agent",
        "text": traces.generated_text,
        "search_text": search["generated_text"],
        "stopped_reason": search["stopped_reason"],
        "tool_call_count": search["tool_call_count"],
        "tool_calls": tool_records(search["tool_calls"]),
        "messages": messages,
        "error": None,
    }


def _said(failure: BaseException) -> str:
    """``failure`` as its type and message; of dr-agent's retries given up, those of the
    last try's."""
    if isinstance(failure, tenacity.RetryError):
        failure = failure.last_attempt.exception() or failure
    return f"{type(failure).__name__}: {failure}"


def main(input_path: str) -> None:
    # Tracebacks without their frames' variables: the process holds the endpoint's key.
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(
                exception_formatter=structlog.dev.plain_traceback
            ),
        ]
    )
    given = json.loads(Path(input_path).read_text(encoding="utf-8"))
    watch(given)
    corpus = Path(given["corpus"]).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in corpus]
    mcp_backend.local_searcher = Searcher(rows, bm25.load(Path(given["index"])))
    mcp_backend.snippet_max_tokens = SNIPPET_MAX_TOKENS
    mcp_backend.snippet_tokenizer = AutoTokenizer.from_pretrained(SNIPPET_TOKENIZER)
    try:
        workflow = LocalSearchWorkflow(
            configuration=str(CONFIG), skip_service_check=True, **overrides(given)
        )
        result = asyncio.run(ask(workflow, given["question"]))
    except Exception as failure:
        log.exception("dr_tulu_failed")
        result = {"final_response": None, "error": _said(failure)}
    Path(given["result"]).write_text(
        json.dumps(result, ensure_ascii=False, default=str), encoding="utf-8"
    )


if __name__ == "__main__":
    main(sys.argv[1])
