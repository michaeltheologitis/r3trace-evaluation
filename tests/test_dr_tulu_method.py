import http.server
import importlib.metadata
import json
import os
import re
import threading
import types

import dotenv
import pytest
from dr_agent.shared_prompts import UNIFIED_TOOL_CALLING_STRUCTURED_PROMPTS

from demo_evals import judge, run, score
from demo_evals.benchmarks.multihop_rag import multihop_rag
from demo_evals.core import Endpoint, Task, safe_name
from demo_evals.methods.dr_tulu import dr_tulu as method

LOOPBACK = "127.0.0.1"
USAGE = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
PROMPT = UNIFIED_TOOL_CALLING_STRUCTURED_PROMPTS["v20250907"]
TOY = "toy"
DELTA = "---\ntitle: Delta\nauthor: Herald\ndate: 2023-12-24\n---\n"
ALPHA = "---\ntitle: Alpha\nauthor: Wire\ndate: 2023-10-01\n---\n"
ROWS = [
    {
        "id": "d1",
        "url": "https://toy/d1",
        "contents": DELTA
        + "Delta Co expects its new chip to ship to customers in 2024.",
    },
    {
        "id": "a1",
        "url": "https://toy/a1",
        "contents": ALPHA + "Alpha Corp opened a factory in Ohio. It will employ 500.",
    },
]
TASK = Task(
    id="chips",
    question="Which company expects its new chip to ship in 2024?",
    instructions="",
    documents={"Delta": "unused", "Alpha": "unused"},
    gold="Delta Co",
    metadata={},
)
SEARCH = (
    "<think>I need the chip maker.</think>\n"
    '<call_tool name="google_search">Delta chip 2024</call_tool>'
)
ANSWER = "Delta Co"
SNIPPET = re.compile(r"<snippet id=([^>]+)>\nTitle: (\w+)")
WEBPAGE = re.compile(r"<webpage id=([^>]+)>")
JUDGE_MODEL = method.served_name(judge.model())
JUDGE_KEY = "judge-key"
OVER_LIMIT_CALLS = 10


def toy_quotes(task, cited):
    """The toy benchmark's quotes: each cited document's passage and what it showed."""
    return [
        {"document": c["docid"], "text": c["shown"], "start": None, "end": None}
        for c in cited
    ]


TOY_FORM = types.SimpleNamespace(
    question=lambda task: task.question, rows=lambda task: ROWS, quotes=toy_quotes
)


@pytest.fixture(autouse=True)
def toy_form(monkeypatch):
    """Gives dr-tulu a toy benchmark's form, ``TOY``, which the tests not of a real
    benchmark ask by."""
    monkeypatch.setitem(method.FORMS, TOY, TOY_FORM)


def answer_toy(*arguments, **keywords):
    return method.answer(*arguments, benchmark=TOY, **keywords)


def last_tool_output(body):
    """The text of the last tool output the model was shown in ``body``."""
    text = body.get("prompt") or "".join(
        message["content"] for message in body["messages"]
    )
    return text.rsplit("<tool_output>", 1)[-1]


def citing(title, tag=SNIPPET):
    """A reply that answers ``ANSWER``, citing the last snippet of ``title`` shown."""

    def reply(body):
        shown = {name: cid for cid, name in tag.findall(last_tool_output(body))}
        return (
            f'<answer><cite id="{shown.get(title, "made-up-0")}">Delta Co expects its'
            f" chip in 2024.</cite> \\boxed{{{ANSWER}}}</answer>"
        )

    return reply


def citing_webpage(body):
    (cid,) = WEBPAGE.findall(last_tool_output(body))
    cite = f'<cite id="{cid}">The chip ships in 2024.</cite>'
    return f"<answer>{cite} \\boxed{{{ANSWER}}}</answer>"


class FakeOpenAI(http.server.ThreadingHTTPServer):
    """A fake OpenAI-compatible server on a free local port. A chat or text completion
    for the judge's model gets ``judge``'s reply to its body; any other the next of
    ``replies`` (the last again once they run out), each a text or a function of the
    body, cut where a stop sequence of the request starts, as a server cuts it (kept,
    for a text completion asking ``include_stop_str_in_output``), with ``USAGE``; or,
    when ``status`` is not 200, an error of that status. It keeps each request's
    path, ``Authorization`` header and body in ``requests``."""

    daemon_threads = True

    def __init__(self):
        super().__init__((LOOPBACK, 0), FakeOpenAIHandler)
        self.lock = threading.Lock()
        self.replies, self.status, self.requests, self.judge = [ANSWER], 200, [], None

    def answer(self, path, headers, body):
        with self.lock:
            request = {
                "path": path,
                "authorization": headers.get("Authorization"),
                "body": body,
            }
            self.requests.append(request)
            asked = len(model_requests(self))
        if self.status != 200:
            return self.status, {"error": {"message": "failing"}}
        if body["model"] == JUDGE_MODEL:
            text = self.judge(body)
        else:
            reply = self.replies[min(asked, len(self.replies)) - 1]
            text = reply(body) if callable(reply) else reply
        text = cut(text, body.get("stop") or [], body.get("include_stop_str_in_output"))
        if path.endswith("/chat/completions"):
            choice = {"index": 0, "message": {"role": "assistant", "content": text}}
            kind = "chat.completion"
        else:
            choice, kind = {"index": 0, "text": text}, "text_completion"
        completion = {
            "id": "cmpl-1",
            "object": kind,
            "created": 0,
            "model": body["model"],
            "choices": [{**choice, "finish_reason": "stop"}],
            "usage": USAGE,
        }
        return 200, completion


def cut(text, stops, keep):
    """``text`` up to the first of ``stops`` in it, which is kept when ``keep``."""
    found = [(text.find(stop), stop) for stop in stops if stop in text]
    if not found:
        return text
    at, stop = min(found)
    return text[: at + len(stop)] if keep else text[:at]


class FakeOpenAIHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        status, reply = self.server.answer(self.path, self.headers, body)
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def model_requests(server):
    return [r for r in server.requests if r["body"]["model"] != JUDGE_MODEL]


FAKE_OPENAI = FakeOpenAI()
BASE_URL = f"http://{LOOPBACK}:{FAKE_OPENAI.server_port}/v1"
CHAT = Endpoint("hosted_vllm/gpt-test", BASE_URL, "test-key", 7, 64)
TEXT = Endpoint("hosted_vllm/test-model", BASE_URL, "test-key", 7, 64)


@pytest.fixture(scope="module", autouse=True)
def fake_openai():
    threading.Thread(target=FAKE_OPENAI.serve_forever, daemon=True).start()
    yield FAKE_OPENAI
    FAKE_OPENAI.shutdown()
    FAKE_OPENAI.server_close()


@pytest.fixture
def serve(monkeypatch, dr_tulu_tokenizers):
    """Sets the fake server's replies, its status and its judge for one test; it
    forgets the requests of the tests before."""
    monkeypatch.setattr(FAKE_OPENAI, "requests", [])

    def replying(*replies, status=200, judge=None):
        monkeypatch.setattr(FAKE_OPENAI, "replies", list(replies))
        monkeypatch.setattr(FAKE_OPENAI, "status", status)
        monkeypatch.setattr(FAKE_OPENAI, "judge", judge)
        return FAKE_OPENAI

    return replying


def fields(request):
    return {
        name: value
        for name, value in request["body"].items()
        if name not in ("messages", "prompt")
    }


def attempt(tmp_path, number=1):
    return tmp_path / "task" / "dr-tulu" / str(number)


def test_the_answer_is_the_boxed_answer_and_its_quotes_the_cited_snippets(
    serve, tmp_path
):
    serve(SEARCH, citing("Delta"))

    answer = answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    assert answer.error is None
    assert answer.text == ANSWER
    (quote,) = answer.quotes
    assert quote["document"] == "d1"
    assert quote["text"].startswith("Title: Delta\nURL: https://toy/d1\nSnippet: ")
    assert answer.audit["cited"] == [
        {
            "id": answer.audit["cited_ids"][0],
            "tool": "google_search",
            "docid": "d1",
            "title": "Delta",
            "url": "https://toy/d1",
        }
    ]
    assert answer.audit["tool_calls"] == {"google_search": 1}
    assert answer.audit["answered_by"] == "search_agent"


def test_the_prompt_is_dr_tulus_word_for_word_in_its_exact_answer_mode(serve, tmp_path):
    server = serve(SEARCH, citing("Delta"))

    answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    first = model_requests(server)[0]["body"]["messages"]
    assert first == [
        {"role": "system", "content": PROMPT["system_prompt"]},
        {
            "role": "user",
            "content": TASK.question
            + "\n\n"
            + PROMPT["additional_instructions"]["exact_answer"],
        },
    ]


def test_every_call_has_the_model_seed_and_max_tokens_and_no_sampling_parameter(
    serve, tmp_path
):
    server = serve(SEARCH, citing("Delta"))

    answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    requests = model_requests(server)
    assert len(requests) == 2
    for request in requests:
        assert request["path"] == "/v1/chat/completions"
        assert request["authorization"] == "Bearer test-key"
        assert fields(request) == {
            "model": "gpt-test",
            "seed": 7,
            "max_tokens": 64,
            "stop": ["</call_tool>", "</call>"],
        }


def test_without_a_seed_or_max_tokens_each_call_gets_dr_tulus_budget_left(
    serve, tmp_path
):
    server = serve(SEARCH, citing("Delta"))
    endpoint = Endpoint(CHAT.model, BASE_URL, "test-key")

    answer_toy(TASK, endpoint, tmp_path / "task", runs_dir=tmp_path / "runs")

    sent = [fields(request) for request in model_requests(server)]
    assert all(set(fields) == {"model", "max_tokens", "stop"} for fields in sent)
    first, second = (fields["max_tokens"] for fields in sent)
    assert 32_000 > first > second


def test_a_self_hosted_model_gets_text_completions_with_its_chat_template(
    serve, tmp_path
):
    server = serve(SEARCH, citing("Delta"))

    answer = answer_toy(TASK, TEXT, tmp_path / "task", runs_dir=tmp_path / "runs")

    assert answer.error is None
    assert answer.text == ANSWER
    requests = model_requests(server)
    assert [request["path"] for request in requests] == ["/v1/completions"] * 2
    for request in requests:
        assert fields(request) == {
            "model": "test-model",
            "seed": 7,
            "max_tokens": 64,
            "stop": ["</call_tool>", "</call>"],
            "include_stop_str_in_output": True,
        }
    user = TASK.question + "\n\n" + PROMPT["additional_instructions"]["exact_answer"]
    assert requests[0]["body"]["prompt"] == (
        f"<|system|>{PROMPT['system_prompt']}\n<|user|>{user}\n<|assistant|>"
    )
    assert requests[1]["body"]["prompt"].startswith(requests[0]["body"]["prompt"])


@pytest.mark.parametrize(
    ("model", "why"),
    [
        ("hosted_vllm/no-such-model", "could not load the tokenizer no-such-model"),
        ("hosted_vllm/untemplated-model", "the tokenizer's chat template failed"),
    ],
)
def test_a_self_hosted_model_without_its_chat_template_fails_unasked(
    serve, tmp_path, model, why
):
    server = serve(SEARCH, citing("Delta"))
    endpoint = Endpoint(model, BASE_URL, "test-key")

    answer = answer_toy(TASK, endpoint, tmp_path / "task", runs_dir=tmp_path / "runs")

    assert answer.error.startswith("DrTuluError: TemplateError: ")
    assert why in answer.error
    assert answer.text == ""
    assert model_requests(server) == []


def test_search_is_the_passages_given_alone_snippets_cut_to_100_tokens(serve, tmp_path):
    server = serve(SEARCH, citing("Delta"))

    answer = answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    shown = last_tool_output(model_requests(server)[1]["body"])
    cut_delta = ROWS[0]["contents"].encode()[:100].decode()
    assert cut_delta.startswith(DELTA)
    assert f"Snippet: {cut_delta.removeprefix(DELTA).strip()}\n</snippet>" in shown
    assert "URL: https://toy/d1" in shown
    assert answer.audit["other_requests"] == []
    calls = method.read_calls(attempt(tmp_path) / "calls.jsonl")
    assert {call["url"] for call in calls} == {f"{BASE_URL}/chat/completions"}


def test_a_browse_shows_the_passage_at_its_url_and_can_be_cited(serve, tmp_path):
    browse = '<call_tool name="browse_webpage">https://toy/a1</call_tool>'
    serve(browse, citing_webpage)

    answer = answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    (quote,) = answer.quotes
    assert quote["document"] == "a1"
    assert quote["text"].endswith(f"Snippet: {ROWS[1]['contents']}")
    assert answer.audit["tool_calls"] == {"browse_webpage": 1}


def test_usage_counts_every_call_the_endpoint_answered(serve, tmp_path):
    server = serve(SEARCH, SEARCH, citing("Delta"))

    answer = answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    calls = len(model_requests(server))
    assert calls == 3
    assert answer.usage == {
        CHAT.model: {
            "tokens": {"prompt": 30, "completion": 60, "total": 90},
            "usd": None,
            "calls": 3,
        }
    }
    assert answer.audit["model_calls"] == 3


# dr-agent tries a call 3 times; litellm's OpenAI client, for a text completion, 3 more
# times each (its 2 retries), and its own chat handler for hosted_vllm none.
@pytest.mark.parametrize(("endpoint", "tries"), [(CHAT, 3), (TEXT, 9)])
def test_a_failing_endpoint_is_retried_as_dr_agent_retries_and_every_try_counted(
    serve, tmp_path, endpoint, tries
):
    server = serve(SEARCH, status=500)

    answer = answer_toy(TASK, endpoint, tmp_path / "task", runs_dir=tmp_path / "runs")

    assert answer.error.startswith("DrTuluError: Exception: API call failed")
    assert len(model_requests(server)) == tries
    calls = {"tokens": None, "usd": None, "calls": tries}
    assert answer.usage == {endpoint.model: calls}


def test_with_no_answer_the_closing_answer_agent_answers(serve, tmp_path):
    server = serve("I am not sure yet.", f"\\boxed{{{ANSWER}}}</answer>")

    answer = answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    assert answer.text == ANSWER
    assert answer.audit["answered_by"] == "answer_agent"
    closing = model_requests(server)[1]["body"]["messages"]
    assert closing[-1] == {
        "role": "user",
        "content": "Now please generate an answer based on the search results by "
        "far.<answer>",
    }


def test_the_eleventh_tool_call_is_refused_as_dr_tulu_allows_ten(serve, tmp_path):
    serve(*[SEARCH] * (OVER_LIMIT_CALLS + 1), f"\\boxed{{{ANSWER}}}</answer>")

    answer = answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    assert answer.text == ANSWER
    assert answer.audit["tool_calls"] == {"google_search": OVER_LIMIT_CALLS}
    assert answer.audit["tool_calls_over_limit"] == 1
    assert answer.audit["answered_by"] == "answer_agent"


def test_an_id_no_tool_showed_cites_nothing_and_is_kept_in_the_audit(serve, tmp_path):
    serve(SEARCH, citing("Nowhere"))

    answer = answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    assert answer.quotes == []
    assert answer.audit["cited_ids"] == ["made-up-0"]
    assert answer.audit["unknown_cited_ids"] == ["made-up-0"]


def test_the_key_is_in_no_log_and_the_environments_openai_key_is_not_sent(
    serve, tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", JUDGE_KEY)
    server = serve(SEARCH, citing("Delta"))

    answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    assert {r["authorization"] for r in model_requests(server)} == {"Bearer test-key"}
    for path in attempt(tmp_path).rglob("*"):
        if path.is_file():
            assert "test-key" not in path.read_text(encoding="utf-8", errors="replace")


def test_a_model_at_another_url_without_a_key_is_sent_dr_tulus_dummy_key(
    serve, tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", JUDGE_KEY)
    server = serve(SEARCH, citing("Delta"))
    endpoint = Endpoint(CHAT.model, BASE_URL)

    answer_toy(TASK, endpoint, tmp_path / "task", runs_dir=tmp_path / "runs")

    assert {r["authorization"] for r in model_requests(server)} == {"Bearer dummy-key"}


@pytest.mark.parametrize("model", ["hosted_vllm/test-model", "anthropic/claude-x"])
def test_a_model_without_a_base_url_is_refused_unless_openais(tmp_path, model):
    answer = answer_toy(TASK, Endpoint(model), tmp_path / "task")

    assert answer.error.startswith(f"DrTuluError: {model} needs a base URL")
    assert not (tmp_path / "task").exists()


def test_an_openai_model_at_another_url_is_refused_unasked(tmp_path):
    answer = answer_toy(
        TASK, Endpoint("openai/gemma", BASE_URL, "test-key"), tmp_path / "task"
    )

    assert answer.error == (
        f"DrTuluError: openai/gemma at {BASE_URL} is refused: dr-agent would call it "
        "as hosted_vllm/openai/gemma; name it hosted_vllm/gemma"
    )
    assert not (tmp_path / "task").exists()


def test_an_openai_model_without_a_base_url_goes_to_openai_with_its_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", JUDGE_KEY)

    called = method.resolved(Endpoint("openai/gpt-test"))

    assert called.base_url == method.DEFAULT_BASE_URL
    assert called.api_key == JUDGE_KEY


def test_a_cancelled_run_asks_nothing(serve, tmp_path):
    server = serve(SEARCH)
    cancel = threading.Event()
    cancel.set()

    answer = answer_toy(TASK, CHAT, tmp_path / "task", cancel=cancel)

    assert answer.error == f"DrTuluError: {method.CANCELLED}"
    assert server.requests == []


def test_each_attempt_logs_to_a_folder_of_its_own(serve, tmp_path):
    serve(SEARCH, citing("Delta"))

    for _ in range(2):
        answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    for number in (1, 2):
        logs = attempt(tmp_path, number)
        assert sorted(path.name for path in logs.iterdir()) == [
            "calls.jsonl",
            "command.json",
            "input.json",
            "out",
            "stderr.txt",
            "stdout.txt",
        ]
        assert (logs / "out" / "result.json").is_file()


def test_the_index_is_built_once_for_the_same_passages(tmp_path):
    cache = tmp_path / "indexes"

    first = method.cached_index(ROWS, cache)
    second = method.cached_index(list(ROWS), cache)
    other = method.cached_index(ROWS[:1], cache)

    assert first == second != other
    assert sorted(path.name for path in cache.iterdir()) == sorted(
        [first.name, other.name]
    )
    lines = (first / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == ROWS


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("<think>a</think>b <answer>c</answer>", "c"),
        ("<think>a</think>no tag", "no tag"),
        ("<answer>x <cite id=s-0>y</cite></answer> after", "x <cite id=s-0>y</cite>"),
    ],
)
def test_the_answers_text_is_what_the_workflow_takes_its_response_from(text, answer):
    assert method.answer_text(text) == answer


CITES = (
    '<cite id="a-0,b-1">one</cite> <cite id=c-2>two</cite> <cite ids="d-3"/> '
    '<cite id=\'e-4\'/> <cite id="f-5">across\nlines</cite> <cite id="g-6, h-7"/>'
)


def test_the_cited_ids_are_read_as_dr_tulus_evaluation_reads_them():
    assert method.cited_ids(CITES) == ["a-0", "b-1", "c-2"]


def test_a_lenient_reading_reads_every_cite_tags_ids_closed_on_a_claim_or_not():
    assert method.leniently_cited_ids(CITES) == [
        *("a-0", "b-1", "c-2", "d-3", "e-4", "f-5", "g-6", "h-7")
    ]


def citing_closed_at_once(body):
    """An answer citing the last Delta and Alpha snippets in one tag closed at once,
    as gpt-4.1-mini writes them."""
    shown = {name: cid for cid, name in SNIPPET.findall(last_tool_output(body))}
    tag = f'<cite id="{shown["Delta"]},{shown["Alpha"]}"/>'
    return f"<answer>Delta Co.{tag} \\boxed{{{ANSWER}}}</answer>"


def test_a_tag_closed_at_once_cites_officially_nothing_but_is_kept_for_a_rescore(
    serve, tmp_path
):
    serve(
        '<call_tool name="google_search">Delta chip Alpha factory</call_tool>',
        citing_closed_at_once,
    )

    answer = answer_toy(TASK, CHAT, tmp_path / "task", runs_dir=tmp_path / "runs")

    assert answer.error is None
    assert answer.quotes == []
    audit = answer.audit
    assert audit["cited_ids"] == []
    (tag,) = audit["cite_tags"]
    assert tag.startswith('<cite id="') and tag.endswith('"/>')
    assert [quote["document"] for quote in audit["lenient_quotes"]] == ["d1", "a1"]
    assert [c["docid"] for c in audit["cited"]] == ["d1", "a1"]
    assert audit["lenient_cited_ids"] == [c["id"] for c in audit["cited"]]


@pytest.mark.parametrize(
    "benchmark",
    [name for name in run.benchmark_choices() if not name.startswith("multihop-rag")],
)
def test_run_refuses_every_benchmark_but_multihop_rag(benchmark, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DOTENV", tmp_path / ".env")
    arguments = [
        f"--benchmark={benchmark}",
        "--method=dr-tulu",
        f"--model={CHAT.model}",
        f"--runs-dir={tmp_path / 'runs'}",
    ]

    with pytest.raises(
        SystemExit, match="^dr-tulu is connected only to multihop-rag, not "
    ):
        run.main(arguments)


CHIP_TASK = "4"


def chip_task():
    return next(task for task in multihop_rag.tasks() if task.id == CHIP_TASK)


def browsing_alpha(body):
    """DR Tulu browsing the URL of the Alpha snippet it was shown."""
    (url,) = re.findall(r"Title: Alpha\nURL: (\S+)", last_tool_output(body))
    return f'<call_tool name="browse_webpage">{url}</call_tool>'


def citing_delta_and_the_page(body):
    """DR Tulu's answer citing the Delta snippet and the webpage it was shown."""
    snippets = {name: cid for cid, name in SNIPPET.findall(body["prompt"])}
    (page,) = WEBPAGE.findall(last_tool_output(body))
    return (
        f'<answer><cite id="{snippets["Delta"]},{page}">Delta Co expects its chip in '
        f"2024.</cite> \\boxed{{Delta Co}}</answer>"
    )


def parsing_and_judging(body):
    schema = body["response_format"]["json_schema"]["name"]
    if schema == "Citations":
        return json.dumps({"ranges": []})
    return json.dumps({"verdict": "correct"})


def test_a_multihop_rag_reply_citing_snippets_scores_exactly_their_lines(
    serve, multihop_rag_downloads, tmp_path, monkeypatch
):
    serve(
        '<call_tool name="google_search">Delta chip Alpha employ</call_tool>',
        browsing_alpha,
        citing_delta_and_the_page,
        judge=parsing_and_judging,
    )
    monkeypatch.setenv("OPENAI_BASE_URL", BASE_URL)
    monkeypatch.setenv("OPENAI_API_KEY", JUDGE_KEY)
    monkeypatch.setattr(run, "DOTENV", tmp_path / ".env")
    ids = tmp_path / "ids.txt"
    ids.write_text(f"{CHIP_TASK}\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"

    run.main(
        [
            "--benchmark=multihop-rag",
            "--method=dr-tulu",
            f"--model={TEXT.model}",
            f"--base-url={BASE_URL}",
            f"--runs-dir={runs_dir}",
            f"--ids={ids}",
        ]
    )
    folder = runs_dir / "multihop-rag" / "dr-tulu" / safe_name(TEXT.model)
    score.main([str(folder)])

    answer = json.loads((folder / CHIP_TASK / "answer.json").read_text())
    verdict = json.loads((folder / CHIP_TASK / "verdict.json").read_text())
    task = chip_task()
    haystack = multihop_rag.haystack(task.documents).split("\n")
    assert task.gold["evidence_lines"] == [5, 13]
    assert haystack[3].startswith("[DOC] Alpha")
    assert haystack[12].startswith("[DOC] Delta")
    # The Delta snippet is 100 bytes of its passage, its front matter and then
    # "Profits rose. Delta Co expects its new chip to "; the page is Alpha's passage.
    assert answer["text"] == "Delta Co"
    cited = multihop_rag.cited_lines(task.documents, answer["quotes"])
    assert cited == {4, 5, 6, 7, 8, 13, 14}
    assert verdict["metrics"] == {
        "ans": 1,
        "evid": 1,
        "joint": 1,
        "citation_recall": 1.0,
        "citation_precision": pytest.approx(2 / 7),
        "citation_f1": pytest.approx(4 / 9),
    }
    assert list((runs_dir / "indexes" / "dr-tulu").iterdir())


def citing_both_unboxed(body):
    """An answer citing the last Delta and Alpha snippets, with no boxed answer, so
    its whole text, cite tags and all, is the reply."""
    shown = {name: cid for cid, name in SNIPPET.findall(last_tool_output(body))}
    cite = (
        f'<cite id="{shown["Delta"]},{shown["Alpha"]}">Delta Co ships in 2024.</cite>'
    )
    return f"<answer>{cite} So, Delta Co.</answer>"


def parsing_lines_from_cite_tags(body):
    """Luna's parse reading lines 0 to 7 from a reply that still has its cite tags,
    the digits of their ids; none from one without; and its judge, correct."""
    schema = body["response_format"]["json_schema"]["name"]
    if schema == "Citations":
        tagged = "<cite" in body["messages"][-1]["content"]
        return json.dumps({"ranges": [{"start": 0, "end": 7}] if tagged else []})
    return json.dumps({"verdict": "correct"})


def test_a_multihop_rag_replys_cite_ids_are_never_read_as_its_lines(
    serve, multihop_rag_downloads, tmp_path, monkeypatch
):
    server = serve(
        '<call_tool name="google_search">Delta chip Alpha employ</call_tool>',
        citing_both_unboxed,
        judge=parsing_lines_from_cite_tags,
    )
    monkeypatch.setenv("OPENAI_BASE_URL", BASE_URL)
    monkeypatch.setenv("OPENAI_API_KEY", JUDGE_KEY)
    monkeypatch.setattr(run, "DOTENV", tmp_path / ".env")
    ids = tmp_path / "ids.txt"
    ids.write_text(f"{CHIP_TASK}\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"

    run.main(
        [
            "--benchmark=multihop-rag",
            "--method=dr-tulu",
            f"--model={TEXT.model}",
            f"--base-url={BASE_URL}",
            f"--runs-dir={runs_dir}",
            f"--ids={ids}",
        ]
    )

    folder = runs_dir / "multihop-rag" / "dr-tulu" / safe_name(TEXT.model)
    answer = json.loads((folder / CHIP_TASK / "answer.json").read_text())
    assert "<cite id=" in answer["text"]
    assert json.loads(answer["answer_parsed"]) == {
        "answer": answer["text"],
        "lines": [],
    }
    parse = next(
        r["body"] for r in server.requests if r["body"]["model"] == JUDGE_MODEL
    )
    assert "<cite" not in parse["messages"][-1]["content"]
    task = chip_task()
    cited = multihop_rag.cited_lines(task.documents, answer["quotes"])
    assert cited == {4, 13, 14}


def test_versions_name_the_installed_dr_agent():
    assert method.versions()["dr-agent"] == importlib.metadata.version("dr-agent")


@pytest.mark.live
def test_a_real_model_answers_from_two_passages(tmp_path):
    dotenv.load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")

    answer = answer_toy(
        TASK, Endpoint("openai/gpt-4.1-mini"), tmp_path / "task", runs_dir=tmp_path
    )

    assert answer.error is None
    assert "Delta" in answer.text
