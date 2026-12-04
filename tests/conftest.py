import json
import os
import re
import sys
import types
import zlib

# litellm downloads its model price map on import unless told to use its bundled copy.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import huggingface_hub
import jinja2
import litellm
import pytest
from pydantic import BaseModel

from demo_evals.benchmarks import BENCHMARKS
from demo_evals.benchmarks.multihop_rag import multihop_rag
from demo_evals.core import Endpoint, Task, Verdict
from demo_evals.judge import ask as ask_judge
from demo_evals.judge import model as judge_model
from demo_evals.methods.claude_code import claude_code
from demo_evals.methods.llm_rag import multihop_rag as llm_rag_multihop_rag


def as_before_identities(run_json):
    """Rewrites ``run_json`` as ``run`` wrote it before run identities: a list of its
    invocations, whose arguments had no seed; returns that list."""
    invocations = json.loads(run_json.read_text(encoding="utf-8"))["invocations"]
    for invocation in invocations:
        del invocation["arguments"]["seed"]
    run_json.write_text(json.dumps(invocations), encoding="utf-8")
    return invocations


TOY_VARIANTS = ("small", "large")
TOY_TASKS = [
    Task(
        id="students",
        question="How many students are enrolled across both universities?",
        instructions="Reply with the number only.",
        documents={
            "Alpha": "Alpha University has 100 students.",
            "Beta": "Beta University has 200 students.",
        },
        gold="300",
        metadata={"language": "en"},
    ),
    Task(
        id="loss",
        question="Which company reported a net loss?",
        instructions="Reply with its name only.",
        documents={"Gamma": "GAMMA INC reported a net income of -5."},
        gold="GAMMA INC",
        metadata={"language": "en"},
    ),
    Task(
        id="revenue",
        question="哪家公司的营业收入最高？",
        instructions="只回答公司名。",
        documents={
            "Report 1": "甲公司年报：营业收入500亿元。",
            "Report 2": "乙公司年报：营业收入300亿元。",
        },
        gold="甲公司",
        metadata={"language": "zh"},
    ),
]


TOY_JUDGE_SYSTEM = "Say whether the answer is the gold."
TOY_JUDGE_PROMPT = jinja2.Template(
    "Question: {{ question }}\nGold: {{ gold }}\nAnswer: {{ answer }}",
    undefined=jinja2.StrictUndefined,
)


class Judgement(BaseModel):
    right: bool


def toy_score(task, answer_text, quotes=(), run=None):
    """1 if the judge says ``answer_text`` is ``task``'s gold, else 0."""
    user = TOY_JUDGE_PROMPT.render(
        question=task.question, gold=task.gold, answer=answer_text
    )
    model = judge_model()
    reply = ask_judge(TOY_JUDGE_SYSTEM, user, Judgement, model=model, run=run)
    return Verdict(score=int(reply.right), model=model)


@pytest.fixture
def toy_benchmark(monkeypatch):
    """Plugs ``toy`` into ``BENCHMARKS``: a benchmark whose every variant's tasks are
    its ``served``, ``TOY_TASKS`` unless set, and whose judge says whether an answer is
    the gold. Returns it; its ``loads`` lists each variant its tasks were asked for."""
    toy = types.SimpleNamespace(
        VARIANTS=TOY_VARIANTS, served=TOY_TASKS, loads=[], score=toy_score
    )

    def tasks(variant):
        toy.loads.append(variant)
        return iter(toy.served)

    toy.tasks = tasks
    monkeypatch.setitem(BENCHMARKS, "toy", toy)
    return toy


MULTIHOP_RAG_CORPUS = [
    {
        "title": "Alpha",
        "source": "Wire",
        "published_at": "2023-10-01T12:00:00+00:00",
        "body": "Alpha Corp opened a new factory in Ohio on Monday. It will employ 500 "
        "people.\n\n\nThe mayor praised the move!  Critics were less sure?\r\n"
        "Sales rose 5% in Q3.",
    },
    {
        "title": "Beta",
        "source": "Herald",
        "published_at": "2023-11-02T08:00:00+00:00",
        "body": "Beta Inc said its chief executive, Dana Reyes, will step down in "
        "December. The board thanked her. analysts expect a successor soon.",
    },
    {
        "title": "Alpha",
        "source": "Wire",
        "published_at": "2023-10-01T12:00:00+00:00",
        "body": "Short.",
    },
    {
        "title": "Gamma",
        "source": "Wire",
        "published_at": "2023-09-15T00:00:00+00:00",
        "body": 'Gamma Ltd reported record revenue of $2 billion. "We are thrilled," '
        "its founder said.",
    },
    {
        "title": "Delta",
        "source": "Herald",
        "published_at": "2023-12-24T00:00:00+00:00",
        "body": "Profits rose. Delta Co expects its new chip to ship to customers in "
        "2024. 3 suppliers agreed.",
    },
    {
        "title": "Epsilon",
        "source": "Wire",
        "published_at": "2023-08-01T00:00:00+00:00",
        "body": "Epsilon is a distractor about the weather. It rained.",
    },
]
MULTIHOP_RAG_QUERIES = [
    {
        "query": "Did both Alpha Corp and Beta Inc announce changes?",
        "answer": "Yes",
        "question_type": "comparison_query",
        "evidence_list": [
            {
                "title": "Alpha",
                "fact": "Alpha Corp opened a new factory in Ohio on Monday.",
            },
            {
                "title": "Beta",
                "fact": "Beta Inc said its chief executive, Dana Reyes, will step "
                "down in December.",
            },
        ],
    },
    {
        "query": "Who won?",
        "answer": "Insufficient information.",
        "question_type": "null_query",
        "evidence_list": [],
    },
    {
        "query": "What did Zeta build?",
        "answer": "A bridge",
        "question_type": "inference_query",
        "evidence_list": [{"title": "Zeta", "fact": "Zeta built a bridge."}],
    },
    {
        "query": "When did Gamma report?",
        "answer": "September",
        "question_type": "temporal_query",
        "evidence_list": [
            {"title": "Gamma", "fact": "This sentence is in no article of the corpus."}
        ],
    },
    {
        "query": "Which company expects its new chip to ship in 2024?",
        "answer": "Delta Co",
        "question_type": "inference_query",
        "evidence_list": [
            {
                "title": "Delta",
                "fact": "Profits rose. Delta Co expects its new chip to ship to "
                "customers in 2024.",
            },
            {"title": "Alpha", "fact": "It will  employ 500\npeople."},
            {"title": "Alpha", "fact": "It will employ 500 people."},
        ],
    },
    {
        "query": "Was Gamma's revenue reported before Beta's board thanked its CEO?",
        "answer": "Yes",
        "question_type": "temporal_query",
        "evidence_list": [
            {
                "title": "Gamma",
                "fact": "Gamma Ltd reported record revenue of $2 billion.",
            },
            {
                "title": "Beta",
                "fact": "The board thanked her. analysts expect a successor soon.",
            },
        ],
    },
]


MULTIHOP_RAG_FILES = {
    "corpus.json": MULTIHOP_RAG_CORPUS,
    "MultiHopRAG.json": MULTIHOP_RAG_QUERIES,
}
FILLER_ARTICLES = 300
MULTIHOP_RAG_FILLERS = [
    {
        "title": f"Filler {number}",
        "source": "Gazette",
        "published_at": "2023-07-01T00:00:00+00:00",
        "body": f"Filler {number} is about the tides. Nothing else happened.",
    }
    for number in range(FILLER_ARTICLES)
]


@pytest.fixture
def multihop_rag_downloads(tmp_path, monkeypatch):
    """Serves ``MULTIHOP_RAG_FILES``, ``MULTIHOP_RAG_CORPUS`` and
    ``MULTIHOP_RAG_QUERIES`` unless a fixture changes them, in place of MultiHop-RAG's
    files; returns the keyword arguments of each download request."""
    requests = []

    def hf_hub_download(repo_id, filename, **kwargs):
        requests.append({"repo_id": repo_id, "filename": filename, **kwargs})
        path = tmp_path / filename
        path.write_text(json.dumps(MULTIHOP_RAG_FILES[filename]), encoding="utf-8")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    return requests


@pytest.fixture
def multihop_rag_fillers(multihop_rag_downloads, monkeypatch):
    """Serves MultiHop-RAG's corpus with ``MULTIHOP_RAG_FILLERS`` after its articles,
    enough distractors for each variant's count to be its own; returns the keyword
    arguments of each download request."""
    corpus = MULTIHOP_RAG_CORPUS + MULTIHOP_RAG_FILLERS
    monkeypatch.setitem(MULTIHOP_RAG_FILES, "corpus.json", corpus)
    return multihop_rag_downloads


@pytest.fixture
def judge_replies(monkeypatch):
    """Makes the judge answer with the given JSON text, without a network call; returns
    the keyword arguments of every completion request."""
    requests = []
    real_completion = litellm.completion

    def reply_with(content):
        def completion(**kwargs):
            requests.append(kwargs)
            return real_completion(**kwargs, mock_response=content)

        monkeypatch.setattr(litellm, "completion", completion)
        return requests

    return reply_with


@pytest.fixture
def tokens_are_characters(monkeypatch):
    """Makes litellm's tokenizer give one token a character, and a request's tokens
    the characters of its messages' contents, so that a test can count them."""

    def token_counter(model, messages, **kwargs):
        return sum(len(message["content"]) for message in messages)

    monkeypatch.setattr(litellm, "token_counter", token_counter)
    monkeypatch.setattr(litellm, "encode", lambda model, text: list(map(ord, text)))
    monkeypatch.setattr(
        litellm, "decode", lambda model, tokens: "".join(map(chr, tokens))
    )


@pytest.fixture
def litellm_window(monkeypatch):
    """Makes litellm know every model's context window as the given number of tokens,
    or no model's with ``None``."""

    def know(window):
        def get_model_info(model, **kwargs):
            if window is None:
                raise litellm.exceptions.ModelNotMappedError(f"{model} is not mapped")
            return {"max_input_tokens": window}

        monkeypatch.setattr(litellm, "get_model_info", get_model_info)

    return know


@pytest.fixture
def method_and_judge(monkeypatch):
    """Makes litellm answer the judge's model with ``judge`` and any other model with
    ``method``, each a reply's text, an exception to raise, or a function of the
    request giving one, without a network call; returns the requests each gets from
    then on, as ``{"method": [...], "judge": [...]}``."""
    real_completion = litellm.completion

    def reply_with(method, judge):
        requests = {"method": [], "judge": []}

        def completion(**request):
            asked = "judge" if request["model"] == judge_model() else "method"
            requests[asked].append(request)
            reply = method if asked == "method" else judge
            reply = reply(request) if callable(reply) else reply
            if isinstance(reply, Exception):
                raise reply
            return real_completion(**request, mock_response=reply)

        monkeypatch.setattr(litellm, "completion", completion)
        return requests

    return reply_with


USAGE = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
SCHEMA_REPLY = """Thought: one row per fact.
<schema>
class Row(BaseModel):
    fact: str


class Parse(BaseModel):
    rows: list[Row]
</schema>"""
MODEL_ANSWER = "Adding them up.\nThe answer is: 300"
SHOWN_SUMMARY_ID = re.compile(r"^### Document ID: (\S+)$", re.MULTILINE)
EXAMPLES = "\n\nExamples:"


def _stage_reply(request):
    """A reply that lets each r3trace stage finish: notes quoting the whole document, the
    schema above, one row per document, then ``MODEL_ANSWER`` citing every summary it
    was shown, as r3trace's own test fake gives them."""
    schema = request.get("response_format", {}).get("json_schema")
    if schema is None:
        return SCHEMA_REPLY
    if schema["name"] == "RelevanceSummary":
        document = request["messages"][-1]["content"]
        reply = {"summary": "Some notes.", "quotes": [document], "provenance_ids": []}
        return json.dumps({k: reply[k] for k in schema["schema"]["properties"]})
    if schema["name"] == "ReasoningAnswer":
        instructions = request["messages"][0]["content"].partition(EXAMPLES)[0]
        ids = {"summary_ids": SHOWN_SUMMARY_ID.findall(instructions), "parse_ids": []}
        return json.dumps({"answer": MODEL_ANSWER, "provenance_ids": ids})
    return json.dumps({"parse": {"rows": [{"fact": "a"}]}, "provenance_ids": []})


@pytest.fixture
def fake_model():
    """A ``litellm.completion`` that answers every r3trace request through litellm's own
    mock, recording each request in its ``requests``."""
    real_completion = litellm.completion

    def completion(**request):
        completion.requests.append(request)
        choice = {"index": 0, "message": {"content": _stage_reply(request)}}
        return real_completion(
            **request, mock_response={"choices": [choice], "usage": USAGE}
        )

    completion.requests = []
    return completion


MODEL_CLAIM = "The answer is: 300"
SHOWN_EVIDENCE = re.compile(r"^### (Quote|Document) ID: (\S+)$", re.MULTILINE)


@pytest.fixture
def claiming_model(fake_model):
    """``fake_model``, but r3trace's claims calls, where ``fake_model`` finds none, give
    one claim, ``MODEL_CLAIM``, resting on the last piece of evidence shown: at the
    sentence level the split call lists it and its linking call names that quote as
    direct support; at the document level the one call cites that document's summary."""
    real_completion = litellm.completion

    def completion(**request):
        schema = request.get("response_format", {}).get("json_schema", {})
        if schema.get("name") not in {"Claims", "Linking"}:
            return fake_model(**request)
        user = next(m for m in request["messages"] if m["role"] == "user")
        *_, (heading, id_) = SHOWN_EVIDENCE.findall(user["content"])
        if schema["name"] == "Linking":
            reply = {"direct": [id_], "context": []}
        elif heading == "Quote":
            reply = {"claims": [MODEL_CLAIM]}
        else:
            reply = {"claims": [{"text": MODEL_CLAIM, "document_ids": [id_]}]}
        choice = {"index": 0, "message": {"content": json.dumps(reply)}}
        return real_completion(
            **request, mock_response={"choices": [choice], "usage": USAGE}
        )

    return completion


@pytest.fixture
def model():
    """Makes a ``litellm.completion`` that replies the given text, with ``USAGE``,
    through litellm's own mock, recording each request in its ``requests``."""
    real_completion = litellm.completion

    def replying(text):
        def completion(**request):
            completion.requests.append(request)
            choice = {"index": 0, "message": {"content": text}}
            return real_completion(
                **request, mock_response={"choices": [choice], "usage": USAGE}
            )

        completion.requests = []
        return completion

    return replying


CLAUDE_CODE_MODEL_USAGE = {
    "claude-opus-5-5": {
        "inputTokens": 10,
        "outputTokens": 600,
        "cacheReadInputTokens": 38000,
        "cacheCreationInputTokens": 14000,
        "costUSD": 0.1,
    },
    "claude-haiku-4-5": {
        "inputTokens": 5,
        "outputTokens": 30,
        "cacheReadInputTokens": 100,
        "cacheCreationInputTokens": 0,
        "costUSD": 0.0081,
    },
}


def claude_code_result(text="300", **fields):
    """A Claude Code stream's ``result`` event replying ``text``, with ``fields``."""
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": text,
        "num_turns": 3,
        "duration_ms": 1234,
        "total_cost_usd": 0.1081,
        "usage": {
            "input_tokens": 4,
            "cache_read_input_tokens": 20000,
            "cache_creation_input_tokens": 4000,
            "output_tokens": 200,
        },
        "modelUsage": CLAUDE_CODE_MODEL_USAGE,
        "permission_denials": [],
        **fields,
    }


CLAUDE_CODE_ANSWERED = (claude_code_result(),)
FAKE_CLAUDE_TRANSCRIPT = '{"type": "user", "session": "main"}\n'
FAKE_CLAUDE_SUBAGENT = '{"type": "user", "agent": "a1"}\n'
FAKE_CLAUDE = r"""
import json, os, pathlib, re, sys, time

argv = sys.argv
if argv[1:] == ["--version"]:
    print("9.9.9 (Claude Code)")
    sys.exit(0)
cwd = pathlib.Path.cwd()
settings = pathlib.Path(argv[argv.index("--settings") + 1])
record = {
    "argv": argv,
    "cwd": str(cwd),
    "tmpdir": os.environ.get("TMPDIR"),
    "environment": sorted(os.environ),
    "stdin_is_dev_null": os.path.samestat(os.fstat(0), os.stat("/dev/null")),
    "files": {
        p.relative_to(cwd).as_posix(): p.read_bytes().decode(errors="surrogateescape")
        for p in sorted(cwd.rglob("*"))
        if p.is_file()
    },
    "settings_path": str(settings),
    "settings": json.loads(settings.read_text()),
}
with open(os.environ["FAKE_CLAUDE_RECORD"], "a") as file:
    file.write(json.dumps(record) + "\n")
if os.environ.get("FAKE_CLAUDE_WRITE"):
    (cwd / os.environ["FAKE_CLAUDE_WRITE"]).write_text("Edited by Claude Code.")
session = argv[argv.index("--session-id") + 1]
home = pathlib.Path.home() / ".claude"
project = pathlib.Path(os.environ.get("CLAUDE_CONFIG_DIR") or home) / "projects"
project = project / re.sub("[^A-Za-z0-9]", "-", str(cwd))
(project / session / "subagents").mkdir(parents=True)
(project / f"{session}.jsonl").write_text(os.environ["FAKE_CLAUDE_TRANSCRIPT"])
subagent = project / session / "subagents" / "agent-a1.jsonl"
subagent.write_text(os.environ["FAKE_CLAUDE_SUBAGENT"])
sys.stdout.buffer.write(pathlib.Path(os.environ["FAKE_CLAUDE_STREAM"]).read_bytes())
sys.stdout.flush()
time.sleep(float(os.environ.get("FAKE_CLAUDE_SLEEP", "0")))
sys.stderr.write(os.environ.get("FAKE_CLAUDE_STDERR", ""))
sys.exit(int(os.environ.get("FAKE_CLAUDE_EXIT", "0")))
"""


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    """Puts a fake ``claude`` first on PATH, with stand-ins for ``bwrap`` and
    ``socat``, and sets ``HOME`` and claude-code's sandbox root under ``tmp_path``. The
    fake writes what it was given (its arguments, folder, ``TMPDIR``, environment
    names, the files below it, each by its path there, and settings) to a record,
    overwrites the file at ``FAKE_CLAUDE_WRITE`` below its folder if that is set, and
    writes Claude Code's transcript, ``FAKE_CLAUDE_TRANSCRIPT``, and a subagent's,
    ``FAKE_CLAUDE_SUBAGENT``, where Claude Code writes them; then it prints the stream
    it was given, sleeps, writes the stderr and exits with the status.
    Returns a function that sets those, its events written one JSON a line with
    characters such as U+2028 raw; its ``calls()`` lists what each run was given."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "claude"
    fake.write_text(f"#!{sys.executable}\n{FAKE_CLAUDE}", encoding="utf-8")
    fake.chmod(0o755)
    for tool in claude_code.SANDBOX_TOOLS:
        (bin_dir / tool).write_text("#!/bin/sh\n")
        (bin_dir / tool).chmod(0o755)
    record = tmp_path / "calls.jsonl"
    stream = tmp_path / "stream.jsonl"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("FAKE_CLAUDE_RECORD", str(record))
    monkeypatch.setenv("FAKE_CLAUDE_STREAM", str(stream))
    monkeypatch.setenv("FAKE_CLAUDE_TRANSCRIPT", FAKE_CLAUDE_TRANSCRIPT)
    monkeypatch.setenv("FAKE_CLAUDE_SUBAGENT", FAKE_CLAUDE_SUBAGENT)
    monkeypatch.setattr(claude_code, "SANDBOX_ROOT", tmp_path / "ccbase")

    def reply(events=CLAUDE_CODE_ANSWERED, stderr="", exit_status=0, sleep=0):
        lines = (json.dumps(event, ensure_ascii=False) + "\n" for event in events)
        stream.write_text("".join(lines), encoding="utf-8")
        monkeypatch.setenv("FAKE_CLAUDE_STDERR", stderr)
        monkeypatch.setenv("FAKE_CLAUDE_EXIT", str(exit_status))
        monkeypatch.setenv("FAKE_CLAUDE_SLEEP", str(sleep))
        return reply

    def calls():
        if not record.exists():
            return []
        lines = record.read_text(encoding="utf-8").split("\n")
        return [json.loads(line) for line in lines if line]

    reply.calls = calls
    reply.path = str(fake)
    reply.stream = stream
    return reply


EMBEDDING_DIMENSIONS = 64
WORD = re.compile(r"[a-z0-9]+")
EMBEDDING_USD_PER_TOKEN = 1.3e-07


def bag_of_words(text):
    """``text``'s words, lower-cased, counted into ``EMBEDDING_DIMENSIONS`` buckets by
    their CRC32: a vector whose cosine similarity says how many words texts share."""
    vector = [0.0] * EMBEDDING_DIMENSIONS
    for word in WORD.findall(text.lower()):
        vector[zlib.crc32(word.encode()) % EMBEDDING_DIMENSIONS] += 1.0
    return vector


@pytest.fixture
def fake_embedder(monkeypatch):
    """Makes ``litellm.embedding`` answer each text with its :func:`bag_of_words`, a
    token a word, priced at ``EMBEDDING_USD_PER_TOKEN``, without a network call, and
    clears llm-rag's chunks and vectors kept in memory; returns it, its ``requests``
    each request it got. Set its ``error`` to an exception to have it raise that."""

    def embedding(**request):
        embedding.requests.append(request)
        if embedding.error is not None:
            raise embedding.error
        texts = request["input"]
        data = [
            {"object": "embedding", "index": i, "embedding": bag_of_words(text)}
            for i, text in enumerate(texts)
        ]
        tokens = sum(len(text.split()) for text in texts)
        usage = litellm.Usage(prompt_tokens=tokens, total_tokens=tokens)
        response = litellm.EmbeddingResponse(
            model=request["model"], data=data, usage=usage
        )
        response._hidden_params = {"response_cost": tokens * EMBEDDING_USD_PER_TOKEN}
        return response

    embedding.requests = []
    embedding.error = None
    monkeypatch.setattr(litellm, "embedding", embedding)
    llm_rag_multihop_rag.chunks.cache_clear()
    llm_rag_multihop_rag._matrices.clear()
    yield embedding
    llm_rag_multihop_rag.chunks.cache_clear()
    llm_rag_multihop_rag._matrices.clear()


LLM_RAG_EMBEDDER = Endpoint("text-embedding-3-large")


@pytest.fixture
def precompute_llm_rag(multihop_rag_downloads, fake_embedder):
    """Caches every MultiHop-RAG chunk's and task question's vector by the fake
    embedder in a cache, as llm-rag's precompute command does, then forgets the
    embedder's requests and the vectors kept in memory, so that a test sees only the
    calls made after; returns that function of the cache and the embedder."""

    def precompute(cache, embedder=LLM_RAG_EMBEDDER):
        llm_rag_multihop_rag.chunk_matrix(embedder, cache, embed=True)
        questions = llm_rag_multihop_rag.queries(multihop_rag.tasks())
        llm_rag_multihop_rag.query_vectors(questions, embedder, cache, embed=True)
        llm_rag_multihop_rag._matrices.clear()
        fake_embedder.requests.clear()

    return precompute


DR_TULU_TOKENIZERS = ("Qwen/Qwen3-0.6B", "test-model")
DR_TULU_UNTEMPLATED = "untemplated-model"
DR_TULU_CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
HF_SNAPSHOT = "0" * 40


@pytest.fixture
def dr_tulu_tokenizers(tmp_path, monkeypatch):
    """A Hugging Face cache, offline, in place of the Hub's, with a tokenizer of one
    token a byte and a chat template, ``DR_TULU_CHAT_TEMPLATE``, under each name of
    ``DR_TULU_TOKENIZERS``: the one dr-agent's MCP backend cuts snippets with, and the
    test model's; and the tokenizer without a chat template under
    ``DR_TULU_UNTEMPLATED``. dr-tulu's process inherits it."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {char: number for number, char in enumerate(alphabet)}
    tokens = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokens.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    tokens.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokens)
    home = tmp_path / "huggingface"
    for name in (DR_TULU_UNTEMPLATED, *DR_TULU_TOKENIZERS):
        repo = home / "hub" / f"models--{name.replace('/', '--')}"
        tokenizer.save_pretrained(repo / "snapshots" / HF_SNAPSHOT)
        tokenizer.chat_template = DR_TULU_CHAT_TEMPLATE
        (repo / "snapshots" / HF_SNAPSHOT / "config.json").write_text(
            json.dumps({"model_type": "gpt2"}), encoding="utf-8"
        )
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text(HF_SNAPSHOT, encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return tokenizer
