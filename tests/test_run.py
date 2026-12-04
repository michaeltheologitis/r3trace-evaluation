import dataclasses
import http.server
import json
import re
import threading
import time

import litellm
import pytest
import r3trace
import structlog
from conftest import TOY_TASKS, as_before_identities

from demo_evals import run
from demo_evals.benchmarks.multihop_rag import multihop_rag
from demo_evals.core import Endpoint, safe_name
from demo_evals.methods.llm import multihop_rag as llm_multihop_rag
from demo_evals.methods.llm_rag import embeddings
from demo_evals.methods.r3trace import r3trace as r3trace_method

MODEL = "hosted_vllm/test-model"
MODEL_FOLDER = safe_name(MODEL)
SLOW_CALL_SECONDS = 0.2
SERVED = {
    "object": "list",
    "data": [{"id": "test-model", "object": "model", "created": 0, "owned_by": "me"}],
}


@pytest.fixture(autouse=True)
def dotenv_file(tmp_path, monkeypatch):
    """A ``.env`` of the test's own in place of the repo's."""
    path = tmp_path / ".env"
    monkeypatch.setattr(run, "DOTENV", path)
    return path


@pytest.fixture
def model_server():
    """A local server answering ``GET <base_url>/models`` with ``SERVED``; returns its
    base URL and the ``Authorization`` header of each request."""
    authorizations = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            authorizations.append(self.headers.get("Authorization"))
            body = json.dumps(SERVED).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", authorizations
    server.shutdown()
    server.server_close()


@pytest.fixture
def model(fake_model, monkeypatch):
    monkeypatch.setattr(litellm, "completion", fake_model)
    return fake_model


def run_toy(runs_dir, *arguments):
    """Runs the toy benchmark with r3trace; returns the run's folder and its summary."""
    with structlog.testing.capture_logs() as logs:
        run.main(
            [
                "--benchmark=toy:small",
                "--method=r3trace",
                f"--model={MODEL}",
                f"--runs-dir={runs_dir}",
                *arguments,
            ]
        )
    (summary,) = [log for log in logs if log["event"] == "run_finished"]
    keys = ("answered", "failed", "retried", "skipped")
    return runs_dir / "toy-small" / "r3trace" / MODEL_FOLDER, {
        key: summary[key] for key in keys
    }


def counts(answered=0, failed=0, retried=0, skipped=0):
    return {
        "answered": answered,
        "failed": failed,
        "retried": retried,
        "skipped": skipped,
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_each_task_gets_a_folder_with_its_answer(toy_benchmark, model, tmp_path):
    folder, summary = run_toy(tmp_path / "runs", "--workers=2")

    assert summary == counts(answered=3)

    for task in TOY_TASKS:
        answer = read_json(folder / task.id / "answer.json")
        assert answer["task_id"] == task.id
        assert answer["metadata"] == task.metadata
        assert answer["text"] == "Adding them up.\nThe answer is: 300"
        assert answer["error"] is None
        assert answer["usage"][MODEL]["tokens"]["total"] > 0
        assert answer["seconds"] > 0
        assert "answer_parsed" not in answer
        assert not (folder / task.id / "parse").exists()


MULTIHOP_RAG_REPLY = "Yes, both did (lines 1 and 7)."
PARSED_LINES = '{"ranges": [{"start": 1, "end": 1}, {"start": 7, "end": 7}]}'
REPLY_PARSED = {"answer": MULTIHOP_RAG_REPLY, "lines": [1, 7]}
MULTIHOP_RAG_IDS = ["0", "5", "4"]
CHIP_QUESTION = "Which company expects its new chip to ship in 2024?"


def run_multihop_rag(runs_dir, *arguments):
    """Runs plain MultiHop-RAG with the plain LLM method; returns the run's folder and
    its summary."""
    with structlog.testing.capture_logs() as logs:
        run.main(
            [
                "--benchmark=multihop-rag",
                "--method=llm",
                f"--model={MODEL}",
                f"--runs-dir={runs_dir}",
                *arguments,
            ]
        )
    (summary,) = [log for log in logs if log["event"] == "run_finished"]
    keys = ("answered", "failed", "retried", "skipped", "parsed", "parse_failed")
    return runs_dir / "multihop-rag" / "llm" / MODEL_FOLDER, {
        key: summary[key] for key in keys
    }


def parse_counts(parsed=0, parse_failed=0, **others):
    return {**counts(**others), "parsed": parsed, "parse_failed": parse_failed}


def failing_on_the_chip_question(request):
    if CHIP_QUESTION in str(request["messages"]):
        return RuntimeError("the server is down")
    return MULTIHOP_RAG_REPLY


def test_each_reply_is_parsed_and_its_raw_text_kept(
    multihop_rag_downloads, method_and_judge, tmp_path
):
    method_and_judge(method=MULTIHOP_RAG_REPLY, judge=PARSED_LINES)

    folder, summary = run_multihop_rag(tmp_path / "runs")

    assert summary == parse_counts(answered=3, parsed=3)
    for task_id in MULTIHOP_RAG_IDS:
        answer = read_json(folder / task_id / "answer.json")
        assert answer["text"] == MULTIHOP_RAG_REPLY
        assert json.loads(answer["answer_parsed"]) == REPLY_PARSED
        assert "parse_error" not in answer
        assert list(answer["usage"]) == [MODEL]


def test_the_parse_call_is_recorded_in_the_task_folder(
    multihop_rag_downloads, method_and_judge, tmp_path
):
    method_and_judge(method=MULTIHOP_RAG_REPLY, judge=PARSED_LINES)

    folder, _ = run_multihop_rag(tmp_path / "runs")

    (call,) = read_json(folder / "5" / "parse" / "calls.json")
    assert call["kind"] == "judge"
    assert MULTIHOP_RAG_REPLY in call["prompt"][-1]["content"]
    assert call["output"] == PARSED_LINES
    assert (folder / "5" / "parse" / "transcript.yaml").exists()


def test_a_failed_reply_is_not_parsed(
    multihop_rag_downloads, method_and_judge, tmp_path
):
    requests = method_and_judge(method=failing_on_the_chip_question, judge=PARSED_LINES)

    folder, summary = run_multihop_rag(tmp_path / "runs")

    assert summary == parse_counts(answered=2, failed=1, parsed=2)
    failed = read_json(folder / "4" / "answer.json")
    assert failed["error"] == "RuntimeError: the server is down"
    assert "answer_parsed" not in failed
    assert not (folder / "4" / "parse").exists()
    assert not any(CHIP_QUESTION in str(r["messages"]) for r in requests["judge"])


def test_a_parse_failure_keeps_the_answer_and_a_rerun_only_parses_it(
    multihop_rag_downloads, method_and_judge, tmp_path
):
    method_and_judge(
        method=MULTIHOP_RAG_REPLY, judge=RuntimeError("the parser is down")
    )
    folder, summary = run_multihop_rag(tmp_path / "runs", "--limit=1")
    answer_path = folder / "0" / "answer.json"
    unparsed = read_json(answer_path)
    requests = method_and_judge(method=MULTIHOP_RAG_REPLY, judge=PARSED_LINES)

    _, rerun = run_multihop_rag(tmp_path / "runs", "--limit=1")

    assert summary == parse_counts(answered=1, parse_failed=1)
    assert unparsed["error"] is None
    assert unparsed["text"] == MULTIHOP_RAG_REPLY
    assert unparsed["parse_error"] == "RuntimeError: the parser is down"
    assert "answer_parsed" not in unparsed
    assert rerun == parse_counts(parsed=1)
    assert requests["method"] == []
    parsed = read_json(answer_path)
    assert json.loads(parsed.pop("answer_parsed")) == REPLY_PARSED
    assert parsed == {k: v for k, v in unparsed.items() if k != "parse_error"}
    rerun_again = run_multihop_rag(tmp_path / "runs", "--limit=1")[1]
    assert rerun_again == parse_counts(skipped=1)


def test_the_llm_methods_truncation_record_is_saved_in_the_answer(
    toy_benchmark, model, tokens_are_characters, litellm_window, tmp_path
):
    litellm_window(100)

    run.main(
        [
            "--benchmark=toy:small",
            "--method=llm",
            f"--model={MODEL}",
            f"--runs-dir={tmp_path / 'runs'}",
            "--limit=1",
        ]
    )

    folder = tmp_path / "runs" / "toy-small" / "llm" / MODEL_FOLDER
    truncation = read_json(folder / "students" / "answer.json")["truncation"]
    assert truncation["truncated"] is True
    assert truncation["window"] == 100
    assert truncation["budget"] == 90
    assert truncation["document_tokens_after"] < truncation["document_tokens_before"]


def test_r3trace_is_told_the_bare_name_of_a_benchmark_with_variants(
    toy_benchmark, monkeypatch, tmp_path
):
    questions = []

    def ask(question, documents, **kwargs):
        questions.append(question)
        raise RuntimeError("the server is down")

    def instructions_first(task):
        return f"{task.instructions}\n\n{task.question}"

    monkeypatch.setattr(r3trace, "run", ask)
    monkeypatch.setitem(r3trace_method.QUESTIONS, "toy", instructions_first)

    run.main(
        [
            "--benchmark=toy:small",
            "--method=r3trace",
            f"--model={MODEL}",
            f"--runs-dir={tmp_path / 'runs'}",
            "--limit=1",
        ]
    )

    task = TOY_TASKS[0]
    assert questions == [f"{task.instructions}\n\n{task.question}"]


def test_the_methods_quotes_are_saved_in_the_answer(
    multihop_rag_downloads, model, tmp_path
):
    run.main(
        [
            "--benchmark=multihop-rag",
            "--method=r3trace",
            f"--model={MODEL}",
            f"--runs-dir={tmp_path / 'runs'}",
            "--limit=1",
        ]
    )

    folder = tmp_path / "runs" / "multihop-rag" / "r3trace" / MODEL_FOLDER
    answer = read_json(folder / "0" / "answer.json")
    documents = next(multihop_rag.tasks()).documents
    assert answer["quotes"] == [
        {
            "document": name,
            "start": 0,
            "end": len(text),
            "text": text,
            "document_text": text,
        }
        for name, text in documents.items()
    ]


def test_an_r3trace_answer_keeps_both_trails_after_its_claims_and_its_evidence_quotes(
    toy_benchmark, claiming_model, monkeypatch, tmp_path
):
    monkeypatch.setattr(litellm, "completion", claiming_model)

    folder, _ = run_toy(tmp_path / "runs", "--limit=1")

    answer = read_json(folder / "students" / "answer.json")
    assert list(answer) == [
        "task_id",
        "metadata",
        "seconds",
        "text",
        "usage",
        "error",
        "quotes",
        "claims",
        "relevant_trail",
        "evidence_trail",
        "truncation",
        "audit",
    ]
    assert answer["relevant_trail"]["documents"] == ["Alpha", "Beta"]
    assert answer["evidence_trail"]["from"] == "claims"
    assert answer["evidence_trail"]["documents"] == ["Beta"]
    assert answer["quotes"] == answer["evidence_trail"]["quotes"]
    assert answer["quotes"] == answer["relevant_trail"]["quotes"][1:]


def test_resume_skips_tasks_already_answered(toy_benchmark, model, tmp_path):
    run_toy(tmp_path / "runs", "--limit=2")
    calls = len(model.requests)

    _, summary = run_toy(tmp_path / "runs")

    assert len(model.requests) > calls
    assert summary == counts(answered=1, skipped=2)
    assert run_toy(tmp_path / "runs")[1] == counts(skipped=3)


def failing_on_chinese(fake_model):
    def completion(**request):
        if "营业收入" in request["messages"][-1]["content"]:
            raise RuntimeError("the server is down")
        return fake_model(**request)

    return completion


def test_a_failed_task_is_recorded_and_the_run_goes_on(
    toy_benchmark, fake_model, monkeypatch, tmp_path
):
    monkeypatch.setattr(litellm, "completion", failing_on_chinese(fake_model))

    folder, summary = run_toy(tmp_path / "runs")

    failed = read_json(folder / "revenue" / "answer.json")
    assert failed["text"] == ""
    assert failed["error"] == "RuntimeError: the server is down"
    assert read_json(folder / "loss" / "answer.json")["error"] is None
    assert summary == counts(answered=2, failed=1)


def test_resume_retries_a_failed_task(toy_benchmark, fake_model, monkeypatch, tmp_path):
    monkeypatch.setattr(litellm, "completion", failing_on_chinese(fake_model))
    run_toy(tmp_path / "runs")
    monkeypatch.setattr(litellm, "completion", fake_model)

    folder, summary = run_toy(tmp_path / "runs")

    assert summary == counts(answered=1, retried=1, skipped=2)
    retried = read_json(folder / "revenue" / "answer.json")
    assert retried["error"] is None
    assert retried["text"] == "Adding them up.\nThe answer is: 300"


def test_an_interrupt_cancels_the_tasks_in_flight(
    toy_benchmark, fake_model, monkeypatch, tmp_path
):
    def completion(**request):
        if "Alpha University" in request["messages"][-1]["content"]:
            raise KeyboardInterrupt
        time.sleep(SLOW_CALL_SECONDS)
        return fake_model(**request)

    monkeypatch.setattr(litellm, "completion", completion)

    with pytest.raises(KeyboardInterrupt):
        run_toy(tmp_path / "runs", "--workers=2", "--limit=2")

    folder = tmp_path / "runs" / "toy-small" / "r3trace" / MODEL_FOLDER
    in_flight = read_json(folder / "loss" / "answer.json")
    assert in_flight["error"].startswith("Cancelled")


def test_run_json_records_the_endpoint_and_server_but_never_the_api_key(
    toy_benchmark, model, model_server, monkeypatch, tmp_path
):
    base_url, authorizations = model_server
    monkeypatch.setenv("TEST_SERVER_KEY", "secret-test-key")

    folder, _ = run_toy(
        tmp_path / "runs",
        f"--base-url={base_url}",
        "--api-key-env=TEST_SERVER_KEY",
        "--limit=1",
    )

    assert authorizations == ["Bearer secret-test-key"]
    assert "secret-test-key" not in (folder / "run.json").read_text(encoding="utf-8")
    (invocation,) = read_json(folder / "run.json")["invocations"]
    assert invocation["endpoint"] == {"model": MODEL, "base_url": base_url}
    assert invocation["server_models"] == SERVED
    assert invocation["versions"] == r3trace_method.versions()
    assert invocation["arguments"]["limit"] == 1
    assert invocation["arguments"]["api_key_env"] == "TEST_SERVER_KEY"


def test_no_authorization_is_sent_to_a_server_without_a_key(
    toy_benchmark, model, model_server, tmp_path
):
    base_url, authorizations = model_server

    run_toy(tmp_path / "runs", f"--base-url={base_url}", "--limit=1")

    assert authorizations == [None]


def test_the_judges_key_never_reaches_the_server(
    toy_benchmark, model, model_server, monkeypatch, tmp_path
):
    base_url, authorizations = model_server
    monkeypatch.setenv("OPENAI_API_KEY", "secret-judge-key")

    run_toy(tmp_path / "runs", f"--base-url={base_url}", "--limit=1")

    assert "secret-judge-key" not in str(authorizations)


def test_the_api_key_comes_from_the_named_variable_in_dotenv(
    toy_benchmark, model, monkeypatch, tmp_path, dotenv_file
):
    monkeypatch.delenv("TEST_DOTENV_KEY", raising=False)
    dotenv_file.write_text("TEST_DOTENV_KEY=key-from-dotenv\n")

    run_toy(tmp_path / "runs", "--api-key-env=TEST_DOTENV_KEY", "--limit=1")

    assert {request["api_key"] for request in model.requests} == {"key-from-dotenv"}


def test_without_api_key_env_no_key_is_sent(toy_benchmark, model, tmp_path):
    run_toy(tmp_path / "runs", "--limit=1")

    assert all(request.get("api_key") is None for request in model.requests)


def test_an_unset_api_key_variable_is_refused(toy_benchmark, model, tmp_path):
    with pytest.raises(SystemExit, match="NO_SUCH_KEY_VARIABLE"):
        run_toy(tmp_path / "runs", "--api-key-env=NO_SUCH_KEY_VARIABLE")


def test_run_json_keeps_a_record_of_each_start(toy_benchmark, model, tmp_path):
    run_toy(tmp_path / "runs", "--limit=1")

    folder, _ = run_toy(tmp_path / "runs", "--limit=1")

    assert len(read_json(folder / "run.json")["invocations"]) == 2


@pytest.mark.parametrize(
    ("base_url", "error"),
    [
        ("http://127.0.0.1:1/v1", "ConnectError: "),
        ("http://localhost:abc/v1", "InvalidURL: "),
    ],
    ids=["nothing-listening", "bad-port"],
)
def test_an_unreachable_server_is_recorded_not_fatal(
    toy_benchmark, model, tmp_path, base_url, error
):
    folder, _ = run_toy(tmp_path / "runs", f"--base-url={base_url}")

    (invocation,) = read_json(folder / "run.json")["invocations"]
    assert invocation["server_models"]["error"].startswith(error)
    assert (folder / "students" / "answer.json").exists()


def test_ids_file_selects_tasks(toy_benchmark, model, tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("loss\n\nstudents\n")

    folder, _ = run_toy(tmp_path / "runs", f"--ids={ids}")

    assert sorted(path.name for path in folder.iterdir() if path.is_dir()) == [
        "loss",
        "students",
    ]


def test_ids_file_with_an_unknown_id_is_refused(toy_benchmark, model, tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("no_such_task\n")

    with pytest.raises(SystemExit, match="no_such_task"):
        run_toy(tmp_path / "runs", f"--ids={ids}")
    assert not (tmp_path / "runs").exists()


def test_limit_counts_the_selected_tasks_in_benchmark_order(
    toy_benchmark, model, tmp_path
):
    ids = tmp_path / "ids.txt"
    ids.write_text("revenue\nloss\n")

    folder, _ = run_toy(tmp_path / "runs", f"--ids={ids}", "--limit=1")

    assert [path.name for path in folder.iterdir() if path.is_dir()] == ["loss"]


@pytest.mark.parametrize("benchmark", ["nosuch:small", "toy:huge", "toy"])
def test_an_unknown_benchmark_or_variant_is_refused_with_the_valid_ones(
    toy_benchmark, capsys, tmp_path, benchmark
):
    with pytest.raises(SystemExit):
        run.main(
            [
                f"--benchmark={benchmark}",
                "--method=r3trace",
                f"--model={MODEL}",
                f"--runs-dir={tmp_path / 'runs'}",
            ]
        )

    assert "toy:small, toy:large" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_a_benchmark_without_variants_is_offered_by_its_bare_name(capsys):
    with pytest.raises(SystemExit):
        run.main(["--help"])

    help_text = capsys.readouterr().out
    choices = re.search(r"--benchmark \{([^}]*)\}", help_text)[1].split(",")
    assert [choice for choice in choices if choice.startswith("running")] == [
        "running-example-2"
    ]


def test_multihop_rag_is_offered_plain_and_with_each_count_of_distractors(capsys):
    with pytest.raises(SystemExit):
        run.main(["--help"])

    help_text = capsys.readouterr().out
    choices = re.search(r"--benchmark \{([^}]*)\}", help_text)[1].split(",")
    assert [choice for choice in choices if choice.startswith("multihop-rag")] == [
        "multihop-rag",
        "multihop-rag:n50",
        "multihop-rag:n90",
        "multihop-rag:n200",
        "multihop-rag:nall",
    ]


def test_a_variants_run_has_its_own_folder_and_identity_beside_plain_multihop_rags(
    multihop_rag_fillers, model, tmp_path
):
    runs_dir = tmp_path / "runs"
    for benchmark in ("multihop-rag", "multihop-rag:n90"):
        run.main(
            [
                f"--benchmark={benchmark}",
                "--method=r3trace",
                f"--model={MODEL}",
                f"--runs-dir={runs_dir}",
                "--limit=1",
            ]
        )

    plain = runs_dir / "multihop-rag" / "r3trace" / MODEL_FOLDER
    n90 = runs_dir / "multihop-rag-n90" / "r3trace" / MODEL_FOLDER
    assert sorted(path.name for path in runs_dir.iterdir()) == [
        "multihop-rag",
        "multihop-rag-n90",
    ]
    identity = {"benchmark": "multihop-rag", "method": "r3trace", "model": MODEL}
    assert read_json(plain / "run.json")["identity"] == {
        **identity,
        "variant": None,
        "seed": None,
    }
    assert read_json(n90 / "run.json")["identity"] == {
        **identity,
        "variant": "n90",
        "seed": None,
    }
    for folder, variant in ((plain, ""), (n90, "n90")):
        task = next(multihop_rag.tasks(variant))
        quotes = read_json(folder / task.id / "answer.json")["quotes"]
        assert [quote["document"] for quote in quotes] == list(task.documents)


def test_the_llm_baseline_is_sent_a_variants_own_numbered_haystack(
    multihop_rag_fillers, method_and_judge, tmp_path
):
    requests = method_and_judge(method="Delta Co.", judge='{"ranges": []}')

    run.main(
        [
            "--benchmark=multihop-rag:n90",
            "--method=llm",
            f"--model={MODEL}",
            f"--runs-dir={tmp_path / 'runs'}",
            "--limit=1",
        ]
    )

    task = next(multihop_rag.tasks("n90"))
    (request,) = requests["method"]
    assert request["messages"] == llm_multihop_rag.messages(
        llm_multihop_rag.lines(task)
    )
    assert len(task.documents) == 2 + 90


def test_a_task_id_unsafe_for_paths_gets_a_safe_folder(toy_benchmark, model, tmp_path):
    toy_benchmark.served = [dataclasses.replace(TOY_TASKS[0], id="../finance/q 1")]

    folder, _ = run_toy(tmp_path / "runs")

    (task_folder,) = [path for path in folder.iterdir() if path.is_dir()]
    assert task_folder.name.startswith(".._finance_q_1-")
    assert read_json(task_folder / "answer.json")["task_id"] == "../finance/q 1"


@pytest.mark.parametrize(
    "argument",
    [
        "--limit=0",
        "--workers=0",
        "--workers=-1",
        "--max-tokens=0",
        "--summary-rounds=0",
    ],
)
def test_limit_workers_max_tokens_and_summary_rounds_must_be_positive(
    toy_benchmark, capsys, tmp_path, argument
):
    with pytest.raises(SystemExit):
        run.main(
            [
                "--benchmark=toy:small",
                "--method=r3trace",
                f"--model={MODEL}",
                f"--runs-dir={tmp_path / 'runs'}",
                argument,
            ]
        )

    assert "is not a positive integer" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_with_a_seed_and_max_tokens_every_method_call_sends_them_and_no_parse_call_does(
    multihop_rag_downloads, method_and_judge, tmp_path
):
    requests = method_and_judge(method=MULTIHOP_RAG_REPLY, judge=PARSED_LINES)

    run_multihop_rag(tmp_path / "runs", "--seed=3", "--max-tokens=8192", "--limit=2")

    folder = tmp_path / "runs" / "multihop-rag" / "llm" / f"{MODEL_FOLDER}_seed-3"
    assert [request["seed"] for request in requests["method"]] == [3, 3]
    assert [request["max_tokens"] for request in requests["method"]] == [8192, 8192]
    assert len(requests["judge"]) == 2
    assert not any("seed" in request for request in requests["judge"])
    assert not any("max_tokens" in request for request in requests["judge"])
    logged = read_json(folder / "0" / "call-1.json")["request"]
    assert (logged["seed"], logged["max_tokens"]) == (3, 8192)


def test_without_a_seed_or_max_tokens_no_call_sends_either(
    multihop_rag_downloads, method_and_judge, tmp_path
):
    requests = method_and_judge(method=MULTIHOP_RAG_REPLY, judge=PARSED_LINES)

    run_multihop_rag(tmp_path / "runs", "--limit=2")

    sent = requests["method"] + requests["judge"]
    assert len(sent) == 4
    assert not any({"seed", "max_tokens"} & request.keys() for request in sent)


@pytest.mark.parametrize(
    ("arguments", "params"),
    [
        ([], None),
        (["--seed=3"], {"seed": 3}),
        (["--max-tokens=8192"], {"max_tokens": 8192}),
        (["--seed=3", "--max-tokens=8192"], {"seed": 3, "max_tokens": 8192}),
    ],
)
def test_r3trace_gets_the_seed_and_max_tokens_in_its_params_and_nothing_without_either(
    toy_benchmark, monkeypatch, tmp_path, arguments, params
):
    calls = []

    def ask(question, documents, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("the server is down")

    monkeypatch.setattr(r3trace, "run", ask)

    run.main(
        [
            "--benchmark=toy:small",
            "--method=r3trace",
            f"--model={MODEL}",
            f"--runs-dir={tmp_path / 'runs'}",
            "--limit=1",
            *arguments,
        ]
    )

    assert [call["params"] for call in calls] == [params]


def test_each_seed_is_a_run_of_its_own(toy_benchmark, model, tmp_path):
    runs_dir = tmp_path / "runs"
    for seed in ([], ["--seed=1"], ["--seed=2"]):
        run_toy(runs_dir, "--limit=1", *seed)

    _, summary = run_toy(runs_dir, "--limit=2", "--seed=1")

    assert summary == counts(answered=1, skipped=1)
    method_folder = runs_dir / "toy-small" / "r3trace"
    folders = sorted(path.name for path in method_folder.iterdir())
    assert folders == [MODEL_FOLDER, f"{MODEL_FOLDER}_seed-1", f"{MODEL_FOLDER}_seed-2"]
    identities = [
        read_json(method_folder / f / "run.json")["identity"] for f in folders
    ]
    assert [identity["seed"] for identity in identities] == [None, 1, 2]


def test_max_tokens_is_not_part_of_the_identity_and_each_invocation_records_it(
    toy_benchmark, model, tmp_path
):
    runs_dir = tmp_path / "runs"
    folder, _ = run_toy(runs_dir, "--limit=1")
    before = len(model.requests)

    resumed, summary = run_toy(runs_dir, "--max-tokens=8192")

    assert resumed == folder
    assert summary == counts(answered=2, skipped=1)
    assert [path.name for path in folder.parent.iterdir()] == [MODEL_FOLDER]
    assert {request["max_tokens"] for request in model.requests[before:]} == {8192}
    record = read_json(folder / "run.json")
    assert "max_tokens" not in record["identity"]
    arguments = [invocation["arguments"] for invocation in record["invocations"]]
    assert [given["max_tokens"] for given in arguments] == [None, 8192]


def test_run_json_holds_the_runs_identity_from_its_start(
    toy_benchmark, model, tmp_path
):
    base_url = "http://127.0.0.1:1/v1"

    run_toy(tmp_path / "runs", "--limit=1", "--seed=3", f"--base-url={base_url}")

    folder = tmp_path / "runs" / "toy-small" / "r3trace" / f"{MODEL_FOLDER}_seed-3"
    record = read_json(folder / "run.json")
    assert record["identity"] == {
        "benchmark": "toy",
        "variant": "small",
        "method": "r3trace",
        "model": MODEL,
        "seed": 3,
    }
    (invocation,) = record["invocations"]
    assert invocation["arguments"]["seed"] == 3
    assert invocation["endpoint"]["base_url"] == base_url


@pytest.mark.parametrize(
    ("benchmark", "name", "variant"),
    [("toy:small", "toy", "small"), ("multihop-rag", "multihop-rag", None)],
)
def test_the_identity_splits_the_benchmark_from_its_variant(benchmark, name, variant):
    identity = run.identity({"benchmark": benchmark, "method": "llm", "model": MODEL})

    assert identity == {
        "benchmark": name,
        "variant": variant,
        "method": "llm",
        "model": MODEL,
        "seed": None,
    }


def test_resuming_a_run_with_another_identity_is_refused(
    toy_benchmark, model, tmp_path
):
    runs_dir = tmp_path / "runs"
    run_toy(runs_dir, "--limit=1", "--seed=1")
    seeded_folder = f"{MODEL_FOLDER}_seed-1"
    folder = runs_dir / "toy-small" / "r3trace" / seeded_folder
    before = read_json(folder / "run.json")
    calls = len(model.requests)

    with pytest.raises(SystemExit, match="refusing to resume"):
        run_toy(runs_dir, f"--model={seeded_folder}")

    assert read_json(folder / "run.json") == before
    assert len(model.requests) == calls


def test_resuming_with_another_base_url_and_the_same_model_is_accepted(
    toy_benchmark, model, tmp_path
):
    runs_dir = tmp_path / "runs"
    run_toy(runs_dir, "--limit=1", "--seed=1", "--base-url=http://127.0.0.1:1/v1")

    _, summary = run_toy(runs_dir, "--seed=1", "--base-url=http://127.0.0.1:2/v1")

    assert summary == counts(answered=2, skipped=1)
    folder = runs_dir / "toy-small" / "r3trace" / f"{MODEL_FOLDER}_seed-1"
    record = read_json(folder / "run.json")
    assert "base_url" not in record["identity"]
    assert [i["endpoint"]["base_url"] for i in record["invocations"]] == [
        "http://127.0.0.1:1/v1",
        "http://127.0.0.1:2/v1",
    ]


def test_a_run_json_from_before_identities_still_resumes(
    toy_benchmark, model, tmp_path
):
    folder, _ = run_toy(tmp_path / "runs", "--limit=1")
    (invocation,) = as_before_identities(folder / "run.json")

    _, summary = run_toy(tmp_path / "runs")

    assert summary == counts(answered=2, skipped=1)
    record = read_json(folder / "run.json")
    assert record["identity"] == run.identity(invocation["arguments"])
    assert record["identity"]["seed"] is None
    assert record["invocations"][0] == invocation
    assert len(record["invocations"]) == 2


@pytest.mark.parametrize(
    "arguments",
    [
        ["--model=anthropic/test-model"],
        ["--model=nosuch-provider/test-model"],
        ["--method=claude-code", "--model=claude-opus-5-5"],
    ],
    ids=["anthropic", "unknown-provider", "claude-code"],
)
def test_a_seed_for_a_provider_that_takes_none_is_refused_before_any_task(
    toy_benchmark, model, fake_claude, tmp_path, arguments
):
    with pytest.raises(SystemExit, match="knows no provider .* that takes a seed"):
        run_toy(tmp_path / "runs", *arguments, "--seed=1")

    assert model.requests == []
    assert fake_claude.calls() == []
    assert not (tmp_path / "runs").exists()


def test_a_claude_code_run_saves_each_answer_with_its_audit(
    toy_benchmark, fake_claude, tmp_path
):
    fake_claude()
    runs = tmp_path / "runs"

    run_toy(runs, "--method=claude-code", "--model=claude-opus-5-5", "--limit=1")

    task_folder = runs / "toy-small" / "claude-code" / "claude-opus-5-5" / "students"
    saved = read_json(task_folder / "answer.json")
    assert saved["text"] == "300"
    assert saved["error"] is None
    assert saved["audit"]["counts"]["outside_paths"] == 0
    assert (task_folder / "claude-code" / "1" / "stream.jsonl").exists()


def test_an_effort_reaches_claude_and_is_a_claude_code_run_of_its_own(
    toy_benchmark, fake_claude, tmp_path
):
    fake_claude()
    runs = tmp_path / "runs"
    claude_code = ("--method=claude-code", "--model=claude-opus-5-5", "--limit=1")

    run_toy(runs, *claude_code, "--effort=max")

    (call,) = fake_claude.calls()
    model_at = call["argv"].index("--model")
    assert call["argv"][model_at : model_at + 4] == [
        "--model",
        "claude-opus-5-5",
        "--effort",
        "max",
    ]
    run_dir = runs / "toy-small" / "claude-code" / "claude-opus-5-5_effort-max"
    assert read_json(run_dir / "students" / "answer.json")["text"] == "300"
    assert read_json(run_dir / "run.json")["identity"]["effort"] == "max"


def test_a_repeat_answers_again_in_a_run_of_its_own_with_nothing_sent(
    toy_benchmark, fake_claude, tmp_path
):
    fake_claude()
    runs = tmp_path / "runs"
    claude_code = ("--method=claude-code", "--model=claude-opus-5-5", "--limit=1")

    run_toy(runs, *claude_code, "--effort=max")
    run_toy(runs, *claude_code, "--effort=max", "--repeat=2")

    first, again = fake_claude.calls()
    prompt_at = first["argv"].index("-p")
    session_at = first["argv"].index("--session-id")
    assert first["argv"][prompt_at:session_at] == again["argv"][prompt_at:session_at]
    assert "--repeat" not in again["argv"]
    repeat_dir = (
        runs / "toy-small" / "claude-code" / "claude-opus-5-5_effort-max_repeat-2"
    )
    assert read_json(repeat_dir / "students" / "answer.json")["text"] == "300"
    identity = read_json(repeat_dir / "run.json")["identity"]
    assert (identity["effort"], identity["repeat"]) == ("max", 2)


@pytest.mark.parametrize("repeat", ["1", "0"])
def test_a_repeat_below_2_is_refused_since_the_first_run_has_none(
    toy_benchmark, fake_claude, tmp_path, repeat
):
    fake_claude()

    with pytest.raises(SystemExit):
        run_toy(
            tmp_path / "runs",
            "--method=claude-code",
            "--model=claude-opus-5-5",
            f"--repeat={repeat}",
        )
    assert fake_claude.calls() == []


def test_without_an_effort_claude_code_runs_in_todays_folder_with_todays_identity(
    toy_benchmark, fake_claude, tmp_path
):
    fake_claude()
    runs = tmp_path / "runs"

    run_toy(runs, "--method=claude-code", "--model=claude-opus-5-5", "--limit=1")

    (call,) = fake_claude.calls()
    assert "--effort" not in call["argv"]
    (run_dir,) = (runs / "toy-small" / "claude-code").iterdir()
    assert run_dir.name == "claude-opus-5-5"
    assert read_json(run_dir / "run.json")["identity"] == {
        "benchmark": "toy",
        "variant": "small",
        "method": "claude-code",
        "model": "claude-opus-5-5",
        "seed": None,
    }


@pytest.mark.parametrize("method", ["llm", "r3trace"])
def test_an_effort_is_refused_for_any_method_but_claude_code_before_anything_runs(
    toy_benchmark, model, tmp_path, method
):
    with pytest.raises(
        SystemExit, match=f"--effort: only for claude-code, not {method}"
    ):
        run_toy(tmp_path / "runs", f"--method={method}", "--effort=max")

    assert model.requests == []
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    ("seed", "named", "model_folder"),
    [
        (None, {}, MODEL_FOLDER),
        (None, {"summary_rounds": 1}, f"{MODEL_FOLDER}_rounds-1"),
        (3, {"summary_rounds": 1}, f"{MODEL_FOLDER}_rounds-1_seed-3"),
        (
            3,
            {"effort": "max", "summary_rounds": 2, "repeat": 2},
            f"{MODEL_FOLDER}_effort-max_rounds-2_seed-3_repeat-2",
        ),
    ],
)
def test_summary_rounds_name_the_folder_after_the_effort_before_the_seed_and_repeat(
    tmp_path, seed, named, model_folder
):
    folder = run.run_folder(tmp_path, "toy:small", "r3trace", MODEL, seed, **named)

    assert folder == tmp_path / "toy-small" / "r3trace" / model_folder


@pytest.mark.parametrize(
    ("summary_rounds", "identity"),
    [(None, {}), (1, {"summary_rounds": 1}), (2, {"summary_rounds": 2})],
)
def test_summary_rounds_are_part_of_the_identity_only_when_given(
    summary_rounds, identity
):
    arguments = {
        "benchmark": "toy:small",
        "method": "r3trace",
        "model": MODEL,
        "seed": 3,
        "summary_rounds": summary_rounds,
    }

    assert run.identity(arguments) == {
        "benchmark": "toy",
        "variant": "small",
        "method": "r3trace",
        "model": MODEL,
        "seed": 3,
        **identity,
    }


def test_summary_rounds_reach_r3trace_and_are_a_run_of_its_own(
    toy_benchmark, model, tmp_path
):
    runs_dir = tmp_path / "runs"
    run_toy(runs_dir, "--limit=1", "--seed=3")

    run_toy(runs_dir, "--limit=1", "--seed=3", "--summary-rounds=1")

    method_folder = runs_dir / "toy-small" / "r3trace"
    folders = sorted(path.name for path in method_folder.iterdir())
    assert folders == [f"{MODEL_FOLDER}_rounds-1_seed-3", f"{MODEL_FOLDER}_seed-3"]
    rounds = {}
    for name in folders:
        (manifest,) = (method_folder / name / "students").glob("*/manifest.json")
        identity = read_json(method_folder / name / "run.json")["identity"]
        rounds[name] = (
            identity.get("summary_rounds"),
            read_json(manifest)["config"]["summary_rounds"],
        )
    assert rounds == {
        f"{MODEL_FOLDER}_rounds-1_seed-3": (1, 1),
        f"{MODEL_FOLDER}_seed-3": (None, 2),
    }


@pytest.mark.parametrize("method", ["llm", "claude-code"])
def test_summary_rounds_are_refused_for_any_method_but_r3trace_before_anything_runs(
    toy_benchmark, model, tmp_path, method
):
    with pytest.raises(
        SystemExit, match=f"--summary-rounds: only for r3trace, not {method}"
    ):
        run_toy(tmp_path / "runs", f"--method={method}", "--summary-rounds=1")

    assert model.requests == []
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("model_name", ["openai/test-model", "hosted_vllm/test-model"])
def test_a_seed_for_a_provider_that_takes_one_is_sent(
    toy_benchmark, model, tmp_path, model_name
):
    run_toy(tmp_path / "runs", f"--model={model_name}", "--seed=1", "--limit=1")

    assert model.requests
    assert {request["seed"] for request in model.requests} == {1}


RAG_FOLDER = f"{MODEL_FOLDER}_k-2_embedder-text-embedding-3-large"
EMBEDDER = "--embedder=text-embedding-3-large"


def run_rag(runs_dir, *arguments, embedder=EMBEDDER, benchmark="multihop-rag:nall"):
    """Runs llm-rag on MultiHop-RAG's chip question, of ``benchmark``,
    ``multihop-rag:nall`` unless given; returns the run's method folder."""
    ids = runs_dir.parent / "ids.txt"
    ids.write_text("4\n", encoding="utf-8")
    run.main(
        [
            f"--benchmark={benchmark}",
            "--method=llm-rag",
            f"--model={MODEL}",
            f"--runs-dir={runs_dir}",
            f"--ids={ids}",
            *([embedder] if embedder else []),
            *arguments,
        ]
    )
    return runs_dir / benchmark.replace(":", "-") / "llm-rag"


def citing_rag_lines(request):
    """The judge's reply to a parse: lines 1 to 2 of the context the reply cites."""
    return json.dumps({"ranges": [{"start": 1, "end": 2}]})


def test_each_k_and_embedder_of_llm_rag_is_a_run_of_its_own_named_by_them(
    precompute_llm_rag, method_and_judge, tmp_path
):
    method_and_judge("Delta Co (lines 1-2)", citing_rag_lines)
    runs_dir = tmp_path / "runs"
    precompute_llm_rag(runs_dir / "embeddings")

    for k in ("--rag-k=2", "--rag-k=3"):
        folder = run_rag(runs_dir, k, "--seed=1")

    folders = sorted(path.name for path in folder.iterdir())
    assert folders == [
        f"{RAG_FOLDER}_seed-1",
        f"{MODEL_FOLDER}_k-3_embedder-text-embedding-3-large_seed-1",
    ]
    record = read_json(folder / folders[0] / "run.json")
    assert record["identity"] == {
        "benchmark": "multihop-rag",
        "variant": "nall",
        "method": "llm-rag",
        "model": MODEL,
        "seed": 1,
        "rag_k": 2,
        "embedder": "text-embedding-3-large",
    }
    assert read_json(folder / folders[0] / "4" / "answer.json")["error"] is None


def test_each_server_of_an_embedder_is_a_run_of_its_own(
    multihop_rag_downloads, fake_embedder, method_and_judge, tmp_path
):
    method_and_judge("Delta Co", citing_rag_lines)
    runs_dir = tmp_path / "runs"
    model = "hosted_vllm/Qwen/Qwen3-Embedding-8B"
    servers = ["http://127.0.0.1:1/v1", "http://127.0.0.1:2/v1"]

    for base_url in servers:
        folder = run_rag(
            runs_dir,
            "--rag-k=2",
            f"--embedder-base-url={base_url}",
            embedder=f"--embedder={model}",
        )

    names = [
        embeddings.embedder_name(Endpoint(model, base_url)) for base_url in servers
    ]
    assert sorted(path.name for path in folder.iterdir()) == sorted(
        f"{MODEL_FOLDER}_k-2_embedder-{name}" for name in names
    )
    for name, base_url in zip(names, servers):
        record = read_json(folder / f"{MODEL_FOLDER}_k-2_embedder-{name}" / "run.json")
        assert record["identity"]["embedder_base_url"] == base_url
        assert len(record["invocations"]) == 1


def test_a_run_never_embeds_a_task_whose_vectors_are_missing_fails_naming_the_command(
    multihop_rag_downloads, fake_embedder, method_and_judge, tmp_path
):
    requests = method_and_judge("Delta Co", citing_rag_lines)
    runs_dir = tmp_path / "runs"

    folder = run_rag(runs_dir, "--rag-k=2") / RAG_FOLDER / "4"

    error = read_json(folder / "answer.json")["error"]
    assert error.startswith("retrieval: 6 of 6 vectors not in ")
    assert error.endswith(
        "; precompute them: uv run python -m demo_evals.methods.llm_rag.embed "
        f"multihop-rag --embedder text-embedding-3-large --runs-dir {runs_dir}"
    )
    assert fake_embedder.requests == []
    assert requests["method"] == []


def test_an_llm_rag_reply_is_parsed_into_the_tasks_own_lines(
    precompute_llm_rag, fake_embedder, method_and_judge, tmp_path
):
    requests = method_and_judge("Delta Co (lines 1-2)", citing_rag_lines)
    runs_dir = tmp_path / "runs"
    precompute_llm_rag(runs_dir / "embeddings")

    folder = run_rag(runs_dir, "--rag-k=2") / RAG_FOLDER / "4"

    answer = read_json(folder / "answer.json")
    assert json.loads(answer["answer_parsed"]) == {
        "answer": "Delta Co (lines 1-2)",
        "lines": [13, 14],
        "rag_lines": [1, 2],
    }
    assert "[CHUNK 1 | Delta]" in requests["method"][0]["messages"][1]["content"]
    assert set(answer["usage"]) == {MODEL}
    assert (folder / "rag.json").exists()
    assert fake_embedder.requests == []


def test_llm_rag_on_nall_maps_its_reply_to_nalls_lines(
    multihop_rag_fillers, precompute_llm_rag, method_and_judge, tmp_path
):
    method_and_judge("Delta Co (lines 1-2)", citing_rag_lines)
    runs_dir = tmp_path / "runs"
    precompute_llm_rag(runs_dir / "embeddings")

    folder = run_rag(runs_dir, "--rag-k=2") / RAG_FOLDER

    rag = read_json(folder / "4" / "rag.json")
    parsed = json.loads(read_json(folder / "4" / "answer.json")["answer_parsed"])
    task = next(task for task in multihop_rag.tasks("nall") if task.id == "4")
    lines = multihop_rag.haystack(task.documents).split("\n")
    plain = next(task for task in multihop_rag.tasks() if task.id == "4")
    plain_lines = multihop_rag.haystack(plain.documents).split("\n")
    assert rag["lines"][:3] == [
        "[CHUNK 1 | Delta]",
        "Profits rose.",
        "Delta Co expects its new chip to ship to customers in 2024.",
    ]
    assert parsed["rag_lines"] == [1, 2]
    assert [lines[line] for line in parsed["lines"]] == rag["lines"][1:3]
    assert parsed["lines"] != [plain_lines.index(line) for line in rag["lines"][1:3]]
    assert lines.index("Profits rose.") in task.gold["evidence_lines"]


@pytest.mark.parametrize(
    "benchmark",
    ["multihop-rag", "multihop-rag:n50", "multihop-rag:n90", "multihop-rag:n200"],
)
def test_llm_rag_is_refused_any_variant_but_nall_before_anything_runs(
    multihop_rag_downloads, method_and_judge, fake_embedder, tmp_path, benchmark
):
    requests = method_and_judge("Delta Co", citing_rag_lines)
    refusal = (
        f"llm-rag runs only on multihop-rag:nall, not {benchmark}: it retrieves from "
        "the whole corpus, every article, which is multihop-rag:nall's data"
    )

    with pytest.raises(SystemExit, match=f"^{re.escape(refusal)}$"):
        run_rag(tmp_path / "runs", "--rag-k=2", benchmark=benchmark)

    assert not (tmp_path / "runs").exists()
    assert multihop_rag_downloads == []
    assert requests == {"method": [], "judge": []}
    assert fake_embedder.requests == []


def test_llm_rag_is_refused_any_benchmark_but_multihop_rag(
    toy_benchmark, fake_embedder, tmp_path
):
    with pytest.raises(SystemExit, match="llm-rag is connected only to multihop-rag"):
        run_toy(tmp_path / "runs", "--method=llm-rag", "--rag-k=4")

    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    ("arguments", "missing"),
    [((EMBEDDER,), "--rag-k"), (("--rag-k=2",), "--embedder")],
)
def test_llm_rag_needs_its_k_and_embedder(
    multihop_rag_downloads, fake_embedder, tmp_path, arguments, missing
):
    with pytest.raises(SystemExit, match=f"{missing}: llm-rag needs it"):
        run_rag(tmp_path / "runs", *arguments, embedder=None)

    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    "flag",
    [
        "--rag-k=4",
        "--embedder=text-embedding-3-large",
        "--embedder-base-url=http://127.0.0.1:1/v1",
        "--embedder-api-key-env=OPENAI_API_KEY",
    ],
)
def test_retrieval_flags_are_refused_for_a_method_that_does_not_retrieve(
    toy_benchmark, model, tmp_path, flag
):
    with pytest.raises(SystemExit, match="only for a method that retrieves"):
        run_toy(tmp_path / "runs", flag)

    assert model.requests == []
