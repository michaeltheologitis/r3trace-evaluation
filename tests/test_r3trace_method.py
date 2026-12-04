import dataclasses
import importlib.metadata
import json
import re
import threading
import types

import pytest
import r3trace
from conftest import MODEL_ANSWER, MODEL_CLAIM

from demo_evals.core import Endpoint, Task
from demo_evals.methods.r3trace import r3trace as method

ENDPOINT = Endpoint("hosted_vllm/test-model", "http://localhost:1/v1", "test-key")
SAMPLING_PARAMETERS = {"temperature", "top_p", "top_k", "seed", "max_tokens", "n"}
TASK = Task(
    id="students",
    question="How many students are enrolled across both universities?",
    instructions="Reply with the number only.",
    documents={
        "Alpha": "Alpha University has 100 students.",
        "Beta": "Beta University has 200 students.",
    },
    gold="300",
    metadata={},
)
ALPHA, BETA = (
    {
        "document": name,
        "start": 0,
        "end": len(text),
        "text": text,
        "document_text": text,
    }
    for name, text in TASK.documents.items()
)


def relevant_trail(documents, quotes):
    """An r3trace relevant trail reaching ``documents`` and carrying ``quotes``, as r3trace
    gives one."""
    return {
        "cited": {"summary_ids": [], "parse_ids": []},
        "rule": "through-summaries",
        "nodes": ["answer"],
        "edges": [],
        "documents": documents,
        "quotes": quotes,
    }


def provenance_of(documents, quotes):
    """r3trace's provenance of an answer without claims whose relevant trail has
    ``documents`` and ``quotes``, its evidence trail all of it, as r3trace gives it."""
    evidence = {"from": "trail", "documents": documents, "quotes": quotes}
    return {
        "relevant_trail": relevant_trail(documents, quotes),
        "claims": [],
        "evidence_trail": evidence,
    }


def answering(provenance, run_dir=None):
    """An ``r3trace.run`` that answers "8" with ``provenance``, its run folder
    ``run_dir``."""

    def run(question, documents, **kwargs):
        return types.SimpleNamespace(answer="8", provenance=provenance, run_dir=run_dir)

    return run


def test_answer_is_the_models_final_answer(fake_model, tmp_path):
    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=fake_model)

    assert answer.text == "Adding them up.\nThe answer is: 300"
    assert answer.error is None


def test_without_claims_the_evidence_trail_and_the_quotes_are_the_whole_relevant_trail(
    fake_model, tmp_path
):
    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=fake_model)

    assert answer.claims == []
    assert answer.relevant_trail == {
        "documents": ["Alpha", "Beta"],
        "quotes": [ALPHA, BETA],
    }
    assert answer.evidence_trail == {"from": "trail", **answer.relevant_trail}
    assert answer.quotes == [ALPHA, BETA]


def test_with_claims_the_evidence_trail_and_the_quotes_are_only_what_they_cite(
    claiming_model, tmp_path
):
    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=claiming_model)

    assert answer.relevant_trail == {
        "documents": ["Alpha", "Beta"],
        "quotes": [ALPHA, BETA],
    }
    assert answer.evidence_trail == {
        "from": "claims",
        "documents": ["Beta"],
        "quotes": [BETA],
    }
    assert answer.quotes == [BETA]


def test_answer_provenance_names_both_trails_documents_and_quotes_the_evidence_trails():
    quoted = {"document": "d2", "name": "b.pdf", "start": 4, "end": 9, "text": "fifty"}
    other = {"document": "d1", "name": "a.pdf", "start": 0, "end": 3, "text": "ten"}
    quotes = [
        {**quote, "document_text": quote["text"], "match": "exact", "score": None}
        for quote in (other, quoted)
    ]
    documents = [
        {"document": "d1", "name": "a.pdf"},
        {"document": "d2", "name": "b.pdf"},
    ]
    claim = {
        "text": "8",
        "start": 0,
        "end": 1,
        "documents": ["d2"],
        "quotes": [{"document": "d2", "start": 4, "end": 9}],
    }
    provenance = {
        "relevant_trail": relevant_trail(documents, quotes),
        "claims": [claim],
        "evidence_trail": {
            "from": "claims",
            "documents": documents[1:],
            "quotes": quotes[1:],
        },
    }
    kept_other, kept_quoted = (
        {
            "document": quote["name"],
            "start": quote["start"],
            "end": quote["end"],
            "text": quote["text"],
            "document_text": quote["text"],
        }
        for quote in (other, quoted)
    )

    kept = method.answer_provenance(provenance)

    assert kept == {
        "quotes": [kept_quoted],
        "relevant_trail": {
            "documents": ["a.pdf", "b.pdf"],
            "quotes": [kept_other, kept_quoted],
        },
        "evidence_trail": {
            "from": "claims",
            "documents": ["b.pdf"],
            "quotes": [kept_quoted],
        },
    }
    assert method.answer_claims(provenance) == [
        {**claim, "documents": ["b.pdf"], "quotes": [kept_quoted]}
    ]


def test_a_quote_keeps_the_documents_own_words_but_not_how_it_matched(
    monkeypatch, tmp_path
):
    fuzzy = {
        "document": "d3",
        "name": "q3/ardent.pdf",
        "start": 1042,
        "end": 1079,
        "text": "Ardent missed 8 delivery windows.",
        "document_text": "Ardent missed eight delivery windows.",
        "match": "fuzzy",
        "score": 94.1,
    }

    documents = [{"document": "d3", "name": "q3/ardent.pdf"}]
    monkeypatch.setattr(r3trace, "run", answering(provenance_of(documents, [fuzzy])))

    answer = method.answer(TASK, ENDPOINT, tmp_path)

    assert answer.quotes == [
        {
            "document": "q3/ardent.pdf",
            "start": 1042,
            "end": 1079,
            "text": "Ardent missed 8 delivery windows.",
            "document_text": "Ardent missed eight delivery windows.",
        }
    ]


def test_r3trace_is_given_only_the_prompt_and_the_documents(monkeypatch, tmp_path):
    calls = []

    def run(*args, **kwargs):
        calls.append((args, kwargs))
        raise RuntimeError("the server is down")

    monkeypatch.setattr(r3trace, "run", run)
    labelled = dataclasses.replace(TASK, gold="GOLD", metadata={"label": "GOLD"})

    method.answer(labelled, ENDPOINT, tmp_path)

    ((args, _),) = calls
    assert args == (TASK.prompt, TASK.documents)
    assert "GOLD" not in repr(calls)


@pytest.mark.parametrize(
    ("benchmark", "question"),
    [
        ("multihop-rag", TASK.question),
        (None, TASK.prompt),
    ],
)
def test_r3trace_is_asked_the_benchmarks_own_question_or_else_the_prompt(
    monkeypatch, tmp_path, benchmark, question
):
    questions = []

    def run(question, documents, **kwargs):
        questions.append(question)
        raise RuntimeError("the server is down")

    monkeypatch.setattr(r3trace, "run", run)

    method.answer(TASK, ENDPOINT, tmp_path, benchmark=benchmark)

    assert questions == [question]


@pytest.fixture
def document_level(monkeypatch):
    """Gives a benchmark named ``toy`` r3trace's ``document`` evidence level, which no
    benchmark here sets; returns its name."""
    monkeypatch.setitem(method.EVIDENCE_LEVELS, "toy", "document")
    return "toy"


@pytest.mark.parametrize(
    ("benchmark", "evidence_level"),
    [
        ("toy", "document"),
        ("multihop-rag", None),
        (None, None),
    ],
)
def test_r3trace_runs_at_each_benchmarks_evidence_level_else_its_default(
    document_level, monkeypatch, tmp_path, benchmark, evidence_level
):
    calls = []

    def run(question, documents, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("the server is down")

    monkeypatch.setattr(r3trace, "run", run)

    method.answer(TASK, ENDPOINT, tmp_path, benchmark=benchmark)

    assert [call["evidence_level"] for call in calls] == [evidence_level]


@pytest.mark.parametrize(("summary_rounds", "rounds"), [(1, 1), (None, 2)])
def test_r3trace_runs_the_summary_rounds_given_else_its_configs_two(
    fake_model, tmp_path, summary_rounds, rounds
):
    answer = method.answer(
        TASK, ENDPOINT, tmp_path, completion=fake_model, summary_rounds=summary_rounds
    )

    assert answer.error is None
    (run_dir,) = [path.parent for path in tmp_path.glob("*/manifest.json")]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["summary_rounds"] == rounds
    relevance = run_dir / "relevance" / "result.json"
    assert len(json.loads(relevance.read_text(encoding="utf-8"))["rounds"]) == rounds


def test_a_document_level_answer_has_no_quotes_and_its_run_records_the_level(
    document_level, fake_model, tmp_path
):
    folder = tmp_path / "task"
    folder.mkdir()

    answer = method.answer(
        TASK, ENDPOINT, folder, completion=fake_model, benchmark=document_level
    )

    assert answer.text == "Adding them up.\nThe answer is: 300"
    assert answer.error is None
    assert answer.quotes == []
    (manifest,) = folder.glob("*/manifest.json")
    config = json.loads(manifest.read_text(encoding="utf-8"))["config"]
    assert config["evidence_level"] == "document"


def test_a_failed_run_has_no_quotes_and_no_claims_or_trails(tmp_path):
    def completion(**request):
        raise RuntimeError("the server is down")

    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=completion)

    assert answer.quotes == []
    assert answer.claims is None
    assert answer.relevant_trail is answer.evidence_trail is None


def test_claims_name_their_documents_and_hold_their_quotes_as_the_answer_keeps_them(
    claiming_model, tmp_path
):
    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=claiming_model)

    start = MODEL_ANSWER.index(MODEL_CLAIM)
    assert answer.claims == [
        {
            "text": MODEL_CLAIM,
            "start": start,
            "end": start + len(MODEL_CLAIM),
            "documents": ["Beta"],
            "quotes": [BETA],
        }
    ]


@pytest.mark.parametrize("model", ["fake_model", "claiming_model"])
def test_a_saved_runs_trace_gives_the_quotes_trails_and_claims_its_answer_keeps(
    request, tmp_path, model
):
    completion = request.getfixturevalue(model)
    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=completion)
    (run_dir,) = [path.parent for path in tmp_path.glob("*/manifest.json")]

    traced = r3trace.trace(run_dir)

    assert method.answer_provenance(traced) == {
        "quotes": answer.quotes,
        "relevant_trail": answer.relevant_trail,
        "evidence_trail": answer.evidence_trail,
    }
    assert method.answer_claims(traced) == answer.claims


def test_a_document_level_claim_names_its_documents_and_has_no_quotes(
    document_level, claiming_model, tmp_path
):
    answer = method.answer(
        TASK, ENDPOINT, tmp_path, completion=claiming_model, benchmark=document_level
    )

    (claim,) = answer.claims
    assert claim["documents"] == ["Beta"]
    assert claim["quotes"] == []
    assert answer.evidence_trail == {
        "from": "claims",
        "documents": ["Beta"],
        "quotes": [],
    }
    assert answer.quotes == []


def test_a_run_whose_claims_call_finds_none_has_no_claims_but_not_none(
    fake_model, tmp_path
):
    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=fake_model)

    assert answer.error is None
    assert answer.claims == []


def test_a_run_that_made_no_claims_call_has_claims_none(monkeypatch, tmp_path):
    run_dir = tmp_path / "20261119T000000Z_00000000"
    run_dir.mkdir()
    monkeypatch.setattr(r3trace, "run", answering(provenance_of([], []), run_dir))

    answer = method.answer(TASK, ENDPOINT, tmp_path)

    assert answer.error is None
    assert answer.claims is None


def test_a_run_whose_claims_call_fails_keeps_its_answer_with_claims_empty(
    fake_model, tmp_path
):
    def completion(**request):
        if "Claims" in str(request.get("response_format")):
            raise RuntimeError("the server is down")
        return fake_model(**request)

    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=completion)

    assert answer.error is None
    assert answer.text
    assert answer.claims == []


def test_claims_that_dont_match_their_provenance_cost_only_the_claims(
    monkeypatch, tmp_path
):
    run_dir = tmp_path / "20261119T000000Z_00000000"
    (run_dir / "claims").mkdir(parents=True)
    (run_dir / "claims" / "result.json").write_text("{}")
    stray = {"text": "8", "start": 0, "end": 1, "documents": ["d9"], "quotes": []}
    provenance = {
        "relevant_trail": relevant_trail([], []),
        "claims": [stray],
        "evidence_trail": {"from": "claims", "documents": [], "quotes": []},
    }
    monkeypatch.setattr(r3trace, "run", answering(provenance, run_dir))

    answer = method.answer(TASK, ENDPOINT, tmp_path)

    assert (answer.text, answer.error) == ("8", None)
    assert answer.claims is None


def failing_at_reasoning(fake_model):
    def completion(**request):
        if "ReasoningAnswer" in str(request.get("response_format")):
            raise RuntimeError("the server is down")
        return fake_model(**request)

    return completion


@pytest.mark.parametrize(
    ("make_completion", "error"),
    [
        (lambda fake_model: fake_model, None),
        (failing_at_reasoning, "RuntimeError: the server is down"),
    ],
    ids=["answered", "failed"],
)
def test_usage_totals_every_call_made_under_the_model(
    fake_model, tmp_path, make_completion, error
):
    answer = method.answer(
        TASK, ENDPOINT, tmp_path, completion=make_completion(fake_model)
    )

    calls = len(fake_model.requests)
    assert answer.error == error
    assert answer.usage == {
        "hosted_vllm/test-model": {
            "tokens": {
                "prompt": 10 * calls,
                "completion": 20 * calls,
                "total": 30 * calls,
            },
            "usd": None,
        }
    }


def test_usage_covers_every_attempt_in_the_folder(fake_model, tmp_path):
    folder = tmp_path / "task"
    folder.mkdir()
    failed = method.answer(
        TASK, ENDPOINT, folder, completion=failing_at_reasoning(fake_model)
    )
    failed_tokens = failed.usage[ENDPOINT.model]["tokens"]["prompt"]

    answer = method.answer(TASK, ENDPOINT, folder, completion=fake_model)

    assert failed.error and answer.error is None
    assert failed_tokens > 0
    assert answer.usage[ENDPOINT.model]["tokens"]["prompt"] == 10 * len(
        fake_model.requests
    )


def failing_at_betas_second_reading(fake_model):
    readings = []

    def completion(**request):
        if request["messages"][-1]["content"] != TASK.documents["Beta"]:
            return fake_model(**request)
        readings.append(request)
        if len(readings) == 2:
            raise RuntimeError("the server is down")
        return fake_model(**request)

    return completion


def manifests(folder):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(folder.glob("*/manifest.json"))
    ]


@pytest.mark.parametrize(
    "failing", [failing_at_betas_second_reading, failing_at_reasoning]
)
def test_a_retry_carries_on_the_failed_run_in_its_folder_reusing_what_it_computed(
    fake_model, tmp_path, failing
):
    fresh, folder = tmp_path / "fresh", tmp_path / "task"
    fresh.mkdir()
    folder.mkdir()
    method.answer(TASK, ENDPOINT, fresh, completion=fake_model)
    a_runs_requests = len(fake_model.requests)
    failed = method.answer(TASK, ENDPOINT, folder, completion=failing(fake_model))
    before = len(fake_model.requests)

    answer = method.answer(TASK, ENDPOINT, folder, completion=fake_model)

    assert failed.error == "RuntimeError: the server is down"
    assert answer.text == "Adding them up.\nThe answer is: 300"
    assert answer.error is None
    (manifest,) = manifests(folder)
    assert len(manifest["resumes"]) == 1
    assert 0 < len(fake_model.requests) - before < a_runs_requests


def test_a_retry_carries_on_a_failed_one_round_run_with_one_round(fake_model, tmp_path):
    failing = failing_at_reasoning(fake_model)
    method.answer(TASK, ENDPOINT, tmp_path, completion=failing, summary_rounds=1)

    answer = method.answer(
        TASK, ENDPOINT, tmp_path, completion=fake_model, summary_rounds=1
    )

    assert answer.error is None
    (manifest,) = manifests(tmp_path)
    assert len(manifest["resumes"]) == 1
    assert manifest["config"]["summary_rounds"] == 1
    (relevance,) = tmp_path.glob("*/relevance/result.json")
    assert len(json.loads(relevance.read_text(encoding="utf-8"))["rounds"]) == 1


def test_a_task_tried_for_the_first_time_starts_a_new_run(fake_model, tmp_path):
    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=fake_model)

    assert answer.error is None
    (manifest,) = manifests(tmp_path)
    assert "resumes" not in manifest


def test_a_finished_run_is_not_carried_on_but_run_again(fake_model, tmp_path):
    method.answer(TASK, ENDPOINT, tmp_path, completion=fake_model)

    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=fake_model)

    assert answer.error is None
    assert [manifest.get("resumes") for manifest in manifests(tmp_path)] == [None] * 2


ASKED = {"task": TASK, "endpoint": ENDPOINT, "benchmark": None}
OTHER_DOCUMENTS = {**TASK.documents, "Beta": "Beta University has 250 students."}


@pytest.mark.parametrize(
    ("first", "then"),
    [
        ({"endpoint": dataclasses.replace(ENDPOINT, max_tokens=8192)}, {}),
        ({"task": dataclasses.replace(TASK, documents=OTHER_DOCUMENTS)}, {}),
        ({"benchmark": "multihop-rag"}, {}),
        ({"benchmark": "toy"}, {}),
        ({"endpoint": dataclasses.replace(ENDPOINT, model="hosted_vllm/other")}, {}),
        ({"summary_rounds": 1}, {}),
        ({}, {"summary_rounds": 1}),
    ],
    ids=[
        "other-params",
        "other-documents",
        "other-question",
        "other-evidence-level",
        "other-model",
        "fewer-summary-rounds",
        "more-summary-rounds",
    ],
)
def test_a_failed_run_that_cant_be_carried_on_as_now_asked_is_run_again(
    document_level, fake_model, tmp_path, first, then
):
    failing = failing_at_reasoning(fake_model)
    method.answer(folder=tmp_path, completion=failing, **(ASKED | first))

    answer = method.answer(folder=tmp_path, completion=fake_model, **(ASKED | then))

    assert answer.error is None
    assert [manifest.get("resumes") for manifest in manifests(tmp_path)] == [None] * 2


@pytest.mark.parametrize(
    "forget",
    [
        lambda manifest: manifest.pop("task"),
        lambda manifest: manifest["config"].pop("evidence_level"),
        lambda manifest: manifest.pop("litellm_model"),
        lambda manifest: manifest["config"].pop("summary_rounds"),
    ],
    ids=["question", "evidence-level", "model", "summary-rounds"],
)
def test_a_failed_run_whose_manifest_doesnt_say_how_it_was_asked_is_run_again(
    fake_model, tmp_path, forget
):
    method.answer(TASK, ENDPOINT, tmp_path, completion=failing_at_reasoning(fake_model))
    (path,) = tmp_path.glob("*/manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    forget(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")

    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=fake_model)

    assert answer.error is None
    assert [manifest.get("resumes") for manifest in manifests(tmp_path)] == [None] * 2


def test_a_run_resumed_the_most_times_is_not_resumed_again_but_run_anew(
    fake_model, tmp_path
):
    failing = failing_at_reasoning(fake_model)
    for _ in range(1 + method.MAX_RESUMES):
        method.answer(TASK, ENDPOINT, tmp_path, completion=failing)
    (resumed,) = manifests(tmp_path)

    method.answer(TASK, ENDPOINT, tmp_path, completion=failing)

    assert len(resumed["resumes"]) == method.MAX_RESUMES == 10
    resumes = [len(manifest.get("resumes", [])) for manifest in manifests(tmp_path)]
    assert sorted(resumes) == [0, 10]


def test_a_resume_that_fails_is_a_failed_attempt_not_a_new_run(fake_model, tmp_path):
    method.answer(TASK, ENDPOINT, tmp_path, completion=failing_at_reasoning(fake_model))

    def unanswerable(**request):
        if "ReasoningAnswer" in str(request.get("response_format")):
            raise ValueError("the reply is not an answer")
        return fake_model(**request)

    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=unanswerable)

    assert answer.error == "ValueError: the reply is not an answer"
    (manifest,) = manifests(tmp_path)
    assert len(manifest["resumes"]) == 1


def test_a_seed_and_max_tokens_are_added_to_r3traces_config_params_and_none_without(
    monkeypatch, tmp_path
):
    shipped = r3trace.load_config()
    with_params = shipped.model_copy(update={"params": {"top_k": 5}})
    monkeypatch.setattr(r3trace, "load_config", lambda **overrides: with_params)
    calls = []

    def run(question, documents, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("the server is down")

    monkeypatch.setattr(r3trace, "run", run)

    method.answer(TASK, dataclasses.replace(ENDPOINT, seed=3), tmp_path)
    method.answer(TASK, dataclasses.replace(ENDPOINT, max_tokens=8192), tmp_path)
    both = dataclasses.replace(ENDPOINT, seed=3, max_tokens=8192)
    method.answer(TASK, both, tmp_path)
    method.answer(TASK, ENDPOINT, tmp_path)

    assert [call["params"] for call in calls] == [
        {"top_k": 5, "seed": 3},
        {"top_k": 5, "max_tokens": 8192},
        {"top_k": 5, "seed": 3, "max_tokens": 8192},
        None,
    ]


def test_r3trace_writes_its_run_folder_under_the_given_folder(fake_model, tmp_path):
    folder = tmp_path / "task"
    folder.mkdir()

    method.answer(TASK, ENDPOINT, folder, completion=fake_model)

    (run_folder,) = folder.iterdir()
    assert (run_folder / "manifest.json").exists()
    assert (run_folder / "reasoning" / "result.json").exists()


def test_requests_go_to_the_endpoint_without_sampling_parameters(fake_model, tmp_path):
    method.answer(TASK, ENDPOINT, tmp_path, completion=fake_model)

    for request in fake_model.requests:
        assert request["model"] == "hosted_vllm/test-model"
        assert request["api_base"] == "http://localhost:1/v1"
        assert request["api_key"] == "test-key"
        assert not SAMPLING_PARAMETERS & request.keys()


def test_an_endpoints_seed_is_sent_on_every_request_and_recorded_in_the_manifest(
    fake_model, tmp_path
):
    folder = tmp_path / "task"
    folder.mkdir()
    seeded = dataclasses.replace(ENDPOINT, seed=3)

    answer = method.answer(TASK, seeded, folder, completion=fake_model)

    assert answer.error is None
    assert fake_model.requests
    for request in fake_model.requests:
        assert request["seed"] == 3
        assert SAMPLING_PARAMETERS & request.keys() == {"seed"}
    (manifest,) = folder.glob("*/manifest.json")
    assert json.loads(manifest.read_text(encoding="utf-8"))["config"]["params"] == {
        "seed": 3
    }


def test_an_endpoints_max_tokens_is_sent_on_every_request_and_nothing_else_added(
    fake_model, tmp_path
):
    capped = dataclasses.replace(ENDPOINT, max_tokens=8192)

    answer = method.answer(TASK, capped, tmp_path, completion=fake_model)

    assert answer.error is None
    assert fake_model.requests
    for request in fake_model.requests:
        assert request["max_tokens"] == 8192
        assert SAMPLING_PARAMETERS & request.keys() == {"max_tokens"}


def test_a_failed_run_gives_an_empty_answer_with_the_error(tmp_path):
    def completion(**request):
        raise RuntimeError("the server is down")

    answer = method.answer(TASK, ENDPOINT, tmp_path, completion=completion)

    assert answer.text == ""
    assert answer.error == "RuntimeError: the server is down"


def test_a_run_that_fails_before_any_call_has_no_usage(fake_model, tmp_path):
    blank = dataclasses.replace(TASK, documents={"Document 1": " "})

    answer = method.answer(blank, ENDPOINT, tmp_path, completion=fake_model)

    assert answer.error.startswith("ValueError")
    assert answer.usage == {}


def test_a_cancelled_run_stops_before_its_next_model_call(fake_model, tmp_path):
    cancel = threading.Event()
    cancel.set()

    answer = method.answer(
        TASK, ENDPOINT, tmp_path, cancel=cancel, completion=fake_model
    )

    assert answer.error.startswith("Cancelled")
    assert fake_model.requests == []


def test_an_interrupt_stops_the_run(tmp_path):
    def completion(**request):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        method.answer(TASK, ENDPOINT, tmp_path, completion=completion)


def test_versions_name_the_installed_r3trace_and_its_commit():
    versions = method.versions()

    assert versions["r3trace"] == importlib.metadata.version("r3trace")
    assert re.fullmatch("[0-9a-f]{40}", versions["r3trace_commit"])
