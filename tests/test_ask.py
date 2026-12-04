import datetime
import json
import re
import shutil
from pathlib import Path

import litellm
import pytest
import r3trace
import structlog
from conftest import TOY_TASKS

from demo_evals import ask, run
from demo_evals.core import safe_name

MODEL = "hosted_vllm/test-model"
TASK = TOY_TASKS[0]
ANSWER = "Adding them up.\nThe answer is: 300"
CLAIM = "The answer is: 300"
ASKED = re.compile(r"<task>\n(.*)\n</task>", re.DOTALL)
ASKS_FILE = re.compile(r"asks-(\d{8}T\d{6})\.json")
FIRST = "Which university has more students?"
SECOND = "How many students does Beta have?"
THIRD = "Which university is older?"
DOWN = "Is the server up?"


@pytest.fixture(autouse=True)
def dotenv_file(tmp_path, monkeypatch):
    """A ``.env`` of the test's own in place of the repo's."""
    path = tmp_path / ".env"
    monkeypatch.setattr(run, "DOTENV", path)
    return path


@pytest.fixture
def model(fake_model, monkeypatch):
    """Makes litellm answer every r3trace request as ``fake_model`` does, claims with one
    claim whose linking call names the first quote, and fail reasoning on a question in
    its ``fails``;
    records in its ``asked`` the question of each reasoning request, and in its
    ``reasoning`` the request."""
    real_completion = litellm.completion

    def completion(**request):
        schema = request.get("response_format", {}).get("json_schema", {})
        if schema.get("name") == "ReasoningAnswer":
            question = ASKED.search(request["messages"][-1]["content"])[1]
            completion.asked.append(question)
            completion.reasoning.append(request)
            if question in completion.fails:
                raise completion.fails[question]
        if schema.get("name") == "Claims":
            claims = {"claims": [CLAIM]}
            return real_completion(**request, mock_response=json.dumps(claims))
        if schema.get("name") == "Linking":
            linked = {"direct": ["q1"], "context": []}
            return real_completion(**request, mock_response=json.dumps(linked))
        return fake_model(**request)

    completion.asked = []
    completion.reasoning = []
    completion.fails = {}
    monkeypatch.setattr(litellm, "completion", completion)
    return completion


@pytest.fixture
def answered(toy_benchmark, model, tmp_path):
    """The runs folder of a toy run whose first task r3trace answered."""
    runs_dir = tmp_path / "runs"
    run_toy(runs_dir)
    model.asked.clear()
    model.reasoning.clear()
    return runs_dir


def run_toy(runs_dir, *arguments):
    """Runs r3trace on the toy benchmark's first task; returns its task folder."""
    run.main(
        [
            "--benchmark=toy:small",
            "--method=r3trace",
            f"--model={MODEL}",
            f"--runs-dir={runs_dir}",
            "--limit=1",
            *arguments,
        ]
    )
    return task_folder(runs_dir, *arguments)


def task_folder(runs_dir, *arguments):
    given = dict(argument.split("=", 1) for argument in arguments)
    model_folder = safe_name(MODEL)
    if "--summary-rounds" in given:
        model_folder += f"_rounds-{given['--summary-rounds']}"
    if "--seed" in given:
        model_folder += f"_seed-{given['--seed']}"
    return runs_dir / "toy-small" / "r3trace" / model_folder / TASK.id


def ask_toy(runs_dir, *arguments, questions=(FIRST,)):
    """Asks ``questions`` of the toy run's first task; returns the asks file it
    wrote."""
    task_dir = task_folder(runs_dir, *arguments)
    before = set(task_dir.glob("asks-*.json"))
    with structlog.testing.capture_logs():
        ask.main(
            [
                "--benchmark=toy:small",
                f"--task={TASK.id}",
                f"--model={MODEL}",
                f"--runs-dir={runs_dir}",
                *arguments,
                *questions,
            ]
        )
    (path,) = set(task_dir.glob("asks-*.json")) - before
    return path


def run_folders(task_dir):
    return [path.parent for path in task_dir.glob("*/manifest.json")]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_asks_file_holds_the_run_its_question_and_each_ask(answered):
    path = ask_toy(answered, questions=(FIRST, SECOND))

    record = read_json(path)
    (run_dir,) = run_folders(path.parent)
    assert record["run_dir"] == str(run_dir)
    assert record["run_question"] == TASK.prompt
    assert [list(asked) for asked in record["asks"]] == 2 * [
        [
            "ask",
            "question",
            "answer",
            "quotes",
            "claims",
            "relevant_trail",
            "evidence_trail",
            "ask_dir",
            "seconds",
            "error",
        ]
    ]
    first, second = record["asks"]
    assert [first["ask"], second["ask"]] == [1, 2]
    assert [first["question"], second["question"]] == [FIRST, SECOND]
    assert first["answer"] == ANSWER
    assert first["error"] is None
    assert first["seconds"] > 0
    assert first["ask_dir"] != second["ask_dir"]
    assert re.fullmatch(rf"{run_dir}/asks/\d{{8}}T\d{{6}}Z_\w+", first["ask_dir"])


def test_an_asks_quotes_are_saved_as_the_runs_answer_saves_them_and_its_claims_as_given(
    answered,
):
    path = ask_toy(answered)

    (asked,) = read_json(path)["asks"]
    answer = read_json(path.parent / "answer.json")
    for kept in ("quotes", "relevant_trail", "evidence_trail"):
        assert asked[kept] == answer[kept]
    assert asked["quotes"][0]["document"] == "Alpha"
    (claim,) = asked["claims"]
    assert claim["text"] == CLAIM
    assert ANSWER[claim["start"] : claim["end"]] == CLAIM
    assert len(claim["quotes"]) == 1


def test_an_asks_quotes_are_its_evidence_trails_those_its_claims_cite(answered):
    path = ask_toy(answered)

    (asked,) = read_json(path)["asks"]
    relevant, evidence = asked["relevant_trail"], asked["evidence_trail"]
    assert relevant["documents"] == ["Alpha", "Beta"]
    assert (evidence["from"], evidence["documents"]) == ("claims", ["Alpha"])
    assert asked["quotes"] == evidence["quotes"] == relevant["quotes"][:1]


def test_the_asks_file_is_named_by_the_utc_time_of_the_asks(answered):
    before = datetime.datetime.now(datetime.UTC).replace(microsecond=0)

    path = ask_toy(answered)

    after = datetime.datetime.now(datetime.UTC)
    stamp = ASKS_FILE.fullmatch(path.name)[1]
    when = datetime.datetime.strptime(stamp, "%Y%m%dT%H%M%S")
    assert before <= when.replace(tzinfo=datetime.UTC) <= after


def test_questions_are_asked_one_at_a_time_in_order(answered, model):
    ask_toy(answered, questions=(THIRD, FIRST, SECOND))

    assert model.asked == [THIRD, FIRST, SECOND]


def test_a_failing_ask_is_recorded_with_its_error_and_the_next_is_still_asked(
    answered, model
):
    model.fails[DOWN] = RuntimeError("the server is down")

    path = ask_toy(answered, questions=(DOWN, FIRST))

    failed, then = read_json(path)["asks"]
    assert failed["answer"] == ""
    assert failed["quotes"] == failed["claims"] == []
    assert failed["relevant_trail"] is failed["evidence_trail"] is None
    assert "the server is down" in failed["error"]
    assert (Path(failed["ask_dir"]) / "reasoning" / "error.txt").is_file()
    assert then["answer"] == ANSWER
    assert then["error"] is None


def test_an_interrupted_ask_keeps_the_asks_before_it(answered, model):
    model.fails[SECOND] = KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        ask_toy(answered, questions=(FIRST, SECOND, THIRD))

    (path,) = task_folder(answered).glob("asks-*.json")
    assert [asked["question"] for asked in read_json(path)["asks"]] == [FIRST]


def test_the_answers_and_the_asks_file_are_written_to_stdout(answered, model, capsys):
    model.fails[DOWN] = RuntimeError("the server is down")

    path = ask_toy(answered, questions=(FIRST, DOWN))

    out = capsys.readouterr().out
    assert f"1. {FIRST}\n\n{ANSWER}\n\n2. {DOWN}\n\n(failed: " in out
    assert out.endswith(f"\n{path}\n")


def test_the_runs_answer_and_earlier_asks_are_left_as_they_are(answered):
    task_dir = task_folder(answered)
    earlier = task_dir / "asks-20261117T094901.json"
    earlier.write_text('{"asks": []}\n', encoding="utf-8")
    answer = (task_dir / "answer.json").read_bytes()

    ask_toy(answered, "--max-tokens=8192")

    assert earlier.read_text(encoding="utf-8") == '{"asks": []}\n'
    assert (task_dir / "answer.json").read_bytes() == answer
    assert len(list(task_dir.glob("asks-*.json"))) == 2


def test_an_ask_finds_the_run_of_its_seed_and_sends_its_seed_and_max_tokens(
    toy_benchmark, model, tmp_path
):
    runs_dir = tmp_path / "runs"
    run_toy(runs_dir, "--seed=7")
    model.reasoning.clear()

    path = ask_toy(runs_dir, "--seed=7", "--max-tokens=8192")

    assert path.parent == task_folder(runs_dir, "--seed=7")
    (request,) = model.reasoning
    assert (request["seed"], request["max_tokens"]) == (7, 8192)


def test_an_ask_finds_the_run_of_its_summary_rounds_and_seed(
    toy_benchmark, model, tmp_path
):
    runs_dir = tmp_path / "runs"
    run_toy(runs_dir, "--summary-rounds=1", "--seed=7")

    path = ask_toy(runs_dir, "--summary-rounds=1", "--seed=7")

    model_folder = f"{safe_name(MODEL)}_rounds-1_seed-7"
    assert path.parent == runs_dir / "toy-small" / "r3trace" / model_folder / TASK.id
    (asked,) = read_json(path)["asks"]
    assert (asked["answer"], asked["error"]) == (ANSWER, None)


def test_without_a_seed_or_max_tokens_an_ask_sends_the_runs_own_params(
    toy_benchmark, model, tmp_path
):
    runs_dir = tmp_path / "runs"
    run_toy(runs_dir, "--max-tokens=4096")
    model.reasoning.clear()

    ask_toy(runs_dir)

    (request,) = model.reasoning
    assert request["max_tokens"] == 4096
    assert "seed" not in request


def test_the_finished_run_is_asked_over_not_a_newer_one_that_failed(answered, model):
    task_dir = task_folder(answered)
    (finished,) = run_folders(task_dir)
    model.fails[TASK.prompt] = RuntimeError("the server is down")
    with pytest.raises(RuntimeError):
        r3trace.run(TASK.prompt, TASK.documents, model=MODEL, logs_dir=task_dir)
    assert len(run_folders(task_dir)) == 2

    path = ask_toy(answered)

    assert read_json(path)["run_dir"] == str(finished)


def test_a_missing_task_folder_exits_naming_it(answered):
    with pytest.raises(SystemExit) as refusal:
        ask_toy(answered, "--seed=7")

    message = str(refusal.value)
    assert message.startswith(f"no task folder {task_folder(answered, '--seed=7')}:")
    assert "\n" not in message


def test_a_task_folder_without_its_run_exits_saying_so(answered):
    task_dir = task_folder(answered)
    for run_dir in run_folders(task_dir):
        shutil.rmtree(run_dir)

    with pytest.raises(SystemExit) as refusal:
        ask_toy(answered)

    message = str(refusal.value)
    assert message.startswith(f"no finished r3trace run in {task_dir}:")
    assert "\n" not in message


def test_a_run_that_never_finished_is_not_asked_over(toy_benchmark, model, tmp_path):
    runs_dir = tmp_path / "runs"
    model.fails[TASK.prompt] = RuntimeError("the server is down")
    task_dir = run_toy(runs_dir)
    assert read_json(task_dir / "answer.json")["error"]
    assert run_folders(task_dir)

    with pytest.raises(SystemExit, match="no finished r3trace run in"):
        ask_toy(runs_dir)

    assert not list(task_dir.glob("asks-*.json"))
