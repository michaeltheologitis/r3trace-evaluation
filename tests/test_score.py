import json

import litellm
import pytest
import structlog
from conftest import TOY_TASKS, as_before_identities

from demo_evals import run, score
from demo_evals.benchmarks.multihop_rag import multihop_rag
from demo_evals.core import safe_name
from demo_evals.judge import model as judge_model

MODEL = "hosted_vllm/test-model"
REAL_COMPLETION = litellm.completion
RIGHT = '{"right": true}'
CHINESE_QUESTION = "营业收入"
MULTIHOP_RAG_REPLY = "Yes, both did (lines 1 and 7)."
CITING_1_AND_7 = '{"ranges": [{"start": 1, "end": 1}, {"start": 7, "end": 7}]}'
MULTIHOP_RAG_LUNA = {
    "Citations": '{"ranges": []}',
    "Judgement": '{"verdict": "incorrect"}',
}


@pytest.fixture(autouse=True)
def no_dotenv(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DOTENV", tmp_path / ".env")


@pytest.fixture
def answered(toy_benchmark, fake_model, monkeypatch, tmp_path):
    """Answers the toy benchmark with r3trace, failing on the Chinese task if asked, with
    ``seed`` and ``max_tokens`` if given; returns the model run folder."""

    def answer(fail_on_chinese=False, seed=None, max_tokens=None):
        def completion(**request):
            if fail_on_chinese and CHINESE_QUESTION in str(request["messages"]):
                raise RuntimeError("the server is down")
            return fake_model(**request)

        monkeypatch.setattr(litellm, "completion", completion)
        runs_dir = tmp_path / "runs"
        seeded = [] if seed is None else [f"--seed={seed}"]
        capped = [] if max_tokens is None else [f"--max-tokens={max_tokens}"]
        run.main(
            [
                "--benchmark=toy:small",
                "--method=r3trace",
                f"--model={MODEL}",
                f"--runs-dir={runs_dir}",
                *seeded,
                *capped,
            ]
        )
        suffix = "" if seed is None else f"_seed-{seed}"
        return runs_dir / "toy-small" / "r3trace" / f"{safe_name(MODEL)}{suffix}"

    return answer


@pytest.fixture
def judge(monkeypatch):
    """Makes the judge answer ``RIGHT``, or raise on the Chinese task if asked; returns
    the user prompt of every judge request."""
    prompts = []

    def judge_with(fail_on_chinese=False):
        def completion(**request):
            prompts.append(request["messages"][-1]["content"])
            if fail_on_chinese and CHINESE_QUESTION in prompts[-1]:
                raise RuntimeError("the judge is down")
            return REAL_COMPLETION(**request, mock_response=RIGHT)

        monkeypatch.setattr(litellm, "completion", completion)
        return prompts

    return judge_with


@pytest.fixture
def llm_answered(multihop_rag_downloads, method_and_judge, tmp_path):
    """Answers plain MultiHop-RAG with the plain LLM method, which replies
    ``MULTIHOP_RAG_REPLY``, Luna answering each parse call with ``parse`` and judging
    each answer wrong; returns the model run folder."""

    def answer(parse=CITING_1_AND_7):
        def luna(request):
            schema = request["response_format"]["json_schema"]["name"]
            return parse if schema == "Citations" else MULTIHOP_RAG_LUNA[schema]

        method_and_judge(method=MULTIHOP_RAG_REPLY, judge=luna)
        runs_dir = tmp_path / "runs"
        run.main(
            [
                "--benchmark=multihop-rag",
                "--method=llm",
                f"--model={MODEL}",
                f"--runs-dir={runs_dir}",
            ]
        )
        return runs_dir / "multihop-rag" / "llm" / safe_name(MODEL)

    return answer


def score_folder(folder, *arguments):
    """Scores ``folder``; returns the summary's counts."""
    with structlog.testing.capture_logs() as logs:
        score.main([str(folder), *arguments])
    (summary,) = [log for log in logs if log["event"] == "score_finished"]
    keys = ("judged", "filled", "skipped", "failed_to_judge", "unanswered", "unparsed")
    return {key: summary[key] for key in keys}


def counts(judged=0, filled=0, skipped=0, failed_to_judge=0, unanswered=0, unparsed=0):
    return {
        "judged": judged,
        "filled": filled,
        "skipped": skipped,
        "failed_to_judge": failed_to_judge,
        "unanswered": unanswered,
        "unparsed": unparsed,
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_each_answer_gets_a_verdict(answered, judge):
    folder = answered()
    judge()

    assert score_folder(folder, "--workers=2") == counts(judged=3)
    for task in TOY_TASKS:
        assert read_json(folder / task.id / "verdict.json") == {
            "score": 1,
            "model": "openai/gpt-6-luna",
            "metrics": {},
        }


def test_a_runs_answers_are_judged_without_its_seed_or_max_tokens(
    answered, judge_replies
):
    folder = answered(seed=3, max_tokens=8192)
    requests = judge_replies(RIGHT)

    assert score_folder(folder) == counts(judged=3)
    assert len(requests) == 3
    assert not any({"seed", "max_tokens"} & request.keys() for request in requests)


def test_a_run_json_from_before_identities_is_still_scored(answered, judge):
    folder = answered()
    judge()
    as_before_identities(folder / "run.json")

    assert score_folder(folder) == counts(judged=3)


@pytest.fixture
def multihop_rag_answered(multihop_rag_downloads, fake_model, monkeypatch, tmp_path):
    """Answers MultiHop-RAG's first two tasks with r3trace, which quotes every document
    whole, Luna reading no cited lines in its reply and judging its answer wrong;
    returns the model run folder."""

    def completion(**request):
        if request["model"] != judge_model():
            return fake_model(**request)
        schema = request["response_format"]["json_schema"]["name"]
        return REAL_COMPLETION(**request, mock_response=MULTIHOP_RAG_LUNA[schema])

    monkeypatch.setattr(litellm, "completion", completion)
    runs_dir = tmp_path / "runs"
    run.main(
        [
            "--benchmark=multihop-rag",
            "--method=r3trace",
            f"--model={MODEL}",
            f"--runs-dir={runs_dir}",
            "--limit=2",
        ]
    )
    return runs_dir / "multihop-rag" / "r3trace" / safe_name(MODEL)


def test_a_limited_run_of_a_benchmark_without_variants_answers_its_first_tasks(
    multihop_rag_answered,
):
    first_two = [task.id for task in multihop_rag.tasks()][:2]
    answers = multihop_rag_answered.glob("*/answer.json")

    assert sorted(path.parent.name for path in answers) == sorted(first_two)
    assert score_folder(multihop_rag_answered) == counts(judged=2)


def test_the_quotes_in_an_answer_reach_its_verdict(multihop_rag_answered):
    score_folder(multihop_rag_answered)

    answer = read_json(multihop_rag_answered / "0" / "answer.json")
    verdict = read_json(multihop_rag_answered / "0" / "verdict.json")
    assert json.loads(answer["answer_parsed"]) == {
        "answer": answer["text"],
        "lines": [],
    }
    assert verdict == {
        "score": 0,
        "model": "openai/gpt-6-luna",
        "metrics": {
            "ans": 0,
            "evid": 1,
            "joint": 0,
            "citation_recall": 1,
            "citation_precision": pytest.approx(2 / 19),
            "citation_f1": pytest.approx(4 / 21),
        },
    }


def test_a_verdict_saved_before_a_metric_gets_it_and_keeps_what_it_saved(
    multihop_rag_answered, judge_replies
):
    score_folder(multihop_rag_answered)
    folder = multihop_rag_answered / "0"
    judge_call = (folder / "judge" / "calls.json").read_text(encoding="utf-8")
    saved_before = {
        "score": 0,
        "model": "a-judge-of-before",
        "metrics": {"ans": 1, "evid": 0, "joint": 0},
    }
    (folder / "verdict.json").write_text(json.dumps(saved_before), encoding="utf-8")
    requests = judge_replies(MULTIHOP_RAG_LUNA["Judgement"])

    assert score_folder(multihop_rag_answered) == counts(filled=1, skipped=1)
    assert requests == []
    verdict = read_json(folder / "verdict.json")
    assert list(verdict["metrics"]) == list(multihop_rag.METRICS)
    assert verdict == {
        "score": 0,
        "model": "a-judge-of-before",
        "metrics": {
            "ans": 1,
            "evid": 0,
            "joint": 0,
            "citation_recall": 1,
            "citation_precision": pytest.approx(2 / 19),
            "citation_f1": pytest.approx(4 / 21),
        },
    }
    assert (folder / "judge" / "calls.json").read_text(encoding="utf-8") == judge_call
    assert score_folder(multihop_rag_answered) == counts(skipped=2)


def test_a_verdict_stripped_to_its_ans_is_filled_from_the_answer_and_scored_on_it(
    multihop_rag_answered, judge_replies
):
    score_folder(multihop_rag_answered)
    folder = multihop_rag_answered / "0"
    stripped = {"score": 0, "model": "a-judge-of-before", "metrics": {"ans": 1}}
    (folder / "verdict.json").write_text(json.dumps(stripped), encoding="utf-8")
    requests = judge_replies(MULTIHOP_RAG_LUNA["Judgement"])

    assert score_folder(multihop_rag_answered) == counts(filled=1, skipped=1)
    assert requests == []
    assert read_json(folder / "verdict.json") == {
        "score": 1,
        "model": "a-judge-of-before",
        "metrics": {
            "ans": 1,
            "evid": 1,
            "joint": 1,
            "citation_recall": 1,
            "citation_precision": pytest.approx(2 / 19),
            "citation_f1": pytest.approx(4 / 21),
        },
    }


@pytest.mark.parametrize(
    "saved",
    [
        "{not json",
        "null",
        '{"score": 1, "model": null}',
        '{"score": 1, "model": null, "metrics": null}',
        '{"score": 1, "model": null, "metrics": [1]}',
        '{"score": 1, "model": null, "metrics": {"evid": 1, "joint": 1}}',
    ],
    ids=["not-json", "not-a-dict", "no-metrics", "null-metrics", "list", "no-ans"],
)
def test_a_verdict_that_cannot_be_read_or_has_no_ans_is_skipped_with_a_warning(
    multihop_rag_answered, judge_replies, saved
):
    score_folder(multihop_rag_answered)
    path = multihop_rag_answered / "0" / "verdict.json"
    path.write_text(saved, encoding="utf-8")
    requests = judge_replies(MULTIHOP_RAG_LUNA["Judgement"])

    with structlog.testing.capture_logs() as logs:
        score.main([str(multihop_rag_answered)])

    (warning,) = [log for log in logs if log["event"] == "verdict_unreadable"]
    (summary,) = [log for log in logs if log["event"] == "score_finished"]
    assert warning["path"] == str(path)
    assert warning["log_level"] == "warning"
    assert summary["skipped"] == 2
    assert summary["judged"] == summary["filled"] == summary["failed_to_judge"] == 0
    assert requests == []
    assert path.read_text(encoding="utf-8") == saved


def test_an_answer_saved_without_quotes_cites_nothing(multihop_rag_answered):
    path = multihop_rag_answered / "0" / "answer.json"
    answer = read_json(path)
    del answer["quotes"]
    path.write_text(json.dumps(answer), encoding="utf-8")

    score_folder(multihop_rag_answered)

    verdict = read_json(multihop_rag_answered / "0" / "verdict.json")
    assert verdict["metrics"]["evid"] == 0


def test_a_variants_run_is_scored_against_that_variants_gold_lines(
    multihop_rag_fillers, method_and_judge, tmp_path
):
    task = next(multihop_rag.tasks("n90"))
    gold = task.gold["evidence_lines"]

    def luna(request):
        if request["response_format"]["json_schema"]["name"] == "Judgement":
            return '{"verdict": "correct"}'
        return json.dumps({"ranges": [{"start": n, "end": n} for n in gold]})

    method_and_judge(method="Yes, as the cited lines say.", judge=luna)
    runs_dir = tmp_path / "runs"
    run.main(
        [
            "--benchmark=multihop-rag:n90",
            "--method=llm",
            f"--model={MODEL}",
            f"--runs-dir={runs_dir}",
            "--limit=1",
        ]
    )
    folder = runs_dir / "multihop-rag-n90" / "llm" / safe_name(MODEL)

    assert score_folder(folder) == counts(judged=1)
    verdict = read_json(folder / task.id / "verdict.json")
    assert verdict["metrics"]["evid"] == verdict["metrics"]["citation_precision"] == 1
    assert gold != next(multihop_rag.tasks()).gold["evidence_lines"]


def test_the_judges_call_is_recorded_in_the_task_folder(answered, judge):
    folder = answered()
    judge()

    score_folder(folder)

    (call,) = read_json(folder / "students" / "judge" / "calls.json")
    assert call["kind"] == "judge"
    assert TOY_TASKS[0].question in call["prompt"][-1]["content"]
    assert json.loads(call["output"])["right"] is True


def test_tasks_already_judged_are_skipped_without_loading_the_dataset(
    answered, judge, toy_benchmark
):
    folder = answered()
    prompts = judge()
    score_folder(folder)
    toy_benchmark.loads.clear()

    assert score_folder(folder) == counts(skipped=3)
    assert len(prompts) == 3
    assert toy_benchmark.loads == []


def test_a_benchmark_without_score_is_refused_as_not_scored_yet(
    answered, toy_benchmark, monkeypatch
):
    folder = answered()
    monkeypatch.delattr(toy_benchmark, "score")

    with pytest.raises(SystemExit, match="toy:small is not scored yet"):
        score.main([str(folder)])
    assert not list(folder.glob("*/verdict.json"))


def test_a_failed_answer_is_not_judged(answered, judge):
    folder = answered(fail_on_chinese=True)
    prompts = judge()

    assert score_folder(folder) == counts(judged=2, unanswered=1)
    assert not (folder / "revenue" / "verdict.json").exists()
    assert not any(CHINESE_QUESTION in prompt for prompt in prompts)


def test_a_judging_error_leaves_no_verdict_and_the_others_are_judged(answered, judge):
    folder = answered()
    judge(fail_on_chinese=True)

    assert score_folder(folder) == counts(judged=2, failed_to_judge=1)
    assert not (folder / "revenue" / "verdict.json").exists()
    (call,) = read_json(folder / "revenue" / "judge" / "calls.json")
    assert call["error"] == "RuntimeError: the judge is down"


def test_a_task_the_judge_failed_on_is_judged_again(answered, judge):
    folder = answered()
    judge(fail_on_chinese=True)
    score_folder(folder)
    judge()

    assert score_folder(folder) == counts(judged=1, skipped=2)
    assert read_json(folder / "revenue" / "verdict.json")["score"] == 1


def test_a_parsed_answer_is_judged_on_its_parse_not_its_raw_text(llm_answered):
    folder = llm_answered()

    assert score_folder(folder) == counts(judged=3)
    for task in multihop_rag.tasks():
        metrics = read_json(folder / task.id / "verdict.json")["metrics"]
        assert metrics["evid"] == (task.gold["evidence_lines"] == [1, 7])


def test_a_reply_whose_parse_failed_is_not_judged(llm_answered):
    folder = llm_answered(parse=RuntimeError("the parser is down"))

    assert score_folder(folder) == counts(unparsed=3)
    assert list(folder.glob("*/verdict.json")) == []


def test_a_reply_parsed_on_a_later_run_is_then_judged(llm_answered):
    folder = llm_answered(parse=RuntimeError("the parser is down"))
    score_folder(folder)
    llm_answered()

    assert score_folder(folder) == counts(judged=3)


@pytest.mark.parametrize("argument", ["--workers=0", "--workers=-1"])
def test_workers_must_be_positive(capsys, tmp_path, argument):
    with pytest.raises(SystemExit):
        score.main([str(tmp_path), argument])

    assert "is not a positive integer" in capsys.readouterr().err


def test_an_unreadable_answer_is_logged_and_the_others_are_judged(answered, judge):
    folder = answered()
    judge()
    (folder / "revenue" / "answer.json").write_text("{", encoding="utf-8")

    assert score_folder(folder) == counts(judged=2, failed_to_judge=1)


def test_a_task_folder_that_cannot_be_written_is_logged_and_the_others_are_judged(
    answered, judge
):
    folder = answered()
    judge()
    locked = folder / "revenue"
    locked.chmod(0o500)
    try:
        summary = score_folder(folder)
    finally:
        locked.chmod(0o700)

    assert summary == counts(judged=2, failed_to_judge=1)
    assert not (locked / "verdict.json").exists()
