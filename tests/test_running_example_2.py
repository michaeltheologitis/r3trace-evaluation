import json
import shutil

import pytest
import r3trace
import structlog

from demo_evals import run
from demo_evals.benchmarks.running_example_2 import running_example_2
from demo_evals.core import Task, safe_name

MODEL = "hosted_vllm/test-model"
PLAN = {
    "id": "b3-plan",
    "question": "What happened to the plan?",
    "gold": None,
}
DEAL = {"id": "b4-deal", "question": "Who made the deal?", "gold": None}
CORPUS = {
    "a/minutes.md": "The Council delayed the meals.",
    "a-b/table.csv": "line,amount\nmeals,8.4\n",
    "a/blank.md": "  \n",
    ".hidden/notes.md": "Never read.",
    "a/~$minutes.md": "Office's lock file.",
}
BESIDE_THE_CORPUS = ("README.md", "selection.jsonl", "selection.py", "documents.md")
REAL_FOLDER = running_example_2.FOLDER
DOCUMENTS = 449
PROMISE_PAY = (
    "What happened with Mayor Wilson’s promise of free food for all Seattle public "
    "school students, and how will Seattle pay for it?"
)
GOLD = (
    "Mayor Wilson's promise was kept: every Seattle Public Schools student has had free "
    "school meals since the start of the 2026–27 school year. Seattle is paying with "
    "$3.6 million in one-time funds from the JumpStart payroll tax, moved from the "
    "Northgate Commons housing project. From 2027–28 the FEPP levy pays ($4.1 million "
    "proposed)."
)
CRITERIA = ("promise_correct", "funding_found")
ALL_YES = json.dumps(dict.fromkeys(CRITERIA, "yes"))
PROMISE_PAY_TASK = Task(
    id="promise-pay",
    question=PROMISE_PAY,
    instructions="",
    documents={},
    gold=GOLD,
    metadata={},
)
STORY = (
    "mayor/2026-04-29_mayor-wilson-announces-major-new-investments-to-make-seattle.pdf",
    "mayor/2026-07-22_statement-on-passage-of-fepp-levy-amendment.pdf",
    "mayor/2026-07-23_statement-on-funding-universal-school-meals-starting-this-fa.pdf",
    "mayor/2026-09-22_mayor-wilsons-address-on-the-2027-2028-proposed-budget.pdf",
    "city-council/news/2026-07-22_fepp-implementation-amendment-faq.pdf",
    "city-council/news/2026-07-23_seattle-city-councilmembers-propose-plan-to-fund-universal-s.pdf",
    "city-council/news/2026-07-28_mayor-councilmembers-agree-on-plan-to-improve-food-access-fo.pdf",
    "city-council/meetings/2026-07-28_city-council_minutes.pdf",
    "city-council/meetings/2026-08-11_city-council_minutes.pdf",
    "city-council/bills/CB-121240/2026-07-22_july-22-amendment-vote-tally.docx",
    "city-council/bills/CB-121240/2026-08-04_signed-ordinance-127481.pdf",
    "city-council/bills/CB-121253/2026-07-31_amendment-4.pdf",
    "city-council/bills/CB-121253/2026-08-18_signed-ordinance-127496.pdf",
    "school-district/news/2026-09-03_free-breakfast-and-lunch-now-available-at-every-sps-school.pdf",
)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A running-example-2 as selection.py leaves it: its corpus, its ``corpus-text/``
    and the files beside them; ``questions.json`` holds ``PLAN``."""
    for name, text in CORPUS.items():
        write(tmp_path / "corpus" / name, text)
    (tmp_path / "corpus" / "a" / "photo.jpg").write_bytes(b"\xff\xd8\xff")
    for name, text in r3trace.read_documents(tmp_path / "corpus").items():
        write(tmp_path / "corpus-text" / f"{name}.txt", text)
    for name in BESIDE_THE_CORPUS:
        write(tmp_path / name, "About the corpus.")
    write(tmp_path / "questions.json", json.dumps([PLAN]))
    monkeypatch.setattr(running_example_2, "FOLDER", tmp_path)
    return tmp_path


@pytest.fixture(scope="module")
def promise_pay():
    """The benchmark's one task over its real corpus."""
    (task,) = running_example_2.tasks()
    return task


def test_the_documents_are_r3traces_reading_of_the_corpus_named_and_ordered_as_it_does(
    root,
):
    documents = running_example_2.documents(root)

    real = r3trace.read_documents(root / "corpus")
    assert list(documents.items()) == list(real.items())
    assert list(documents) == ["a/minutes.md", "a-b/table.csv"]


def test_only_the_corpus_is_read_never_the_files_beside_it(root):
    (task,) = running_example_2.tasks()

    assert set(task.documents) == {"a/minutes.md", "a-b/table.csv"}


def test_a_missing_corpus_text_is_refused_with_how_to_build_it(root):
    shutil.rmtree(root / "corpus-text")

    with pytest.raises(ValueError, match="missing.*running_example_2.text_corpus`"):
        running_example_2.documents(root)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ("new original", r"1 originals with text but none saved \['a/new.md'\]"),
        ("removed original", r"1 texts without an original \['a/minutes.md'\]"),
    ],
)
def test_a_corpus_text_out_of_step_with_the_corpus_is_refused(root, change, said):
    corpus = root / "corpus"
    if change == "new original":
        write(corpus / "a" / "new.md", "Added after the text was built.")
    else:
        (corpus / "a" / "minutes.md").unlink()

    with pytest.raises(ValueError, match=f"{said}.*running_example_2.text_corpus`"):
        running_example_2.documents(root)


def test_each_question_is_a_task_with_its_id_and_gold_and_no_instructions(root):
    write(root / "questions.json", json.dumps([PLAN, DEAL]))

    tasks = list(running_example_2.tasks())

    assert [(task.id, task.question, task.gold) for task in tasks] == [
        ("b3-plan", "What happened to the plan?", None),
        ("b4-deal", "Who made the deal?", None),
    ]
    assert all(task.instructions == "" for task in tasks)
    assert all(task.prompt == task.question for task in tasks)


def test_two_questions_with_one_id_are_refused(root):
    write(root / "questions.json", json.dumps([PLAN, {**DEAL, "id": PLAN["id"]}]))

    with pytest.raises(ValueError, match="repeats the ids \\['b3-plan'\\]"):
        list(running_example_2.tasks())


def run_once(runs_dir):
    """Runs the fixture's running-example-2 with the llm method; returns the run's
    summary."""
    with structlog.testing.capture_logs() as logs:
        run.main(
            [
                "--benchmark=running-example-2",
                "--method=llm",
                f"--model={MODEL}",
                f"--runs-dir={runs_dir}",
            ]
        )
    (summary,) = [log for log in logs if log["event"] == "run_finished"]
    return {key: summary[key] for key in ("answered", "skipped")}


def test_a_question_added_after_a_run_is_the_only_one_the_next_run_answers(
    root, method_and_judge, monkeypatch, tmp_path
):
    monkeypatch.setattr(run, "DOTENV", tmp_path / ".env")
    requests = method_and_judge(method="The Council delayed it.", judge="unused")
    run_once(tmp_path / "runs")
    write(root / "questions.json", json.dumps([PLAN, DEAL]))

    assert run_once(tmp_path / "runs") == {"answered": 1, "skipped": 1}

    asked = [request["messages"][0]["content"] for request in requests["method"]]
    assert asked == [PLAN["question"], DEAL["question"]]
    folder = tmp_path / "runs" / "running-example-2" / "llm" / safe_name(MODEL)
    answer = json.loads((folder / "b4-deal" / "answer.json").read_text("utf-8"))
    assert answer["text"] == "The Council delayed it."


def test_the_benchmark_is_one_question_over_the_449_files_of_its_corpus(promise_pay):
    corpus = REAL_FOLDER / "corpus"
    files = {
        path.relative_to(corpus).as_posix()
        for path in corpus.rglob("*")
        if path.is_file()
    }

    assert (promise_pay.id, promise_pay.question) == ("promise-pay", PROMISE_PAY)
    assert promise_pay.gold == GOLD
    assert len(promise_pay.documents) == DOCUMENTS
    assert set(promise_pay.documents) == files


def test_each_original_has_its_text_and_each_text_its_original():
    corpus, text = REAL_FOLDER / "corpus", REAL_FOLDER / "corpus-text"
    originals = {
        p.relative_to(corpus).as_posix() for p in corpus.rglob("*") if p.is_file()
    }
    texts = {p.relative_to(text).as_posix() for p in text.rglob("*") if p.is_file()}

    assert texts == {f"{name}.txt" for name in originals}
    assert len(originals) == DOCUMENTS


@pytest.mark.parametrize("name", STORY)
def test_the_storys_documents_are_in_the_corpus(promise_pay, name):
    assert name in promise_pay.documents
    assert (REAL_FOLDER / "corpus" / name).is_file()


def test_the_judge_gets_the_question_and_gold_and_the_answer_alone_to_grade(
    judge_replies,
):
    requests = judge_replies(ALL_YES)

    running_example_2.score(PROMISE_PAY_TASK, " The meals started this fall.\n")

    (request,) = requests
    assert request["model"] == "openai/gpt-6-luna"
    system, user = request["messages"]
    assert system["role"] == "system"
    assert f"<question>\n{PROMISE_PAY}\n</question>" in system["content"]
    assert f"<gold_answer>\n{GOLD}\n</gold_answer>" in system["content"]
    for criterion in CRITERIA:
        assert f"{criterion}: " in system["content"]
    assert user == {
        "role": "user",
        "content": "<model_answer>\nThe meals started this fall.\n</model_answer>",
    }
    schema = request["response_format"]["json_schema"]["schema"]
    assert list(schema["properties"]) == list(CRITERIA)


@pytest.mark.parametrize(
    ("met", "score"),
    [
        (CRITERIA, 1),
        (("promise_correct",), 0.5),
        (("funding_found",), 0.5),
        ((), 0),
    ],
)
def test_each_criterion_is_a_yes_or_no_and_the_score_the_share_met(
    judge_replies, met, score
):
    grades = {criterion: "yes" if criterion in met else "no" for criterion in CRITERIA}
    judge_replies(json.dumps(grades))

    verdict = running_example_2.score(PROMISE_PAY_TASK, "The meals started.")

    assert verdict.score == score
    assert verdict.metrics == {c: int(c in met) for c in CRITERIA}
    assert verdict.model == "openai/gpt-6-luna"


@pytest.mark.parametrize("answer", ["", " \n "])
def test_an_empty_answer_scores_zero_and_the_judge_is_not_asked(judge_replies, answer):
    requests = judge_replies(ALL_YES)

    verdict = running_example_2.score(PROMISE_PAY_TASK, answer)

    assert (verdict.score, verdict.metrics) == (0, dict.fromkeys(CRITERIA, 0))
    assert requests == []


def test_a_question_without_the_judges_criteria_is_refused(judge_replies):
    requests = judge_replies(ALL_YES)
    other = Task(
        id="b3-plan",
        question=PLAN["question"],
        instructions="",
        documents={},
        gold="It was delayed.",
        metadata={},
    )

    with pytest.raises(ValueError, match="only promise-pay"):
        running_example_2.score(other, "It was delayed.")
    assert requests == []
