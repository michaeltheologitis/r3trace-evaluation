import pytest

from demo_evals.benchmarks.running_example_2 import running_example_2 as benchmark
from demo_evals.core import Endpoint, Task
from demo_evals.methods.claude_code import claude_code as method
from demo_evals.methods.claude_code import running_example_2

ENDPOINT = Endpoint("claude-opus-5-5")
PROMISE_PAY = (
    "What happened with Mayor Wilson’s promise of free food for all Seattle public "
    "school students, and how will Seattle pay for it?"
)
ASKED = """\
What happened with Mayor Wilson’s promise of free food for all Seattle public school \
students, and how will Seattle pay for it?

Please also give the exact quotes from the documents that support your answer, with the \
file each quote comes from.

The documents are the files in the current folder and its subfolders."""
ORIGINALS = {
    "mayor/post.pdf": b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\nThe Mayor promised free meals.",
    "city-council/bills/CB-121253/2026-07-31_amendment-4.pdf": b"%PDF-1.4\n\xff\x00",
    "school-district/news/levy.docx": b"PK\x03\x04\x14\x00\x06\x00 levy",
}
REAL_CORPUS = benchmark.FOLDER / benchmark.CORPUS


@pytest.fixture
def promise_pay():
    """Running-example-2's task as its benchmark builds it: the question, no
    instructions and no gold, its documents named by their paths below ``corpus/``."""
    return Task(
        id="promise-pay",
        question=PROMISE_PAY,
        instructions="",
        documents={name: f"The text of {name}." for name in ORIGINALS},
        gold=None,
        metadata={},
    )


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """A running-example-2 whose ``corpus/`` holds ``ORIGINALS``; returns that
    folder."""
    folder = tmp_path / "running_example_2"
    for name, content in ORIGINALS.items():
        (folder / "corpus" / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / "corpus" / name).write_bytes(content)
    monkeypatch.setattr(benchmark, "FOLDER", folder)
    return folder / "corpus"


def task_folder(tmp_path):
    return tmp_path / "runs" / "running-example-2" / "claude-code" / "m" / "promise-pay"


def test_claude_code_is_asked_the_question_then_for_quotes_then_where_the_files_are(
    promise_pay,
):
    assert method.asked(promise_pay, "running-example-2") == ASKED


def test_the_modules_question_is_all_but_the_documents_sentence(promise_pay):
    assert running_example_2.question(promise_pay) == ASKED.rpartition("\n\n")[0]


def test_the_files_are_each_documents_original_in_this_benchmarks_corpus(promise_pay):
    files = running_example_2.files(promise_pay)

    assert files == {name: REAL_CORPUS / name for name in ORIGINALS}
    assert REAL_CORPUS.parent.name == "running_example_2"


def test_work_holds_the_corpus_originals_at_their_paths_not_the_texts(
    fake_claude, tmp_path, promise_pay, corpus
):
    fake_claude()

    answer = method.answer(
        promise_pay, ENDPOINT, task_folder(tmp_path), benchmark="running-example-2"
    )

    (call,) = fake_claude.calls()
    assert answer.error is None
    assert call["argv"][2] == ASKED
    assert {
        name: content.encode(errors="surrogateescape")
        for name, content in call["files"].items()
    } == ORIGINALS


def test_the_real_tasks_files_are_its_corpus_originals_all_there():
    (task,) = benchmark.tasks()

    files = running_example_2.files(task)

    assert set(files) == set(task.documents)
    assert all(path.parent.is_relative_to(REAL_CORPUS) for path in files.values())
    assert all(path.is_file() for path in files.values())
