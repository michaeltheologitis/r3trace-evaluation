"""Running-example-2: the demo's running example, what became of Seattle's plan for
universal free school meals, over the files of the source collection that rule B keeps,
in ``corpus/`` beside this module (its ``README.md`` says which and why); there are no
variants.

A task's documents are exactly the corpus as ``r3trace.read_documents`` reads its
``corpus/`` folder, and nothing else: the same names, texts and order. They are read
from ``corpus-text/``, which ``text_corpus.py`` builds from ``corpus/`` (and
``selection.py`` copies along with it), each file r3trace's walk reads saved as
``corpus-text/<its path>.txt`` (none for a file r3trace drops, having no text), so a run
needn't re-read the PDFs. Each is
named by its original's path below ``corpus/``, and they come sorted by path, as r3trace's
walk sorts them. ``corpus-text/`` is refused when it is missing or out of step with
``corpus/``: a text without an original, or an original r3trace reads text from without a
text.

The questions are ``questions.json``'s, each ``{id, question, gold}``, in the file's
order: a task's id is its question's, with no instructions, and its gold is the
question's gold answer, ``null`` until it has one. Only ``promise-pay`` is scored: the
judge's model grades an answer on that question's two criteria (:func:`score`).
"""

import json
import statistics
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import jinja2
from pydantic import BaseModel

from demo_evals import judge
from demo_evals.core import Task, Verdict

if TYPE_CHECKING:
    from r3trace.runs import StageRun

FOLDER = Path(__file__).parent
VARIANTS = ()
QUESTIONS_FILE = "questions.json"
CORPUS = "corpus"
CORPUS_TEXT = "corpus-text"
TEXT_SUFFIX = ".txt"
NO_INSTRUCTIONS = ""
LOCK_FILE_PREFIX = "~$"
MACOS_METADATA_FOLDER = "__MACOSX"
SHOWN_PATHS = 5
REBUILD = (
    "uv run --no-sync python -m demo_evals.benchmarks.running_example_2.text_corpus"
)
JUDGED_QUESTION = "promise-pay"
YES = "yes"

PROMPTS = jinja2.Environment(
    loader=jinja2.PackageLoader("demo_evals.benchmarks.running_example_2", "prompts"),
    undefined=jinja2.StrictUndefined,
)
JUDGE_SYSTEM_PROMPT = PROMPTS.get_template("judge_system.j2")
JUDGE_PROMPT = PROMPTS.get_template("judge.j2")


class Grade(BaseModel):
    promise_correct: Literal["yes", "no"]
    funding_found: Literal["yes", "no"]


CRITERIA = tuple(Grade.model_fields)


def tasks() -> Iterator[Task]:
    """A task for each question of ``questions.json``, in its order, over the corpus;
    refused if two questions share an id."""
    questions = json.loads((FOLDER / QUESTIONS_FILE).read_text(encoding="utf-8"))
    ids = [question["id"] for question in questions]
    repeated = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
    if repeated:
        raise ValueError(f"{QUESTIONS_FILE} repeats the ids {repeated}")
    corpus = documents(FOLDER)
    for question in questions:
        yield Task(
            id=question["id"],
            question=question["question"],
            instructions=NO_INSTRUCTIONS,
            documents=corpus,
            gold=question["gold"],
            metadata={},
        )


def score(
    task: Task,
    answer_text: str,
    quotes: Sequence[Mapping[str, Any]] = (),
    run: "StageRun | None" = None,
) -> Verdict:
    """Each of ``promise-pay``'s two criteria, the promise kept and this year's funding
    found, 1 if the judge's model finds the answer meets it, else 0, in the metrics,
    judged from the question, the gold answer and the answer alone, its call recorded in
    ``run`` if given; the score, until the grade is decided, is the share of criteria
    met. An empty answer meets none, the judge not asked; ``quotes`` play no part. The
    criteria are ``promise-pay``'s, so any other question is refused."""
    if task.id != JUDGED_QUESTION:
        raise ValueError(f"{task.id}: only {JUDGED_QUESTION} has the judge's criteria")
    model = judge.model()
    reply = answer_text.strip()
    if not reply:
        return Verdict(score=0, model=model, metrics=dict.fromkeys(CRITERIA, 0))
    system = JUDGE_SYSTEM_PROMPT.render(question=task.question, gold=task.gold)
    grade = judge.ask(
        system, JUDGE_PROMPT.render(answer=reply), Grade, model=model, run=run
    )
    metrics = {
        criterion: int(getattr(grade, criterion) == YES) for criterion in CRITERIA
    }
    return Verdict(
        score=statistics.mean(metrics.values()), model=model, metrics=metrics
    )


def documents(folder: Path) -> dict[str, str]:
    """``r3trace.read_documents(folder / "corpus")``, read from ``folder / "corpus-text"``:
    each document named by its original's path below ``corpus/``, sorted by path as
    r3trace's walk is; refused when ``corpus-text/`` is missing or out of step with
    ``corpus/``."""
    # Imported here so that loading the benchmarks does not load litellm.
    import r3trace
    from r3trace.documents import TEXT_SUFFIXES

    corpus, text = folder / CORPUS, folder / CORPUS_TEXT
    rebuild = f"rebuild it with `{REBUILD}`"
    if not text.is_dir():
        raise ValueError(f"{text} is missing; {rebuild}")
    copies = {
        path.relative_to(text).as_posix().removesuffix(TEXT_SUFFIX): path
        for path in text.rglob(f"*{TEXT_SUFFIX}")
    }
    originals = {
        path.relative_to(corpus).as_posix()
        for path in corpus.rglob("*")
        if path.is_file() and _walked(path.relative_to(corpus), tuple(TEXT_SUFFIXES))
    }
    without_original = sorted(copies.keys() - originals)
    without_text = sorted(
        name
        for name in originals - copies.keys()
        if r3trace.read_documents(corpus / name)
    )
    if without_original or without_text:
        raise ValueError(
            f"{text} is out of step with {corpus}: "
            f"{len(without_original)} texts without an original "
            f"{without_original[:SHOWN_PATHS]}, {len(without_text)} originals with "
            f"text but none saved {without_text[:SHOWN_PATHS]}; {rebuild}"
        )
    return {
        name: copies[name].read_text(encoding="utf-8", newline="")
        for name in sorted(copies, key=Path)
    }


def _walked(relative: Path, suffixes: tuple[str, ...]) -> bool:
    """Whether r3trace's walk of a folder reads the file at ``relative`` below it: one of
    its ``suffixes``, not Office's lock file, and nothing hidden or under
    ``__MACOSX``."""
    return (
        relative.name.lower().endswith(suffixes)
        and not relative.name.startswith(LOCK_FILE_PREFIX)
        and not any(
            part.startswith(".") or part == MACOS_METADATA_FOLDER
            for part in relative.parts
        )
    )
