from pathlib import Path

from demo_evals.benchmarks.running_example_2 import running_example_2 as benchmark
from demo_evals.core import Task

BLANK_LINE = "\n\n"
ASK_FOR_QUOTES = (
    "Please also give the exact quotes from the documents that support your answer, "
    "with the file each quote comes from."
)


def question(task: Task) -> str:
    """What Claude Code is asked for a running-example-2 task, before the sentence
    saying where the documents are: its question, then a blank line and the request for
    the exact quotes that support the answer, each with its file."""
    return BLANK_LINE.join((task.question, ASK_FOR_QUOTES))


def files(task: Task) -> dict[str, Path]:
    """The files Claude Code gets for a running-example-2 task: each document's
    original in its corpus (PDF, Word or HTML), at its path below ``corpus/``, which is
    the document's name."""
    corpus = benchmark.FOLDER / benchmark.CORPUS
    return {name: corpus / name for name in task.documents}
