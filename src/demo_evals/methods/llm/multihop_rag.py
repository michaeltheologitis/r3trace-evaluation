"""MultiHop-RAG's messages for the llm baseline, as LC-EBG's ``run_baseline.py`` lays
them out: a system message of its evidence-based prompt (adapted to ask for free-text
answers with line citations), and a user message of the task's documents as its
``build_haystack.py`` numbers them, each line after ``"{i}: "``, from 0 across all of
them, inside ``<context>``, then a blank line and ``Question:`` with the question. Its
format instructions and JSON example are left out: Luna reads the cited lines from the
reply.

The lines are the benchmark's own, its haystack's, so a number the reply cites is the
line the benchmark scores. :func:`lines` makes each line, as it is sent with its number,
a document, so that a request too long for the window is cut in whole lines that keep
their numbers and the cut counts the numbers too; :func:`messages` renders a task as
:func:`lines` gives it."""

import dataclasses

import jinja2

from demo_evals.benchmarks.multihop_rag import multihop_rag as benchmark
from demo_evals.core import Task

PROMPTS = jinja2.Environment(
    loader=jinja2.PackageLoader("demo_evals.methods.llm", "prompts"),
    undefined=jinja2.StrictUndefined,
)
SYSTEM_MESSAGE = PROMPTS.get_template("multihop_rag_system.j2").render()
USER_MESSAGE = PROMPTS.get_template("multihop_rag_user.j2")
NUMBERED_LINE = PROMPTS.from_string("{{ number }}: {{ line }}")


def lines(task: Task) -> Task:
    """``task`` with one document per line of its haystack, as it is sent: the line's
    number from 0, as LC-EBG numbers it, ``": "`` and the line; each named by its
    number."""
    numbered = enumerate(benchmark.haystack(task.documents).split("\n"))
    documents = {
        str(n): NUMBERED_LINE.render(number=n, line=line) for n, line in numbered
    }
    return dataclasses.replace(task, documents=documents)


def messages(task: Task) -> list[dict[str, str]]:
    """For ``task`` as :func:`lines` gives it: a system message of LC-EBG's prompt; then
    a user message of its numbered lines, one a line, inside ``<context>``, then a blank
    line and ``Question:`` with its question."""
    user = USER_MESSAGE.render(lines=task.documents.values(), question=task.question)
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user},
    ]
