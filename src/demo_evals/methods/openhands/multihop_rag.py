"""MultiHop-RAG for openhands, as the llm baseline asks it.
OpenHands' working folder holds the task's articles, one a file, each line after its
number as the llm baseline numbers it, ``"{i}: "``, from 0 across the documents joined
in order, as the benchmark numbers its gold lines: the same lines in the same order,
never cut, each article's ``[DOC] title | source | date`` line first, so that the lines
it reads carry the numbers its answer can cite. It is asked the llm baseline's system
message, LC-EBG's instruction to answer and cite the lines the answer is based on, then
a blank line and ``Question:`` with the question, as the llm baseline's user message
ends, then a blank line and claude-code's sentence saying where the documents are, and
one saying that each line begins with its line number, the one to cite (without it,
it numbered each file's lines itself with ``nl -ba`` and cited those). Its reply is free text, as the llm baseline's is, which the benchmark's parse reads the
cited lines from.

The numbering and the instruction are copied from gpt-researcher's module
(``demo_evals.methods.gpt_researcher.multihop_rag``), itself the llm baseline's, and the
sentence from claude-code's ``question.j2``, not imported, so that each method's module
for a benchmark stands alone."""

import itertools

import jinja2

from demo_evals.core import Task

PROMPTS = jinja2.Environment(
    loader=jinja2.PackageLoader("demo_evals.methods.openhands", "prompts"),
    undefined=jinja2.StrictUndefined,
)
PROMPT = PROMPTS.get_template("multihop_rag_prompt.j2")
NUMBERED_LINE = PROMPTS.from_string("{{ number }}: {{ line }}")


def documents(task: Task) -> dict[str, str]:
    """Each of ``task``'s documents by its name, in order, as one text of its lines, a
    newline between them, each line after its number, ``": "``, numbered from 0 across
    the documents joined in order by newlines, as the benchmark's haystack is."""
    numbers = itertools.count()
    return {
        name: "\n".join(
            NUMBERED_LINE.render(number=next(numbers), line=line)
            for line in text.split("\n")
        )
        for name, text in task.documents.items()
    }


def prompt(task: Task) -> str:
    """What OpenHands is asked for ``task``: the llm baseline's instruction, a blank
    line, ``Question:`` and its question, a blank line, then that the documents are the
    files in the current folder and that each line begins with the number to cite."""
    return PROMPT.render(question=task.question)
