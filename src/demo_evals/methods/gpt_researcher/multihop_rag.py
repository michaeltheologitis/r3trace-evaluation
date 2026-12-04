"""MultiHop-RAG for gpt-researcher, as the llm baseline asks it.
GPT-Researcher's local documents are the task's articles, one a file, each line after
its number as the llm baseline numbers it, ``"{i}: "``, from 0 across the documents
joined in order, as the benchmark numbers its gold lines: the same lines in the same
order, never cut, each article's ``[DOC] title | source | date`` line first, so the
chunks GPT-Researcher reads carry the numbers its report can cite. Its query, which it
chooses its agent, plans and searches from, is the bare question, as r3trace is asked.
Its report is written to its custom prompt (``write_report(custom_prompt=
...)``): the llm baseline's system message, LC-EBG's instruction to answer and cite the
lines the answer is based on, then a blank line and ``Question:`` with the question, as
the llm baseline's user message ends, since GPT-Researcher's writer is given the custom
prompt and the context alone. The report is free text, as the llm baseline's reply is,
which the benchmark's parse reads the cited lines from.

The numbering and the instruction are copied from the llm baseline's module
(``demo_evals.methods.llm.multihop_rag``) and its ``multihop_rag_system.j2``, not
imported, so that each method's module for a benchmark stands alone."""

import itertools

import jinja2

from demo_evals.core import Task

PROMPTS = jinja2.Environment(
    loader=jinja2.PackageLoader("demo_evals.methods.gpt_researcher", "prompts"),
    undefined=jinja2.StrictUndefined,
)
CUSTOM_PROMPT = PROMPTS.get_template("multihop_rag_custom_prompt.j2")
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


def query(task: Task) -> str:
    """GPT-Researcher's query for ``task``: its question alone."""
    return task.question


def custom_prompt(task: Task) -> str:
    """The custom prompt GPT-Researcher writes its report for ``task`` to: the llm
    baseline's instruction, a blank line, then ``Question:`` and its question."""
    return CUSTOM_PROMPT.render(question=task.question)
