import dataclasses

from demo_evals.benchmarks.multihop_rag import multihop_rag as benchmark
from demo_evals.methods.claude_code import claude_code
from demo_evals.methods.llm import multihop_rag as llm_multihop_rag
from demo_evals.methods.openhands import multihop_rag

INSTRUCTION = (
    "Your job is to answer the question entirely from the context and provide a "
    "reference. Your answer should cite all lines the answer is based on. Answer the "
    "question based on information only from the context. If the question is not "
    "answerable from the context, answer NA. Your response should contain the answer "
    "and all lines (numbers) the answer is based on."
)
WHERE = "The documents are the files in the current folder."
NUMBERS = "Each line of the files begins with its line number; cite those numbers."
QUESTION = "Which company expects its new chip to ship in 2024?"
DOCUMENTS = {"A": "[DOC] A | Wire | 2023-10-01\nOne.\nTwo.", "B": "[DOC] B\nThree."}


def chip_task(variant=benchmark.PLAIN):
    return next(task for task in benchmark.tasks(variant) if task.id == "4")


def by_number(documents):
    """The lines of ``documents``, joined, by the number each is given under."""
    joined = "\n".join(documents.values())
    return dict(line.split(": ", 1) for line in joined.split("\n"))


def test_each_article_is_one_document_of_its_lines_numbered_across_the_articles(
    multihop_rag_downloads,
):
    task = dataclasses.replace(chip_task(), documents=DOCUMENTS)

    assert multihop_rag.documents(task) == {
        "A": "0: [DOC] A | Wire | 2023-10-01\n1: One.\n2: Two.",
        "B": "3: [DOC] B\n4: Three.",
    }


def test_the_documents_joined_are_the_llm_baselines_numbered_lines_uncut(
    multihop_rag_fillers,
):
    for variant in benchmark.VARIANTS:
        for task in benchmark.tasks(variant):
            documents = multihop_rag.documents(task)
            llm_lines = llm_multihop_rag.lines(task).documents.values()

            assert list(documents) == list(task.documents)
            assert "\n".join(documents.values()) == "\n".join(llm_lines)


def test_each_gold_line_is_given_under_the_number_the_benchmark_scores(
    multihop_rag_downloads,
):
    for task in benchmark.tasks():
        lines = by_number(multihop_rag.documents(task))

        facts = [" ".join(fact.split()) for fact in task.gold["evidence_facts"]]
        for number in task.gold["evidence_lines"]:
            assert any(fact.startswith(lines[str(number)]) for fact in facts)


def test_the_prompt_is_the_llm_instruction_the_question_then_where_the_documents_are(
    multihop_rag_downloads,
):
    task = chip_task()

    prompt = multihop_rag.prompt(task)

    assert prompt == f"{INSTRUCTION}\n\nQuestion: {QUESTION}\n\n{WHERE} {NUMBERS}"
    assert prompt.startswith(
        f"{llm_multihop_rag.SYSTEM_MESSAGE}\n\nQuestion: {task.question}\n\n"
    )
    assert prompt.endswith(
        f"{claude_code.asked(task).removeprefix(task.prompt)} {NUMBERS}"
    )


def test_gold_and_metadata_are_in_none_of_the_documents_or_the_prompt(
    multihop_rag_downloads,
):
    task = dataclasses.replace(
        chip_task(),
        gold={"answer": "A-GOLD-NEVER-SENT", "evidence_lines": [99_999]},
        metadata={"question_type": "A-TYPE-NEVER-SENT"},
    )

    given = "\n".join(
        [*multihop_rag.documents(task).values(), multihop_rag.prompt(task)]
    )

    assert "NEVER-SENT" not in given
    assert "99999" not in given
