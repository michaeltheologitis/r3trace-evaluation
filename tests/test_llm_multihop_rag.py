import dataclasses
import json

from demo_evals.benchmarks.multihop_rag import multihop_rag as benchmark
from demo_evals.core import Endpoint
from demo_evals.methods.llm import llm as method
from demo_evals.methods.llm import multihop_rag

SYSTEM = (
    "Your job is to answer the question entirely from the context and provide a "
    "reference. Your answer should cite all lines the answer is based on. Answer the "
    "question based on information only from the context. If the question is not "
    "answerable from the context, answer NA. Your response should contain the answer "
    "and all lines (numbers) the answer is based on."
)
QUESTION = "Which company expects its new chip to ship in 2024?"
DOCUMENTS = {"A": "[DOC] A | Wire | 2023-10-01\nOne.\nTwo.", "B": "[DOC] B\nThree."}
ENDPOINT = Endpoint("hosted_vllm/test-model")
REPLY = "Delta Co. Lines 13, 14."
WINDOW = 1_000
BUDGET = 900


def chip_task():
    return next(task for task in benchmark.tasks() if task.id == "4")


def sent(task):
    """The messages the llm baseline builds for ``task`` when nothing is cut."""
    return multihop_rag.messages(multihop_rag.lines(task))


def numbered_lines(user):
    """The lines of a user message's ``<context>``, by the number each is sent under."""
    context = user.removeprefix("<context>\n").partition("\n</context>")[0]
    return dict(line.split(": ", 1) for line in context.split("\n"))


def test_the_system_message_is_the_multihop_rag_prompt(
    multihop_rag_downloads,
):
    system, _ = sent(chip_task())

    assert system == {"role": "system", "content": SYSTEM}


def test_the_user_message_is_the_numbered_context_then_the_question(
    multihop_rag_downloads,
):
    task = dataclasses.replace(chip_task(), documents=DOCUMENTS)

    _, user = sent(task)

    assert user == {
        "role": "user",
        "content": "<context>\n"
        "0: [DOC] A | Wire | 2023-10-01\n"
        "1: One.\n"
        "2: Two.\n"
        "3: [DOC] B\n"
        "4: Three.\n"
        "</context>\n"
        "\n"
        f"Question: {QUESTION}",
    }


def test_the_lines_are_numbered_from_0_across_the_documents_joined_in_order(
    multihop_rag_downloads,
):
    for task in benchmark.tasks():
        _, user = sent(task)

        lines = numbered_lines(user["content"])
        assert list(lines) == [str(number) for number in range(len(lines))]
        assert "\n".join(lines.values()) == "\n".join(task.documents.values())


def test_each_gold_line_is_sent_under_the_number_the_benchmark_scores(
    multihop_rag_downloads,
):
    for task in benchmark.tasks():
        _, user = sent(task)

        lines = numbered_lines(user["content"])
        facts = [" ".join(fact.split()) for fact in task.gold["evidence_facts"]]
        for number in task.gold["evidence_lines"]:
            assert any(fact.startswith(lines[str(number)]) for fact in facts)


def test_gold_and_metadata_are_in_neither_message(multihop_rag_downloads):
    task = dataclasses.replace(
        chip_task(),
        gold={"answer": "A-GOLD-NEVER-SENT", "evidence_lines": [99_999]},
        metadata={"question_type": "A-TYPE-NEVER-SENT"},
    )

    sent_text = json.dumps(sent(task))

    assert "NEVER-SENT" not in sent_text
    assert "99999" not in sent_text


def test_a_request_too_long_is_cut_in_whole_lines_that_keep_their_numbers(
    multihop_rag_downloads, model, tmp_path, tokens_are_characters, litellm_window
):
    completion = model(REPLY)
    litellm_window(WINDOW)
    task = chip_task()
    _, whole_user = sent(task)
    every_line = numbered_lines(whole_user["content"])

    answer = method.answer(
        task, ENDPOINT, tmp_path, completion=completion, benchmark="multihop-rag"
    )

    (request,) = completion.requests
    system, user = request["messages"]
    kept = numbered_lines(user["content"])
    cut = [int(number) for number in every_line if number not in kept]
    assert system == {"role": "system", "content": SYSTEM}
    assert user["content"].endswith(f"\n</context>\n\nQuestion: {QUESTION}")
    assert kept.items() <= every_line.items()
    assert list(kept) == [number for number in every_line if number in kept]
    assert cut == list(range(cut[0], cut[-1] + 1))
    assert 0 < cut[0] and cut[-1] < len(every_line) - 1
    assert len(SYSTEM) + len(user["content"]) <= BUDGET == int(WINDOW * 0.9)
    assert answer.truncation["truncated"] is True
    assert answer.truncation["document_tokens_before"] == sum(
        len(f"{number}: {line}") for number, line in every_line.items()
    )
    assert answer.truncation["document_tokens_after"] == sum(
        len(f"{number}: {line}") for number, line in kept.items()
    )
