from demo_evals.benchmarks.multihop_rag import multihop_rag as benchmark
from demo_evals.methods.r3trace import multihop_rag


def test_r3trace_is_asked_the_question_alone(multihop_rag_downloads):
    task = next(task for task in benchmark.tasks() if task.id == "4")

    assert multihop_rag.question(task) == (
        "Which company expects its new chip to ship in 2024?"
    )
