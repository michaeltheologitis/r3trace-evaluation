from demo_evals.core import Task


def question(task: Task) -> str:
    """What r3trace is asked for a MultiHop-RAG task: its question alone."""
    return task.question
