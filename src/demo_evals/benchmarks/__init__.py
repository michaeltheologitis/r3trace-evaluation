from collections.abc import Iterator

# Aliased so that `demo_evals.benchmarks.multihop_rag` stays the subpackage, not the
# module.
from demo_evals.benchmarks.multihop_rag import multihop_rag as multihop_rag_benchmark
from demo_evals.benchmarks.running_example_2 import (
    running_example_2 as running_example_2_benchmark,
)
from demo_evals.core import Task

BENCHMARKS = {
    "multihop-rag": multihop_rag_benchmark,
    "running-example-2": running_example_2_benchmark,
}


def benchmark_tasks(benchmark: str) -> Iterator[Task]:
    """The tasks of ``benchmark``: ``name:variant``, or a bare name, for a benchmark
    without variants or one whose ``VARIANTS`` hold ``""`` (plain MultiHop-RAG)."""
    name, _, variant = benchmark.partition(":")
    tasks = BENCHMARKS[name].tasks
    return tasks(variant) if variant else tasks()
