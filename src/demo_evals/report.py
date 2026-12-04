"""A Markdown report of every model run folder under a runs folder, written to stdout:
one row per benchmark, method, model (with its K and embedder, for a run that
retrieves) and seed, with the count of tasks whose documents
the method cut to fit the model's window, then, for a benchmark that scores several
ways, the mean per metric, then, for a benchmark whose module defines
``aggregate(tasks) -> dict[str, float]``, its run-level metrics: those, like macro-F1,
that are not an average of per-task scores. ``aggregate`` is given each task folder's
``answer`` and ``verdict`` (``None`` if not judged) and treats a task without a verdict
as one with no prediction. A benchmark whose module has no ``score`` is not scored
yet: its runs get no accuracy.

Runs are grouped by their identity but for the seed. In each table, the runs of a
group with two or more seeds are followed by a row of the mean of each accuracy and
run-level metric over those seeds and, in brackets, its lowest and highest; an
unseeded run is shown but left out of it. Seeds that attempted different tasks get no
such row, and a line after the tables says so.

    uv run python -m demo_evals.report [runs]
"""

import argparse
import collections
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from demo_evals import run
from demo_evals.benchmarks import BENCHMARKS

NO_VALUE = "–"
NOTE = (
    "Accuracy (all) is over every attempted task, a failed or unjudged answer "
    "counting as 0; accuracy (judged) is over the judged answers only. A run-level "
    "metric's value (all) is over every attempted task too, a failed or unjudged "
    "answer counting as no prediction, wrong for its gold label; value (judged) is "
    'over the judged answers only. A row whose seed is "mean of N seeds" gives, '
    "for each accuracy and run-level metric, the mean over the N runs above it that "
    "differ only in seed, and in brackets the lowest and the highest."
)
SUMMARY_HEADER = (
    "Benchmark",
    "Method",
    "Model",
    "Seed",
    "Attempted",
    "Answered",
    "Failed",
    "Truncated",
    "Judged",
    "Accuracy (all)",
    "Accuracy (judged)",
    "Prompt tokens",
    "Completion tokens",
    "USD",
    "Median seconds",
)
METRIC_HEADER = (
    "Benchmark",
    "Method",
    "Model",
    "Seed",
    "Metric",
    "Attempted",
    "Judged",
    "Accuracy (all)",
    "Accuracy (judged)",
)
RUN_METRIC_HEADER = (
    "Benchmark",
    "Method",
    "Model",
    "Seed",
    "Metric",
    "Attempted",
    "Judged",
    "Value (all)",
    "Value (judged)",
)
SEED_COLUMN = SUMMARY_HEADER.index("Seed")
NAME_COLUMNS = SEED_COLUMN + 1


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m demo_evals.report")
    parser.add_argument("runs_dir", type=Path, nargs="?", default=Path("runs"))
    args = parser.parse_args(argv)
    sys.stdout.write(report(args.runs_dir))


def report(runs_dir: Path) -> str:
    """The report of every model run folder under ``runs_dir``, the runs that differ
    only in seed together, then, for those, rows of their accuracies over the seeds,
    unless the seeds ran different questions, which a line says instead."""
    summary_rows, metric_rows, run_metric_rows, differing = [], [], [], []
    for group in _groups(runs_dir):
        summaries, metrics, run_metrics, same_questions = _group_rows(group)
        if same_questions:
            summaries += _over_seeds(summaries, keys=0)
            metrics += _over_seeds(metrics, keys=1)
            run_metrics += _over_seeds(run_metrics, keys=1)
        else:
            names = " · ".join(map(str, summaries[0][:SEED_COLUMN]))
            differing.append(f"The seeds of {names} ran different questions: no mean.")
        summary_rows += summaries
        metric_rows += metrics
        run_metric_rows += run_metrics
    metrics = ["Mean per metric:", "", _table(METRIC_HEADER, metric_rows), ""]
    run_metrics = [
        "Run-level metrics:",
        "",
        _table(RUN_METRIC_HEADER, run_metric_rows),
        "",
    ]
    return "\n".join(
        [
            _table(SUMMARY_HEADER, summary_rows),
            "",
            *(metrics if metric_rows else []),
            *(run_metrics if run_metric_rows else []),
            *(differing + [""] if differing else []),
            NOTE,
            "",
        ]
    )


def _groups(runs_dir: Path) -> list[list[tuple[Path, dict[str, Any]]]]:
    """The ``run.json`` of each model run folder under ``runs_dir`` and its record,
    grouped by their identity but for the seed, the groups in the order of their
    first paths and the runs of each by seed, the unseeded first."""
    groups = collections.defaultdict(list)
    for run_json in sorted(runs_dir.glob("*/*/*/run.json")):
        record = run.read_run(run_json)
        rest = {k: v for k, v in record["identity"].items() if k != "seed"}
        groups[tuple(sorted(rest.items()))].append((run_json, record))
    return [sorted(group, key=_seed_order) for group in groups.values()]


def _seed_order(run_and_record: tuple[Path, dict[str, Any]]) -> tuple[bool, int]:
    seed = run_and_record[1]["identity"]["seed"]
    return seed is not None, seed or 0


def _group_rows(
    group: list[tuple[Path, dict[str, Any]]],
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], list[tuple[Any, ...]], bool]:
    """The summary rows, the rows for each metric and the rows for each run-level
    metric of ``group``'s runs, and whether its seeded runs all attempted the same
    tasks."""
    summaries, metrics, run_metrics, questions = [], [], [], set()
    for run_json, record in group:
        tasks = _tasks(run_json.parent)
        summary, its_metrics, its_run_metrics = _rows(run_json, record, tasks)
        summaries.append(summary)
        metrics += its_metrics
        run_metrics += its_run_metrics
        if record["identity"]["seed"] is not None:
            questions.add(frozenset(task["answer"]["task_id"] for task in tasks))
    return summaries, metrics, run_metrics, len(questions) <= 1


def _rows(
    run_json: Path, record: dict[str, Any], tasks: list[dict[str, Any]]
) -> tuple[tuple[Any, ...], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """The run's summary row, its row for each metric and its row for each run-level
    metric, each starting with its names and seed; ``tasks`` are its tasks."""
    invocation = record["invocations"][-1]
    names = (*_names(run_json, record), record["identity"]["seed"])
    metrics = [(*names, m, *_accuracy(tasks, m)) for m in _metrics(tasks)]
    benchmark = invocation["arguments"]["benchmark"]
    run_metrics = [(*names, *row) for row in _run_metrics(benchmark, tasks)]
    return (*names, *_summary(tasks, _scored(benchmark))), metrics, run_metrics


def _scored(benchmark: str) -> bool:
    """Whether ``benchmark``, ``name:variant`` or a bare name, is scored: every one is
    but a benchmark whose module has no ``score`` yet."""
    module = BENCHMARKS.get(benchmark.partition(":")[0])
    return module is None or hasattr(module, "score")


def _names(run_json: Path, record: dict[str, Any]) -> tuple[str, str, str]:
    """The run folder's benchmark (and variant, if any) and method, and the model of
    its ``record``'s last invocation, then, for a run that retrieves, its K and
    embedder, with the embedder's base URL if it has one, its effort if it has one,
    its summary rounds if it has them, and its repeat if it is one."""
    model = record["invocations"][-1]["endpoint"]["model"]
    identity = record["identity"]
    if identity.get("rag_k") is not None:
        embedder = identity["embedder"]
        if identity.get("embedder_base_url"):
            embedder += f" at {identity['embedder_base_url']}"
        model += f" (K={identity['rag_k']}, {embedder})"
    if identity.get("effort") is not None:
        model += f" (effort {identity['effort']})"
    rounds = identity.get("summary_rounds")
    if rounds is not None:
        noun = "summary round" if rounds == 1 else "summary rounds"
        model += f" ({rounds} {noun})"
    if identity.get("repeat") is not None:
        model += f" (repeat {identity['repeat']})"
    return run_json.parents[2].name, run_json.parents[1].name, model


def _tasks(run_dir: Path) -> list[dict[str, Any]]:
    """Each task folder's ``answer`` and ``verdict`` (``None`` if not judged)."""
    tasks = []
    for path in sorted(run_dir.glob("*/answer.json")):
        verdict = path.parent / "verdict.json"
        tasks.append(
            {
                "answer": run.read_json(path),
                "verdict": run.read_json(verdict) if verdict.exists() else None,
            }
        )
    return tasks


def _over_seeds(rows: list[tuple[Any, ...]], keys: int) -> list[tuple[Any, ...]]:
    """For ``rows`` of runs that differ only in seed, each a run's names and seed, then
    ``keys`` cells saying what the row is of, a metric say, then its values: a row for
    each such key that two or more seeded runs have, of the mean and range of each of
    its fractions over those runs."""
    seeded = collections.defaultdict(list)
    for row in rows:
        if row[SEED_COLUMN] is not None:
            seeded[row[NAME_COLUMNS : NAME_COLUMNS + keys]].append(row)
    return [
        (
            *same[0][:SEED_COLUMN],
            f"mean of {len(same)} seeds",
            *key,
            *map(_spread, zip(*(row[NAME_COLUMNS + keys :] for row in same))),
        )
        for key, same in seeded.items()
        if len(same) > 1
    ]


def _spread(cells: Sequence[Any]) -> str:
    """The mean of ``cells``, fractions, as a percent, then their lowest and highest
    in brackets; no value unless every cell is a fraction."""
    if not all(isinstance(cell, float) for cell in cells):
        return NO_VALUE
    mean, low, high = (
        100 * f for f in (statistics.mean(cells), min(cells), max(cells))
    )
    return f"{mean:.1f}% ({low:.1f}–{high:.1f}%)"


def _summary(tasks: list[dict[str, Any]], scored: bool) -> tuple[Any, ...]:
    """The summary's cells but the names; no accuracy for a run that is not ``scored``,
    rather than 0."""
    answers = [task["answer"] for task in tasks]
    failed = sum(answer["error"] is not None for answer in answers)
    truncated = sum(
        bool((answer.get("truncation") or {}).get("truncated")) for answer in answers
    )
    judged, all_accuracy, judged_accuracy = _accuracy(tasks)[1:]
    usages = [usage for answer in answers for usage in answer["usage"].values()]
    prompt, completion = (
        sum((usage["tokens"] or {}).get(kind, 0) for usage in usages)
        for kind in ("prompt", "completion")
    )
    costs = [usage["usd"] for usage in usages]
    seconds = [answer["seconds"] for answer in answers]
    return (
        len(tasks),
        len(tasks) - failed,
        failed,
        truncated,
        judged,
        all_accuracy if scored else None,
        judged_accuracy,
        prompt,
        completion,
        NO_VALUE if None in costs else f"{sum(costs):.4f}",
        f"{statistics.median(seconds):.1f}" if seconds else NO_VALUE,
    )


def _metrics(tasks: list[dict[str, Any]]) -> list[str]:
    """The name of each metric in the verdicts, in the order first met."""
    verdicts = [task["verdict"] for task in tasks if task["verdict"]]
    return list(dict.fromkeys(m for v in verdicts for m in v.get("metrics", {})))


def _accuracy(
    tasks: list[dict[str, Any]], metric: str | None = None
) -> tuple[int, int, float | None, float | None]:
    """Tasks attempted and judged, and the accuracy, a fraction, over each of the
    verdicts' ``metric``, or with none, their score; a verdict without ``metric`` is
    unjudged for it."""
    verdicts = [task["verdict"] for task in tasks if task["verdict"]]
    if metric is None:
        scores = [v["score"] for v in verdicts]
    else:
        scores = [
            v["metrics"][metric] for v in verdicts if metric in v.get("metrics", {})
        ]
    return (
        len(tasks),
        len(scores),
        _fraction(sum(scores), len(tasks)),
        _fraction(sum(scores), len(scores)),
    )


def _run_metrics(benchmark: str, tasks: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """Each run-level metric of ``benchmark``, ``name:variant`` or a bare name: its
    name, the tasks attempted and judged, and its value, a fraction, over every
    attempted task and over the judged ones; none for a benchmark without
    ``aggregate``."""
    aggregate = getattr(BENCHMARKS.get(benchmark.partition(":")[0]), "aggregate", None)
    if aggregate is None or not tasks:
        return []
    judged = [task for task in tasks if task["verdict"]]
    over_judged = aggregate(judged) if judged else {}
    return [
        (
            name,
            len(tasks),
            len(judged),
            float(value),
            float(over_judged[name]) if name in over_judged else None,
        )
        for name, value in aggregate(tasks).items()
    ]


def _fraction(part: float, whole: int) -> float | None:
    return part / whole if whole else None


def _table(header: Sequence[str], rows: list[Sequence[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(
        "| " + " | ".join(_cell(cell).replace("|", r"\|") for cell in line) + " |"
        for line in lines
    )


def _cell(value: Any) -> str:
    """``value`` as a table shows it: a float, a fraction, as a percent, and ``None``
    as no value."""
    if value is None:
        return NO_VALUE
    if isinstance(value, float):
        return f"{100 * value:.1f}%"
    return str(value)


if __name__ == "__main__":
    main()
