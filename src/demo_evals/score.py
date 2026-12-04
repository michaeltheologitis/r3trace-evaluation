"""Judge the answers of one model run folder that ``demo_evals.run`` wrote, each into
its task folder's ``verdict.json``, the judge's call recorded in ``judge/``. A task
judged already is skipped, unless its benchmark defines ``rescore`` and ``METRICS`` and
its verdict lacks one of those metrics: then ``rescore`` adds them from the saved answer
and the verdict's ``ans``, keeping the metrics it saved, the judge not asked again; a
verdict that cannot be read or has no ``ans`` is skipped with a warning. A failed
answer is never judged; a judging error leaves no verdict, so the next run judges the
task again. An answer is judged on its ``answer_parsed`` when it has one, else on its
``text``; a reply its benchmark parses but that has no ``answer_parsed``, its parse
failed, is not judged until ``run`` parses it. A benchmark whose module has no
``score`` is not scored yet, and is refused.

    uv run python -m demo_evals.score runs/multihop-rag-nall/r3trace/<model> --workers 16
"""

import argparse
import collections
import dataclasses
import functools
import threading
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import dotenv
import structlog
from r3trace.masking import one_line
from r3trace.runs import StageRun, TaskLogger

from demo_evals import judge, run
from demo_evals.benchmarks import BENCHMARKS, benchmark_tasks
from demo_evals.core import Task, Verdict

log = structlog.get_logger()

DEFAULT_WORKERS = 16
STAGE = "judge"


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    dotenv.load_dotenv(run.DOTENV)
    invocation = run.read_run(args.run_dir / "run.json")["invocations"][-1]
    benchmark_name = invocation["arguments"]["benchmark"]
    benchmark = BENCHMARKS[benchmark_name.partition(":")[0]]
    if not hasattr(benchmark, "score"):
        raise SystemExit(f"{benchmark_name} is not scored yet: it defines no score")
    outcomes: collections.Counter[str] = collections.Counter()
    try:
        folders, saved = _unjudged(args.run_dir, benchmark, outcomes)
        if not folders:
            return
        tasks = _tasks_of(benchmark_tasks(benchmark_name), folders)
        judge_one = functools.partial(
            _judge, folders=folders, saved=saved, benchmark=benchmark
        )
        run.count_in_parallel(tasks, judge_one, args.workers, outcomes)
    finally:
        log.info(
            "score_finished",
            judged=outcomes["judged"],
            filled=outcomes["filled"],
            skipped=outcomes["skipped"],
            failed_to_judge=outcomes["failed"],
            unanswered=outcomes["unanswered"],
            unparsed=outcomes["unparsed"],
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m demo_evals.score")
    parser.add_argument(
        "run_dir", type=Path, help="a model run folder, the one holding run.json"
    )
    parser.add_argument(
        "--workers",
        type=run.positive,
        default=DEFAULT_WORKERS,
        help="answers judged at once",
    )
    return parser


def _unjudged(
    run_dir: Path, benchmark: ModuleType, outcomes: collections.Counter[str]
) -> tuple[dict[str, Path], dict[str, dict[str, Any]]]:
    """The folder of each task answered without an error, parsed if ``benchmark``
    parses it, and not judged yet or with metrics to fill in, by task id, and the saved
    verdict of each with metrics to fill in; counts the others as ``skipped`` (judged
    already), ``unanswered``, ``unparsed``, or ``failed`` (an answer that could not be
    read)."""
    folders, saved = {}, {}
    for path in sorted(run_dir.glob("*/answer.json")):
        try:
            answer = run.read_json(path)
            task_id, error = answer["task_id"], answer["error"]
        except (OSError, ValueError, KeyError) as failure:
            log.warning("answer_unreadable", path=str(path), error=one_line(failure))
            outcomes["failed"] += 1
            continue
        verdict = path.parent / "verdict.json"
        to_fill = None
        if error is not None:
            outcomes["unanswered"] += 1
        elif verdict.exists() and (to_fill := _to_fill(verdict, benchmark)) is None:
            outcomes["skipped"] += 1
        elif run.unparsed(answer, benchmark):
            outcomes["unparsed"] += 1
        else:
            folders[task_id] = path.parent
            if to_fill is not None:
                saved[task_id] = to_fill
    return folders, saved


def _to_fill(verdict: Path, benchmark: ModuleType) -> dict[str, Any] | None:
    """``verdict``, a task's ``verdict.json``, as saved if it lacks one of
    ``benchmark``'s ``METRICS`` for its ``rescore`` to fill in, else ``None``: always
    for a benchmark without both, and, with a warning, for a verdict that cannot be read
    or whose ``metrics`` has no ``ans``."""
    if not (hasattr(benchmark, "rescore") and hasattr(benchmark, "METRICS")):
        return None
    try:
        saved = run.read_json(verdict)
    except (OSError, ValueError) as failure:
        log.warning("verdict_unreadable", path=str(verdict), error=one_line(failure))
        return None
    metrics = saved.get("metrics") if isinstance(saved, dict) else None
    if not isinstance(metrics, dict) or "ans" not in metrics:
        log.warning(
            "verdict_unreadable", path=str(verdict), error="no metrics with ans"
        )
        return None
    return None if set(benchmark.METRICS) <= metrics.keys() else saved


def _tasks_of(tasks: Iterable[Task], folders: dict[str, Path]) -> Iterator[Task]:
    """Each of ``tasks`` with a folder in ``folders``, stopping once all are found."""
    missing = set(folders)
    for task in tasks:
        if not missing:
            return
        if task.id in missing:
            missing.discard(task.id)
            yield task
    if missing:
        log.warning("tasks_not_in_benchmark", tasks=sorted(missing))


def _judge(
    task: Task,
    cancel: threading.Event,
    folders: dict[str, Path],
    saved: dict[str, dict[str, Any]],
    benchmark: ModuleType,
) -> tuple[str]:
    """Writes ``task``'s ``verdict.json`` in its folder; returns ``judged``, ``filled``
    for a verdict in ``saved`` whose missing metrics were filled in, or ``failed`` when
    the benchmark raised or the folder could not be read or written. ``cancel`` is not
    passed on: a judge call is short, so one under way finishes."""
    folder = folders[task.id]
    to_fill = saved.get(task.id)
    try:
        verdict = _verdict(task, folder, benchmark, to_fill)
        run.write_json(folder / "verdict.json", dataclasses.asdict(verdict))
    except Exception as error:  # noqa: BLE001
        log.warning("judge_failed", task=task.id, error=one_line(error))
        return ("failed",)
    if to_fill is None:
        log.info("task_judged", task=task.id, score=verdict.score)
        return ("judged",)
    log.info("task_filled", task=task.id, score=verdict.score)
    return ("filled",)


def _verdict(
    task: Task, folder: Path, benchmark: ModuleType, saved: dict[str, Any] | None
) -> Verdict:
    """The benchmark's verdict on ``folder``'s answer: with ``saved``, the verdict it
    has, ``rescore``'s, the judge not asked; else ``score``'s, the judge's call
    recorded in ``folder/judge/`` whether or not it succeeds."""
    answer = run.read_json(folder / "answer.json")
    quotes = answer.get("quotes", [])
    text = answer.get(run.PARSED, answer["text"])
    if saved is not None:
        return benchmark.rescore(task, text, quotes, saved)
    logger = TaskLogger(folder.name, task_id=task.id, root=folder.parent)
    stage = StageRun(stage=STAGE, task_logger=logger, model=judge.model())
    try:
        return benchmark.score(task, text, quotes=quotes, run=stage)
    finally:
        stage.flush()


if __name__ == "__main__":
    main()
