"""Ask follow-up questions of a task r3trace answered in a benchmark run, with
``r3trace.ask``: each reruns only reasoning over what the run built (its relevance
snippets, schema and parse), so a follow-up can only use the evidence the run kept for
its own question.

The task's folder is the one ``demo_evals.run`` gives it for the same benchmark, model,
seed and summary rounds, ``runs/<benchmark>/r3trace/<model folder>/<task id>/`` (the
summary rounds only name the folder: an ask runs no relevance round), and the run asked
over is the newest of the r3trace runs there that r3trace counts as finished, those it
refuses to resume. The questions are asked in order, one at a time, with the params the
r3trace method sends: with a seed or ``max_tokens``, r3trace's default config's params
and those; without either, the run's own. An ask that fails is recorded with its error
and the next is asked. Each is saved, as it finishes, in the task folder's
``asks-<UTC time>.json``, and the answers are written out at the end.

    uv run python -m demo_evals.ask --benchmark running-example-2 --task promise-pay \
        --model hosted_vllm/<model> --base-url http://localhost:<port>/v1 "<question>"
"""

import argparse
import datetime
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import dotenv
import r3trace
import structlog
from r3trace.masking import one_line
from r3trace.pipeline import RunFinished, resumable_folder

from demo_evals import run
from demo_evals.core import Endpoint
from demo_evals.methods.r3trace.r3trace import (
    answer_provenance,
    endpoint_params,
    started,
)

log = structlog.get_logger()

METHOD = "r3trace"
ASKS_TIME = "%Y%m%dT%H%M%S"


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    dotenv.load_dotenv(run.DOTENV)
    endpoint = Endpoint(
        args.model,
        args.base_url,
        run.api_key_of(args.api_key_env),
        args.seed,
        args.max_tokens,
    )
    run_dir = run.run_folder(
        args.runs_dir,
        args.benchmark,
        METHOD,
        args.model,
        args.seed,
        summary_rounds=args.summary_rounds,
    )
    task_dir = run.task_folder(run_dir, args.task)
    if not task_dir.is_dir():
        raise SystemExit(
            f"no task folder {task_dir}: run {args.task} with r3trace first, with the "
            "same --model, --seed and --summary-rounds"
        )
    asked = finished_run(task_dir)
    if asked is None:
        raise SystemExit(
            f"no finished r3trace run in {task_dir}: ask needs one, a <UTC time>_<hex>/ "
            "folder whose run finished (git keeps none)"
        )
    stamp = datetime.datetime.now(datetime.UTC).strftime(ASKS_TIME)
    path = task_dir / f"asks-{stamp}.json"
    if path.exists():
        raise SystemExit(f"{path} exists already: ask again in a second")
    manifest = run.read_json(asked / "manifest.json")
    record = {"run_dir": str(asked), "run_question": manifest["task"], "asks": []}
    params = endpoint_params(endpoint)
    for number, question in enumerate(args.questions, start=1):
        record["asks"].append(ask(asked, number, question, endpoint, params))
        run.write_json(path, record)
    log.info("asks_written", path=str(path))
    for answered in record["asks"]:
        reply = answered["answer"] or f"(failed: {answered['error']})"
        sys.stdout.write(f"{answered['ask']}. {answered['question']}\n\n{reply}\n\n")
    sys.stdout.write(f"{path}\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m demo_evals.ask")
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=run.benchmark_choices(),
        help="the benchmark the task was run on, as run names it",
    )
    parser.add_argument("--task", required=True, help="the task's id")
    parser.add_argument(
        "--model", required=True, help="the litellm model string the run used"
    )
    parser.add_argument("--base-url")
    parser.add_argument(
        "--api-key-env", help="the environment variable holding the API key, if any"
    )
    parser.add_argument(
        "--seed", type=int, help="the run's seed, if it had one; sent as seed"
    )
    parser.add_argument(
        "--summary-rounds",
        type=run.positive,
        help="the run's summary rounds, if it named them; only to find its folder",
    )
    parser.add_argument(
        "--max-tokens", type=run.positive, help="sent as max_tokens on each ask"
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "questions", nargs="+", metavar="question", help="asked in order, one at a time"
    )
    return parser


def finished_run(task_dir: Path) -> Path | None:
    """The newest r3trace run folder in ``task_dir``, by when it started, of those r3trace
    counts as finished; ``None`` if none is."""
    manifests = {
        path.parent: run.read_json(path) for path in task_dir.glob("*/manifest.json")
    }
    finished = [run_dir for run_dir in manifests if _finished(run_dir)]
    if not finished:
        return None
    return max(finished, key=lambda run_dir: started(run_dir, manifests[run_dir]))


def _finished(run_dir: Path) -> bool:
    """Whether r3trace counts the run in ``run_dir`` as finished: it refuses to resume it
    as one."""
    try:
        resumable_folder(run_dir)
    except RunFinished:
        return True
    except (FileNotFoundError, ValueError) as refusal:
        log.info("r3trace_run_unfinished", run_dir=str(run_dir), why=one_line(refusal))
    return False


def ask(
    run_dir: Path,
    number: int,
    question: str,
    endpoint: Endpoint,
    params: dict[str, Any] | None,
) -> dict[str, Any]:
    """The record of asking ``question``, ask number ``number``, over the run in
    ``run_dir`` with ``endpoint``'s model and ``params``: its answer, its quotes and
    trails as the r3trace method keeps them (:func:`answer_provenance`) and its claims as
    r3trace gives them, or its error, the ask's folder and how long it took."""
    log.info("ask_started", ask=number, question=question)
    events: list[dict[str, Any]] = []
    record = {
        "ask": number,
        "question": question,
        "answer": "",
        "quotes": [],
        "claims": [],
        "relevant_trail": None,
        "evidence_trail": None,
        "ask_dir": None,
        "seconds": None,
        "error": None,
    }
    start = time.monotonic()
    try:
        result = r3trace.ask(
            run_dir,
            question,
            model=endpoint.model,
            params=params,
            api_base=endpoint.base_url,
            api_key=endpoint.api_key,
            on_event=events.append,
        )
    except Exception as error:  # noqa: BLE001
        record["error"] = one_line(error)
        log.warning("ask_failed", ask=number, error=record["error"])
    else:
        record["answer"] = result.answer
        record |= answer_provenance(result.provenance)
        record["claims"] = result.provenance["claims"]
        log.info("ask_answered", ask=number)
    record["seconds"] = time.monotonic() - start
    began = [event["ask_dir"] for event in events if event["type"] == "ask_started"]
    record["ask_dir"] = began[0] if began else None
    return record


if __name__ == "__main__":
    main()
