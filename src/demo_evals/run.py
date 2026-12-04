"""Answer a benchmark's tasks with one method, one folder per task, resuming where an
earlier run of the same identity stopped: a task answered is skipped, a task that
failed is tried again.

A run's identity is its benchmark, variant, method, model and seed, not where the
model is served. Its folder's ``run.json`` holds the identity, written when the folder
is made, and the record of each invocation, base URL included; an invocation of
another identity is refused there. A ``--seed``, when given, is sent on every model
call the method makes, and names the run's folder, the model's then ``_seed-<seed>``,
so that each seed is a run of its own; a seed for a model whose provider takes none,
as litellm says, is refused before any task is answered. A ``--max-tokens``, when
given, is sent on every model call the method makes too, but is not part of the run's
identity: a run resumes in its folder with or without it.

A method that retrieves (its module sets ``RETRIEVES``), llm-rag, needs ``--rag-k``, the
chunks it retrieves, and ``--embedder``, the embedding model: both, and the embedder's
base URL when one is given, are part of the run's identity and name its folder, the
model's then ``_k-<K>_embedder-<embedder>`` (then the seed's), the embedder's name with
a short hash of its base URL (its module's ``embedder_name``), so that each K, embedder
and embedder's server is a run of its own. It is given them, the embedder's key and the
variable holding it, and the runs folder, where its embeddings are cached; any other
method is refused them. A method whose module names its ``BENCHMARKS`` is refused any
other benchmark, and one whose module names a benchmark's ``VARIANTS``, those whose data
is the whole corpus it retrieves from, any other variant of it (llm-rag runs only on
``multihop-rag:nall``), before any task is answered.

A method whose module sets ``CACHES``, dr-tulu, is given the runs folder, where it
caches its search index.

A method whose module names its ``EFFORTS``, claude-code, takes ``--effort``, one of
them: it is given it, and when it is given one it is part of the run's identity and
names its folder, the model's then ``_effort-<level>`` (then the seed's), so that each
effort is a run of its own; without it, the method is given ``None`` and the run's
folder and identity are those of a run from before efforts. Any other method is refused
it before any task is answered.

A method whose module sets ``TAKES_SUMMARY_ROUNDS``, r3trace, takes ``--summary-rounds``,
1 or more: it is given it as ``summary_rounds``, and when it is given one it is part of
the run's identity and names its folder, the model's then ``_rounds-<N>`` (after the
effort's, then the seed's), so that each number of rounds, the config's own included, is
a run of its own; without it, the method is given ``None`` and the run's folder and
identity are those of a run from before summary rounds. Any other method is refused it
before any task is answered.

``--repeat N`` (2 or more) runs a setting again as a run of its own: it is part of the
run's identity and names its folder, the model's then ``_repeat-<N>`` (after the effort's,
the summary rounds' and the seed's), and nothing of it is sent to the method. The
setting's first run is the one without it, so ``--repeat 1`` is refused. It is for
repeating a method that takes no seed, such as claude-code.

For a benchmark whose module defines ``parse(task, reply, run)``, each reply, once the
method gives it, is parsed into the form the benchmark's scorer reads, saved as the
answer's ``answer_parsed`` beside its raw ``text``, the call recorded in the task
folder's ``parse/``; by the method's own ``parse(task, reply, folder, run, benchmark)``
if its module defines one, for a reply that cites a context the method built. A parse
that fails is saved as the answer's ``parse_error``, and the next run parses the reply
again without asking the method again.

Each method is told the benchmark's bare name, without its variant, so that it can
give that benchmark's tasks a form of its own. A benchmark is offered by its bare name
when it has no variants, or when its ``VARIANTS`` hold ``""``, a run without a variant
(plain MultiHop-RAG, beside its distractor counts); a variant's run goes to the folder
``<name>-<variant>``, the bare name's to ``<name>``.
"""

import argparse
import collections
import dataclasses
import datetime
import functools
import itertools
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from types import ModuleType
from typing import Any

import dotenv
import litellm
import structlog
from r3trace.masking import one_line
from r3trace.runs import StageRun, TaskLogger

from demo_evals import judge
from demo_evals.benchmarks import BENCHMARKS, benchmark_tasks
from demo_evals.config import DOTENV, REPO
from demo_evals.core import Endpoint, Task, safe_name, server_models
from demo_evals.methods import METHODS

log = structlog.get_logger()

PARSED = "answer_parsed"
PARSE_ERROR = "parse_error"
PARSE_STAGE = "parse"
SEED_SUFFIX = "_seed-"
EFFORT_SUFFIX = "_effort-"
ROUNDS_SUFFIX = "_rounds-"
REPEAT_SUFFIX = "_repeat-"
FIRST_REPEAT = 2
IDENTITY_ARGUMENTS = ("method", "model", "seed")
RETRIEVAL_IDENTITY = ("rag_k", "embedder", "embedder_base_url")
RETRIEVAL_FLAGS = ("rag_k", "embedder", "embedder_base_url", "embedder_api_key_env")
OPTIONAL_IDENTITY = (*RETRIEVAL_IDENTITY, "effort", "summary_rounds", "repeat")


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    dotenv.load_dotenv(DOTENV)
    method = METHODS[args.method]
    benchmark_name = args.benchmark.partition(":")[0]
    benchmark = BENCHMARKS[benchmark_name]
    _refuse_unconnected(args.method, method, args.benchmark)
    retrieval = _retrieval(args, method)
    options = (
        retrieval
        | _effort(args, method)
        | _summary_rounds(args, method)
        | _cache(args, method)
    )
    api_key = api_key_of(args.api_key_env)
    endpoint = Endpoint(args.model, args.base_url, api_key, args.seed, args.max_tokens)
    wanted = _wanted_ids(args.ids, benchmark_tasks(args.benchmark))
    retrieved = ""
    if retrieval:
        embedder = method.embedder_name(retrieval["embedder"])
        retrieved = f"_k-{args.rag_k}_embedder-{embedder}"
    if args.seed is not None:
        _refuse_seed_unless_taken(args.model)
    run_dir = run_folder(
        args.runs_dir,
        args.benchmark,
        args.method,
        args.model,
        args.seed,
        retrieved,
        args.effort,
        args.summary_rounds,
        args.repeat,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    _record_invocation(run_dir / "run.json", args, endpoint, method.versions())

    start = time.monotonic()
    outcomes: collections.Counter[str] = collections.Counter()
    tasks = _unfinished(
        selected(benchmark_tasks(args.benchmark), wanted, args.limit),
        run_dir,
        benchmark,
        outcomes,
    )
    work = functools.partial(
        _answer_and_parse,
        method=method,
        endpoint=endpoint,
        run_dir=run_dir,
        benchmark=benchmark,
        benchmark_name=benchmark_name,
        options=options,
    )
    count_in_parallel(tasks, work, args.workers, outcomes)
    log.info(
        "run_finished",
        answered=outcomes["answered"],
        failed=outcomes["failed"],
        retried=outcomes["retried"],
        skipped=outcomes["skipped"],
        parsed=outcomes["parsed"],
        parse_failed=outcomes["parse_failed"],
        seconds=round(time.monotonic() - start, 1),
    )


def run_folder(
    runs_dir: Path,
    benchmark: str,
    method: str,
    model: str,
    seed: int | None,
    retrieved: str = "",
    effort: str | None = None,
    summary_rounds: int | None = None,
    repeat: int | None = None,
) -> Path:
    """The folder of the run of ``method`` on ``benchmark``, ``name:variant`` or a bare
    name, with ``model`` and ``seed``: ``<runs_dir>/<name>[-<variant>]/<method>/``, then
    the model's safe name, ``retrieved`` (a run that retrieves:
    ``_k-<K>_embedder-<embedder>``), ``_effort-<effort>`` for an effort,
    ``_rounds-<summary_rounds>`` for summary rounds, ``_seed-<seed>`` for a seed and
    ``_repeat-<repeat>`` for a repeat."""
    model_folder = safe_name(model) + retrieved
    if effort is not None:
        model_folder += f"{EFFORT_SUFFIX}{effort}"
    if summary_rounds is not None:
        model_folder += f"{ROUNDS_SUFFIX}{summary_rounds}"
    if seed is not None:
        model_folder += f"{SEED_SUFFIX}{seed}"
    if repeat is not None:
        model_folder += f"{REPEAT_SUFFIX}{repeat}"
    return runs_dir / benchmark.replace(":", "-") / method / model_folder


def task_folder(run_dir: Path, task_id: str) -> Path:
    """The folder of the task ``task_id`` in the run folder ``run_dir``."""
    return run_dir / safe_name(task_id)


def benchmark_choices() -> list[str]:
    """Each benchmark a run can name: ``name:variant`` for each of its variants, or
    its bare name."""
    return [
        f"{name}:{variant}" if variant else name
        for name, benchmark in sorted(BENCHMARKS.items())
        for variant in benchmark.VARIANTS or [""]
    ]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m demo_evals.run")
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=benchmark_choices(),
        help="name:variant, or a bare name: a benchmark without variants, or one "
        'whose VARIANTS hold "" (plain multihop-rag)',
    )
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument(
        "--model",
        required=True,
        help="a litellm model string; for claude-code, a Claude Code model name",
    )
    parser.add_argument("--base-url")
    parser.add_argument(
        "--api-key-env", help="the environment variable holding the API key, if any"
    )
    parser.add_argument("--limit", type=positive, help="answer only the first N tasks")
    parser.add_argument("--ids", type=Path, help="a file of task ids, one per line")
    parser.add_argument(
        "--workers", type=positive, default=1, help="tasks answered at once"
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--seed",
        type=int,
        help="sent as seed on every model call the method makes; a run of its own",
    )
    parser.add_argument(
        "--max-tokens",
        type=positive,
        help="sent as max_tokens on every model call the method makes",
    )
    parser.add_argument(
        "--effort",
        choices=efforts(),
        help="claude-code: passed to claude as --effort; a run of its own",
    )
    parser.add_argument(
        "--summary-rounds",
        type=positive,
        help="r3trace: its summary rounds, instead of its config's; a run of its own",
    )
    parser.add_argument(
        "--repeat",
        type=repeat_number,
        help="the setting run again, 2 or more; a run of its own, nothing sent",
    )
    parser.add_argument(
        "--rag-k", type=positive, help="llm-rag: the chunks retrieved; a run of its own"
    )
    parser.add_argument(
        "--embedder", help="llm-rag: a litellm embedding model; a run of its own"
    )
    parser.add_argument("--embedder-base-url", help="llm-rag: the embedder's server")
    parser.add_argument(
        "--embedder-api-key-env",
        help="llm-rag: the environment variable holding the embedder's key, if any",
    )
    return parser


def efforts() -> list[str]:
    """Each effort a method takes, in the order its module's ``EFFORTS`` name them."""
    taken = (getattr(method, "EFFORTS", ()) for method in METHODS.values())
    return list(dict.fromkeys(itertools.chain.from_iterable(taken)))


def repeat_number(text: str) -> int:
    number = int(text)
    if number < FIRST_REPEAT:
        raise argparse.ArgumentTypeError(
            f"{text}: a setting's first run is the one without --repeat; "
            f"repeats start at {FIRST_REPEAT}"
        )
    return number


def positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return number


def _wanted_ids(ids_file: Path | None, tasks: Iterable[Task]) -> set[str] | None:
    """The ids listed in ``ids_file``, each checked to be one of ``tasks``."""
    if ids_file is None:
        return None
    lines = ids_file.read_text(encoding="utf-8").splitlines()
    wanted = {line.strip() for line in lines} - {""}
    unknown = wanted - {task.id for task in tasks}
    if unknown:
        raise SystemExit(f"task ids not in the benchmark: {sorted(unknown)}")
    return wanted


def selected(
    tasks: Iterable[Task], wanted: set[str] | None, limit: int | None
) -> Iterator[Task]:
    if wanted is not None:
        tasks = (task for task in tasks if task.id in wanted)
    return itertools.islice(tasks, limit)


def api_key_of(variable: str | None, flag: str = "--api-key-env") -> str | None:
    """The value of the environment variable ``variable``, ``None`` for none;
    refused, naming ``flag``, when it is not set."""
    if variable is None:
        return None
    if not os.environ.get(variable):
        raise SystemExit(f"{flag}: {variable} is not set")
    return os.environ[variable]


def _refuse_unconnected(name: str, method: ModuleType, benchmark: str) -> None:
    """Refuses ``benchmark``, ``name:variant`` or a bare name, for a method whose module
    names its ``BENCHMARKS`` and not this one's name, or names this one's ``VARIANTS``,
    those whose data is the whole corpus it retrieves from, and not this variant."""
    bare, _, variant = benchmark.partition(":")
    connected = getattr(method, "BENCHMARKS", None)
    if connected is not None and bare not in connected:
        only = f"only to {', '.join(connected)}" if connected else "to no benchmark yet"
        raise SystemExit(f"{name} is connected {only}, not {bare}")
    variants = getattr(method, "VARIANTS", {}).get(bare)
    if variants is not None and variant not in variants:
        only = ", ".join(f"{bare}:{v}" if v else bare for v in variants)
        raise SystemExit(
            f"{name} runs only on {only}, not {benchmark}: it retrieves from the whole "
            f"corpus, every article, which is {only}'s data"
        )


def _retrieval(args: argparse.Namespace, method: ModuleType) -> dict[str, Any]:
    """What a method that retrieves is given: K, the embedder's endpoint, the variable
    of its key and the runs folder. ``{}`` for any other method, which is refused the
    retrieval flags; one that retrieves is refused without ``--rag-k`` or
    ``--embedder``."""
    if not getattr(method, "RETRIEVES", False):
        given = [name for name in RETRIEVAL_FLAGS if getattr(args, name) is not None]
        if given:
            flags = ", ".join(f"--{name.replace('_', '-')}" for name in given)
            raise SystemExit(f"{flags}: only for a method that retrieves (llm-rag)")
        return {}
    for flag in ("rag_k", "embedder"):
        if getattr(args, flag) is None:
            raise SystemExit(f"--{flag.replace('_', '-')}: {args.method} needs it")
    key = api_key_of(args.embedder_api_key_env, "--embedder-api-key-env")
    return {
        "rag_k": args.rag_k,
        "embedder": Endpoint(args.embedder, args.embedder_base_url, key),
        "embedder_api_key_env": args.embedder_api_key_env,
        "runs_dir": args.runs_dir,
    }


def _effort(args: argparse.Namespace, method: ModuleType) -> dict[str, Any]:
    """What a method whose module names its ``EFFORTS`` is given: ``--effort``, ``None``
    without it. ``{}`` for any other method, which is refused it."""
    if hasattr(method, "EFFORTS"):
        return {"effort": args.effort}
    if args.effort is not None:
        takers = [
            name for name, module in METHODS.items() if hasattr(module, "EFFORTS")
        ]
        raise SystemExit(f"--effort: only for {', '.join(takers)}, not {args.method}")
    return {}


def _summary_rounds(args: argparse.Namespace, method: ModuleType) -> dict[str, Any]:
    """What a method whose module sets ``TAKES_SUMMARY_ROUNDS`` is given:
    ``--summary-rounds``, ``None`` without it. ``{}`` for any other method, which is
    refused it."""
    if getattr(method, "TAKES_SUMMARY_ROUNDS", False):
        return {"summary_rounds": args.summary_rounds}
    if args.summary_rounds is not None:
        takers = [
            name
            for name, module in METHODS.items()
            if getattr(module, "TAKES_SUMMARY_ROUNDS", False)
        ]
        raise SystemExit(
            f"--summary-rounds: only for {', '.join(takers)}, not {args.method}"
        )
    return {}


def _cache(args: argparse.Namespace, method: ModuleType) -> dict[str, Any]:
    """What a method that caches in the runs folder (its module sets ``CACHES``),
    dr-tulu, is given: the runs folder. ``{}`` for any other method."""
    return {"runs_dir": args.runs_dir} if getattr(method, "CACHES", False) else {}


def _refuse_seed_unless_taken(model: str) -> None:
    """Refuses a ``--seed`` for ``model`` unless litellm says its provider takes one,
    so that a run whose every call would fail never starts. litellm gives no list for
    a provider it does not know, which is refused too."""
    if "seed" not in (litellm.get_supported_openai_params(model=model) or []):
        raise SystemExit(
            f"--seed: litellm knows no provider of {model} that takes a seed; "
            "run it without --seed"
        )


def count_in_parallel[Item](
    items: Iterable[Item],
    work: Callable[[Item, threading.Event], Iterable[str]],
    workers: int,
    outcomes: collections.Counter[str],
) -> None:
    """Calls ``work(item, cancel)`` on each of ``items``, ``workers`` at a time, taking
    the next item only once a call finishes, and counts in ``outcomes`` the names each
    call returns. An interrupt sets ``cancel`` and waits for the calls under way."""
    cancel = threading.Event()
    in_flight: set[Future[Iterable[str]]] = set()
    pool = ThreadPoolExecutor(workers)
    try:
        for item in items:
            in_flight = _settle(in_flight, workers - 1, outcomes)
            in_flight.add(pool.submit(work, item, cancel))
        _settle(in_flight, 0, outcomes)
    except BaseException:
        cancel.set()
        raise
    finally:
        pool.shutdown()


def _settle(
    in_flight: set[Future[Iterable[str]]],
    most: int,
    outcomes: collections.Counter[str],
) -> set[Future[Iterable[str]]]:
    """Waits until at most ``most`` of ``in_flight`` are still running, counting the
    outcomes of the others; returns those still running."""
    while len(in_flight) > most:
        done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
        for future in done:
            outcomes.update(future.result())
    return in_flight


def unparsed(answer: dict[str, Any], benchmark: ModuleType) -> bool:
    """Whether ``answer``, a task folder's ``answer.json``, is a reply ``benchmark``
    parses, one without an error and with text, that has no ``answer_parsed`` yet."""
    return (
        hasattr(benchmark, "parse")
        and answer["error"] is None
        and bool(answer["text"])
        and PARSED not in answer
    )


def _answered(path: Path) -> bool:
    return path.exists() and read_json(path)["error"] is None


def _unfinished(
    tasks: Iterable[Task],
    run_dir: Path,
    benchmark: ModuleType,
    outcomes: collections.Counter[str],
) -> Iterator[Task]:
    """Each of ``tasks`` without an answer that succeeded or with a reply still to
    parse, counting the others as ``skipped``."""
    for task in tasks:
        path = task_folder(run_dir, task.id) / "answer.json"
        if not _answered(path) or unparsed(read_json(path), benchmark):
            yield task
            continue
        log.info("task_skipped", task=task.id)
        outcomes["skipped"] += 1


def _answer_and_parse(
    task: Task,
    cancel: threading.Event,
    method: ModuleType,
    endpoint: Endpoint,
    run_dir: Path,
    benchmark: ModuleType,
    benchmark_name: str,
    options: dict[str, Any],
) -> tuple[str, ...]:
    """``task``'s outcomes: :func:`_answer`'s, unless it was answered already, then
    ``parsed`` or ``parse_failed`` if its reply is one ``benchmark`` parses."""
    folder = task_folder(run_dir, task.id)
    path = folder / "answer.json"
    outcomes = ()
    if not _answered(path):
        outcomes = _answer(
            task, cancel, method, endpoint, folder, benchmark_name, options
        )
    answer = read_json(path)
    if not unparsed(answer, benchmark):
        return outcomes
    answer.pop(PARSE_ERROR, None)
    answer |= _parse(task, answer["text"], folder, benchmark, method, benchmark_name)
    write_json(path, answer)
    return (*outcomes, "parse_failed" if PARSE_ERROR in answer else "parsed")


def _parse(
    task: Task,
    reply: str,
    folder: Path,
    benchmark: ModuleType,
    method: ModuleType,
    benchmark_name: str,
) -> dict[str, str]:
    """``benchmark``'s parse of ``reply``, or ``method``'s if its module defines one,
    told ``benchmark_name`` and given ``folder``, as ``{"answer_parsed": ...}``, or
    its error as ``{"parse_error": ...}`` when it raised; the call recorded in
    ``folder/parse/`` either way."""
    logger = TaskLogger(folder.name, task_id=task.id, root=folder.parent)
    stage = StageRun(stage=PARSE_STAGE, task_logger=logger, model=judge.model())
    try:
        if hasattr(method, "parse"):
            parsed = method.parse(
                task, reply, folder, run=stage, benchmark=benchmark_name
            )
            return {PARSED: parsed}
        return {PARSED: benchmark.parse(task, reply, run=stage)}
    except Exception as error:  # noqa: BLE001
        log.warning("parse_failed", task=task.id, error=one_line(error))
        return {PARSE_ERROR: one_line(error)}
    finally:
        stage.flush()


def _answer(
    task: Task,
    cancel: threading.Event,
    method: ModuleType,
    endpoint: Endpoint,
    folder: Path,
    benchmark_name: str,
    options: dict[str, Any],
) -> tuple[str, ...]:
    """``task``'s outcome, ``answered`` or ``failed``, and ``retried`` if it had failed
    before; its answer, by ``method`` told ``benchmark_name`` and given ``options``
    (:func:`_retrieval`'s, :func:`_effort`'s, :func:`_summary_rounds`' and
    :func:`_cache`'s), saved in ``folder/answer.json``."""
    path = folder / "answer.json"
    retried = ("retried",) if path.exists() else ()
    folder.mkdir(exist_ok=True)
    log.info("task_started", task=task.id, retry=bool(retried))
    start = time.monotonic()
    answer = method.answer(
        task, endpoint, folder, cancel=cancel, benchmark=benchmark_name, **options
    )
    seconds = time.monotonic() - start
    record = {
        "task_id": task.id,
        "metadata": task.metadata,
        "seconds": seconds,
        **dataclasses.asdict(answer),
    }
    write_json(path, record)
    if answer.error:
        log.warning(
            "task_failed", task=task.id, seconds=round(seconds, 1), error=answer.error
        )
        return ("failed", *retried)
    log.info("task_answered", task=task.id, seconds=round(seconds, 1))
    return ("answered", *retried)


def _record_invocation(
    path: Path,
    args: argparse.Namespace,
    endpoint: Endpoint,
    versions: dict[str, Any],
) -> None:
    """Appends this invocation to the run's ``run.json``, so a resumed run keeps the
    record of each start; a new run's file starts with its identity, and an
    invocation whose identity is not the file's is refused. ``versions`` are the
    method's."""
    this_run = identity(vars(args))
    record = {"identity": this_run, "invocations": []}
    if path.exists():
        record = read_run(path)
    if record["identity"] != this_run:
        raise SystemExit(
            f"refusing to resume {path.parent}: it is the run {record['identity']}, "
            f"not {this_run}"
        )
    record["invocations"].append(
        {
            "started": datetime.datetime.now(datetime.UTC).isoformat(),
            "arguments": vars(args),
            "endpoint": {"model": endpoint.model, "base_url": endpoint.base_url},
            "server_models": server_models(endpoint),
            "versions": versions,
            "repo": _repo_state(),
        }
    )
    write_json(path, record)


def identity(arguments: dict[str, Any]) -> dict[str, Any]:
    """The run's identity as ``run``'s ``arguments`` give it: the benchmark's bare
    name and its variant, ``None`` for none, and the method, model and seed,
    ``None`` for one the arguments lack, as those of an older run may; then, for a
    run that retrieves, its K, embedder and the embedder's base URL, if any, its
    effort, if it has one, its summary rounds, if it has them, and its repeat, if it is
    one."""
    name, _, variant = arguments["benchmark"].partition(":")
    given = {key: arguments.get(key) for key in IDENTITY_ARGUMENTS}
    optional = {
        key: arguments[key]
        for key in OPTIONAL_IDENTITY
        if arguments.get(key) is not None
    }
    return {"benchmark": name, "variant": variant or None, **given, **optional}


def read_run(path: Path) -> dict[str, Any]:
    """A run's ``run.json``: its ``identity`` and its ``invocations``, the oldest
    first; one from before identities, a list of invocations, has the identity of its
    first invocation's arguments."""
    record = read_json(path)
    if isinstance(record, list):
        return {"identity": identity(record[0]["arguments"]), "invocations": record}
    return record


def _repo_state() -> dict[str, Any]:
    def git(*command: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *command], cwd=REPO, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as error:
            log.warning("git_state_unreadable", error=str(error))
            return None

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    """Writes ``data`` to ``path`` whole or not at all, so a half-written file is never
    read as one."""
    partial = path.with_suffix(".partial")
    partial.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    partial.replace(path)


if __name__ == "__main__":
    main()
