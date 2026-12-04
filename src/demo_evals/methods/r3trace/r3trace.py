"""r3trace (https://github.com/michaeltheologitis/r3trace) run as it ships: its default
config, the endpoint's model and nothing else changed, but for the endpoint's seed and
``max_tokens``, those it has, added to the config's ``params``, which r3trace sends on
every model call, for the benchmark's evidence level if ``EVIDENCE_LEVELS`` has one, and
for the run's summary rounds if it names them (``TAKES_SUMMARY_ROUNDS``). It is asked
the benchmark's own question if ``QUESTIONS`` has one, a module beside this one, else
the task's prompt. A task's run that failed or was stopped is carried on with
``r3trace.resume`` when the task is tried again."""

import datetime
import importlib.metadata
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import r3trace
import structlog
from r3trace.masking import one_line
from r3trace.pipeline import read_resume

from demo_evals.core import Answer, Endpoint, Task
from demo_evals.methods.r3trace import multihop_rag

log = structlog.get_logger()

DISTRIBUTION = "r3trace"
TOKEN_KINDS = ("prompt", "completion", "total")
MAX_RESUMES = 10
RUN_FOLDER_TIME = "%Y%m%dT%H%M%SZ"
CLAIMS_RESULT = Path("claims", "result.json")
TAKES_SUMMARY_ROUNDS = True


def default_question(task: Task) -> str:
    """What r3trace is asked for a benchmark without a question of its own: the task's
    prompt."""
    return task.prompt


QUESTIONS: dict[str, Callable[[Task], str]] = {
    "multihop-rag": multihop_rag.question,
}
EVIDENCE_LEVELS: dict[str, str] = {}


def answer(
    task: Task,
    endpoint: Endpoint,
    folder: Path,
    cancel: threading.Event | None = None,
    completion: Callable[..., Any] | None = None,
    benchmark: str | None = None,
    summary_rounds: int | None = None,
) -> Answer:
    """r3trace's answer to ``task``, asked as ``benchmark``'s question in ``QUESTIONS``
    asks it, or :func:`default_question` for a benchmark without one, and run at
    ``benchmark``'s evidence level in ``EVIDENCE_LEVELS``, or the config's
    (``"sentence"``) for a benchmark without one, over ``summary_rounds`` summary
    rounds, or the config's (2) for ``None``; its run folder written under
    ``folder``, or the run there that failed or was stopped carried on
    (:func:`resumable_run`), its quotes and both its trails those of its provenance
    (:func:`answer_provenance`; no quotes at ``"document"``), its claims too
    (:func:`saved_claims`), and its usage that of every r3trace run folder there. A failed
    or cancelled run gives an empty answer with the error, no quotes, and claims and
    both trails ``None``; ``completion`` replaces ``litellm.completion``."""
    question = QUESTIONS.get(benchmark, default_question)(task)
    evidence_level = EVIDENCE_LEVELS.get(benchmark)
    params = endpoint_params(endpoint)
    try:
        config = r3trace.load_config(
            model=endpoint.model,
            summary_rounds=summary_rounds,
            evidence_level=evidence_level,
            params=params,
        )
        run_dir = resumable_run(
            folder, task.id, question, config, task.documents, completion
        )
        if run_dir is None:
            result = r3trace.run(
                question,
                task.documents,
                model=endpoint.model,
                summary_rounds=summary_rounds,
                evidence_level=evidence_level,
                params=params,
                api_base=endpoint.base_url,
                api_key=endpoint.api_key,
                logs_dir=folder,
                completion=completion,
                cancel=cancel,
            )
        else:
            log.info("r3trace_run_resumed", task=task.id, run_dir=str(run_dir))
            result = r3trace.resume(
                run_dir,
                task.documents,
                params=config.params,
                api_base=endpoint.base_url,
                api_key=endpoint.api_key,
                completion=completion,
                cancel=cancel,
            )
        text, error = result.answer, None
        provenance = answer_provenance(result.provenance)
    except Exception as failure:  # noqa: BLE001
        text, error, result, provenance = "", one_line(failure), None, {}
    claims = None if result is None else saved_claims(result)
    run_dirs = [path.parent for path in sorted(folder.glob("*/manifest.json"))]
    usage = {endpoint.model: recorded_usage(run_dirs)} if run_dirs else {}
    return Answer(text=text, usage=usage, error=error, claims=claims, **provenance)


def answer_provenance(provenance: dict[str, Any]) -> dict[str, Any]:
    """The quotes and the two trails of r3trace's ``provenance`` as an answer keeps them,
    ``{quotes, relevant_trail, evidence_trail}``: its relevant trail, the documents and
    quotes the answer cited, traced back, and its evidence trail, the part of it the
    claims cite (``from`` ``"claims"``), or all of it when no claim names a document
    (``from`` ``"trail"``), each ``{documents, quotes}`` (:func:`answer_trail`), the
    evidence trail with its ``from``; and ``quotes``, the evidence trail's, the
    passages the answer rests on."""
    evidence = provenance["evidence_trail"]
    evidence_trail = {"from": evidence["from"], **answer_trail(evidence)}
    return {
        "quotes": evidence_trail["quotes"],
        "relevant_trail": answer_trail(provenance["relevant_trail"]),
        "evidence_trail": evidence_trail,
    }


def answer_trail(trail: dict[str, Any]) -> dict[str, Any]:
    """The documents and quotes of one of r3trace's trails as an answer keeps them,
    ``{documents, quotes}``: its documents' names and its quotes
    (:func:`answer_quote`), each in the trail's order."""
    return {
        "documents": [document["name"] for document in trail["documents"]],
        "quotes": [answer_quote(quote) for quote in trail["quotes"]],
    }


def answer_quote(quote: dict[str, Any]) -> dict[str, Any]:
    """One of r3trace's quotes as an answer keeps it, ``{document, start, end, text,
    document_text}``, its document by name."""
    return {
        "document": quote["name"],
        "start": quote["start"],
        "end": quote["end"],
        "text": quote["text"],
        "document_text": quote["document_text"],
    }


def saved_claims(result: Any) -> list[dict[str, Any]] | None:
    """The claims of r3trace's answer ``result`` as an answer keeps them
    (:func:`answer_claims`): ``[]`` when its claims stage gave none (its call found
    none, there was nothing to link, or the call failed), and ``None`` when its run
    folder holds no claims result, the stage never having run (claims turned off, or a
    run started before r3trace made claims and carried on), which r3trace's own ``[]``
    doesn't tell apart; ``None`` too, logged, when its claims don't match its
    provenance, which never costs the answer."""
    if result.run_dir is None or not (Path(result.run_dir) / CLAIMS_RESULT).is_file():
        return None
    try:
        return answer_claims(result.provenance)
    except (KeyError, ValueError) as mismatch:
        log.warning(
            "r3trace_claims_unmatched", run_dir=str(result.run_dir), why=repr(mismatch)
        )
        return None


def answer_claims(provenance: dict[str, Any]) -> list[dict[str, Any]]:
    """The claims of r3trace's ``provenance`` as an answer keeps them, each ``{text,
    start, end, documents, quotes}``, its documents by name and its quotes as
    :func:`answer_quote` gives them, each found among the relevant trail's by its
    document and place; none when its claims call found none."""
    relevant = provenance["relevant_trail"]
    names = {
        document["document"]: document["name"] for document in relevant["documents"]
    }
    quotes = {
        (quote["document"], quote["start"], quote["end"]): answer_quote(quote)
        for quote in relevant["quotes"]
    }
    return [
        {
            "text": claim["text"],
            "start": claim["start"],
            "end": claim["end"],
            "documents": [names[document] for document in claim["documents"]],
            "quotes": [
                quotes[place["document"], place["start"], place["end"]]
                for place in claim["quotes"]
            ],
        }
        for claim in provenance["claims"]
    ]


def resumable_run(
    folder: Path,
    task_id: str,
    question: str,
    config: r3trace.RunConfig,
    documents: dict[str, str],
    completion: Callable[..., Any] | None,
) -> Path | None:
    """The newest r3trace run folder under ``folder``, by when it started
    (:func:`started`), if ``r3trace.resume`` can carry it on in place of the run
    ``r3trace.run`` would start asking ``question`` over ``documents`` under ``config``
    (:func:`why_not_resumable`); else ``None``, and why logged for task ``task_id``."""
    runs = {
        path.parent: json.loads(path.read_text(encoding="utf-8"))
        for path in folder.glob("*/manifest.json")
    }
    if not runs:
        return None
    run_dir = max(runs, key=lambda run: started(run, runs[run]))
    why = why_not_resumable(
        run_dir, runs[run_dir], question, config, documents, completion
    )
    if why is None:
        return run_dir
    log.warning("r3trace_run_not_resumed", task=task_id, run_dir=str(run_dir), why=why)
    return None


def started(run_dir: Path, manifest: dict[str, Any]) -> datetime.datetime:
    """When the run in ``run_dir`` started, as its manifest records it (``created``),
    or, for a manifest without that, as its folder's name, ``<UTC time>_<hex>``,
    does."""
    if "created" in manifest:
        return datetime.datetime.fromisoformat(manifest["created"])
    time = run_dir.name.partition("_")[0]
    return datetime.datetime.strptime(time, RUN_FOLDER_TIME).replace(
        tzinfo=datetime.UTC
    )


def why_not_resumable(
    run_dir: Path,
    manifest: dict[str, Any],
    question: str,
    config: r3trace.RunConfig,
    documents: dict[str, str],
    completion: Callable[..., Any] | None,
) -> str | None:
    """Why ``r3trace.resume`` won't carry on the run in ``run_dir``, whose manifest is
    ``manifest``, in place of the run ``r3trace.run`` would start asking ``question``
    over ``documents`` under ``config``, or ``None`` if it will: a run that failed or
    was stopped, asked ``question`` at ``config``'s evidence level and over its summary
    rounds with its model, resumed fewer than ``MAX_RESUMES`` times, over ``documents``
    with ``config``'s params and the prompts it read. Its manifest is checked first,
    without reading a document."""
    recorded = {
        "question": manifest.get("task"),
        "evidence level": manifest.get("config", {}).get("evidence_level"),
        "summary rounds": manifest.get("config", {}).get("summary_rounds"),
        "model": manifest.get("litellm_model"),
    }
    asked = {
        "question": question,
        "evidence level": config.evidence_level,
        "summary rounds": config.summary_rounds,
        "model": config.model,
    }
    other = [name for name in recorded if recorded[name] != asked[name]]
    if other:
        return f"its manifest records another {' and '.join(other)}, or none"
    # A run never resumed has no "resumes".
    resumes = len(manifest.get("resumes", []))
    if resumes >= MAX_RESUMES:
        return f"it was resumed {resumes} times already"
    try:
        read_resume(run_dir, documents, params=config.params, completion=completion)
    except (FileNotFoundError, ValueError) as refusal:
        return one_line(refusal)
    return None


def endpoint_params(endpoint: Endpoint) -> dict[str, Any] | None:
    """The ``params`` r3trace is given: none for an endpoint with neither a seed nor
    ``max_tokens``, so its config's stand, else its default config's with those the
    endpoint has added, since ``params`` given to r3trace replace the config's."""
    given = {"seed": endpoint.seed, "max_tokens": endpoint.max_tokens}
    added = {name: value for name, value in given.items() if value is not None}
    if not added:
        return None
    return {**r3trace.load_config().params, **added}


def recorded_usage(run_dirs: list[Path]) -> dict[str, Any]:
    """The ``tokens`` and ``usd`` of every call r3trace recorded in the stage
    ``calls.json`` files of ``run_dirs``, failed runs' included, totalled as
    ``r3trace.runs.call_totals`` totals a run: ``tokens`` is ``None`` when no call
    counted any, ``usd`` when litellm could not price one of them."""
    calls = [
        call
        for run_dir in run_dirs
        for path in sorted(run_dir.glob("**/calls.json"))
        for call in json.loads(path.read_text(encoding="utf-8"))
    ]
    counted = [call["tokens"] for call in calls if call["tokens"] is not None]
    tokens = None
    if counted:
        tokens = {kind: sum(t.get(kind, 0) for t in counted) for kind in TOKEN_KINDS}
    costs = [call["usd"] for call in calls]
    return {"tokens": tokens, "usd": None if None in costs else float(sum(costs))}


def versions() -> dict[str, Any]:
    """The installed r3trace's version and the git commit it was installed from."""
    distribution = importlib.metadata.distribution(DISTRIBUTION)
    source = json.loads(distribution.read_text("direct_url.json") or "{}")
    return {
        "r3trace": distribution.version,
        "r3trace_commit": source.get("vcs_info", {}).get("commit_id"),
    }
