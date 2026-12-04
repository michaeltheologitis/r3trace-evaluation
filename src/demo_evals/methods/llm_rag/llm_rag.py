"""The RAG baseline: LC-EBG's RAG@K, the llm baseline asked once over the top K chunks
of the whole corpus in place of the task's own documents.

A benchmark's module beside this one, in ``RETRIEVERS``, retrieves a task's chunks and
lays them out as its RAG haystack, kept in the task folder's ``rag.json``; the llm
baseline (:func:`demo_evals.methods.llm.llm.answer`) asks it as it asks the
benchmark's own tasks, the RAG haystack the task's one document, with its seed and
``max_tokens``, cut as it cuts a request too long for the window. The reply cites the
RAG haystack's lines, so :func:`parse` maps them to the task's own for the
benchmark's scorer. Connected only to the benchmarks in ``BENCHMARKS``, and of each
only to the variants its module names in ``VARIANTS``, those whose data is the whole
corpus it retrieves from (``multihop-rag:nall``); run refuses any other.

Embeddings are cached in the runs folder (``embeddings``), and a run never embeds:
``python -m demo_evals.methods.llm_rag.embed`` precomputes a benchmark's, and a task
whose vectors the cache lacks fails, naming that command.
"""

import importlib.metadata
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
from r3trace.masking import one_line

from demo_evals.core import Answer, Endpoint, Task
from demo_evals.methods.llm import llm
from demo_evals.methods.llm_rag import embeddings, multihop_rag

if TYPE_CHECKING:
    from r3trace.runs import StageRun

log = structlog.get_logger()

RETRIEVERS = {"multihop-rag": multihop_rag}
BENCHMARKS = tuple(RETRIEVERS)
VARIANTS = {name: retriever.VARIANTS for name, retriever in RETRIEVERS.items()}
RETRIEVES = True
embedder_name = embeddings.embedder_name
VERSIONED = ("litellm", "numpy", "tiktoken")


def answer(
    task: Task,
    endpoint: Endpoint,
    folder: Path,
    cancel: threading.Event | None = None,
    completion: Callable[..., Any] | None = None,
    benchmark: str | None = None,
    rag_k: int | None = None,
    embedder: Endpoint | None = None,
    embedder_api_key_env: str | None = None,
    runs_dir: Path | None = None,
) -> Answer:
    """The endpoint's model's reply to ``task`` asked over its top ``rag_k`` chunks by
    ``embedder``, from the embeddings cached in ``runs_dir``'s ``embeddings/``, as
    ``benchmark``'s module in ``RETRIEVERS`` retrieves them, saved in
    ``folder/rag.json``. Nothing is embedded: a vector the cache lacks fails the task,
    its error naming the precompute command (with ``embedder_api_key_env``, the
    variable of the embedder's key). A failed retrieval gives an empty answer with the
    error and asks nothing. ``completion`` replaces ``litellm.completion``."""
    retriever = _retriever(benchmark)
    cache = embeddings.cache_root(runs_dir)
    try:
        rag = retriever.retrieved(task, rag_k, embedder, cache)
    except embeddings.MissingVectors as missing:
        command = embeddings.precompute_command(
            benchmark, embedder, runs_dir, embedder_api_key_env
        )
        return _failed(task, f"{missing}; precompute them: {command}")
    except Exception as failure:  # noqa: BLE001
        return _failed(task, one_line(failure))
    (folder / retriever.RAG_FILE).write_text(
        json.dumps(rag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return llm.answer(
        retriever.rag_task(task, rag),
        endpoint,
        folder,
        cancel=cancel,
        completion=completion,
        benchmark=benchmark,
    )


def _failed(task: Task, error: str) -> Answer:
    log.warning("retrieval_failed", task=task.id, error=error)
    return Answer(text="", usage={}, error=f"retrieval: {error}")


def parse(
    task: Task,
    reply: str,
    folder: Path,
    run: "StageRun | None" = None,
    benchmark: str | None = None,
) -> str:
    """``reply`` as ``benchmark``'s module in ``RETRIEVERS`` parses it, the lines it
    cites mapped from the RAG haystack in ``folder`` to ``task``'s own."""
    return _retriever(benchmark).parse(task, reply, folder, run=run)


def _retriever(benchmark: str | None) -> Any:
    if benchmark not in RETRIEVERS:
        raise ValueError(
            f"llm-rag is connected only to {', '.join(BENCHMARKS)}, not {benchmark}"
        )
    return RETRIEVERS[benchmark]


def versions() -> dict[str, Any]:
    """The installed litellm's, numpy's and tiktoken's versions (each task's
    ``rag.json`` names the LC-EBG commit its retrieval code is from)."""
    return {name: importlib.metadata.version(name) for name in VERSIONED}
