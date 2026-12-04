"""Embeddings for llm-rag, kept on disk for reuse by every run, model and K.

The cache is plain files in the runs folder, ``<runs>/embeddings/`` (:func:`cache_root`),
so they go wherever the runs go and are copied with them. Each text's vector is one
``<sha256>.npy``, the hash of the text as given, in ``<embedder>/<space>/``: the
embedder as a file name (:func:`embedder_name`, its model and, for one served at a base
URL, a short hash of that URL) and a space naming what the texts are, a corpus's
chunking or its queries. Only the precompute command (``embed``) embeds; a run reads the
cache and fails on a vector it lacks. A vector is written whole or not at all, as soon
as its batch is embedded, so a crash loses at most the batch under way and another
process never reads half a file. Only the texts not cached are embedded, so the same
text is never embedded twice by one embedder. The vectors are kept as the embedder
gives them, in float32; the caller normalises them.
"""

import hashlib
import os
import shlex
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import litellm
import numpy as np
import structlog
from r3trace.masking import register_key

from demo_evals.core import HASH_CHARS, Endpoint, safe_name
from demo_evals.methods.llm.llm import response_usage

log = structlog.get_logger()

CACHE_FOLDER = "embeddings"
EMBED_RETRIES = 5
SUFFIX = ".npy"
TOKEN_KINDS = ("prompt", "completion", "total")
PRECOMPUTE = "uv run python -m demo_evals.methods.llm_rag.embed"
# litellm's own placeholder for no key: hosted_vllm then sends no Authorization header,
# and an OpenAI-compatible provider sends this in place of the OPENAI_API_KEY it would
# otherwise read from the environment.
NO_KEY = "fake-api-key"

type Usage = dict[str, dict[str, Any]]


class MissingVectors(LookupError):
    """The cache lacks vectors a run needs; only the precompute command embeds."""


def cache_root(runs_dir: Path) -> Path:
    """The cache of the runs folder ``runs_dir``: its ``embeddings/``."""
    return runs_dir / CACHE_FOLDER


def embedder_name(embedder: Endpoint) -> str:
    """``embedder`` as a file name: its model's, then, when it is served at a base URL,
    ``_at-`` and a short hash of that URL, so that vectors of two servers never mix."""
    name = safe_name(embedder.model)
    if embedder.base_url is None:
        return name
    url_hash = hashlib.sha256(embedder.base_url.encode()).hexdigest()[:HASH_CHARS]
    return f"{name}_at-{url_hash}"


def precompute_command(
    benchmark: str, embedder: Endpoint, runs_dir: Path, key_env: str | None = None
) -> str:
    """The command that precomputes ``benchmark``'s vectors by ``embedder`` into
    ``runs_dir``'s cache, its key in the variable ``key_env``, if any."""
    command = [*PRECOMPUTE.split(), benchmark, "--embedder", embedder.model]
    if embedder.base_url is not None:
        command += ["--embedder-base-url", embedder.base_url]
    if key_env is not None:
        command += ["--embedder-api-key-env", key_env]
    return shlex.join([*command, "--runs-dir", str(runs_dir)])


def vectors(
    texts: Sequence[str],
    embedder: Endpoint,
    cache: Path,
    space: str,
    *,
    batch_size: int,
    embed: bool = False,
    embedding: Callable[..., Any] | None = None,
) -> tuple[np.ndarray, Usage]:
    """Each of ``texts``' vector by ``embedder``, one row each, in order, from
    ``cache/<embedder>/<space>/``, and the usage of the calls made, ``{}`` when none
    was. With ``embed``, the texts not cached are embedded, ``batch_size`` a call, each
    batch saved as soon as it is embedded; without, a text not cached raises
    :class:`MissingVectors`. ``embedding`` replaces ``litellm.embedding``."""
    where = cache / embedder_name(embedder) / space
    keys = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    missing = dict.fromkeys(
        (key, text)
        for key, text in zip(keys, texts, strict=True)
        if not (where / f"{key}{SUFFIX}").exists()
    )
    if missing and not embed:
        raise MissingVectors(f"{len(missing)} of {len(texts)} vectors not in {where}")
    usages = []
    if missing:
        where.mkdir(parents=True, exist_ok=True)
        log.info("embedding", embedder=embedder.model, space=space, texts=len(missing))
    pending = list(missing)
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        rows, usage = _embedded([text for _, text in batch], embedder, embedding)
        for (key, _), row in zip(batch, rows, strict=True):
            _save(where / f"{key}{SUFFIX}", row)
        usages.append(usage)
    matrix = np.stack([np.load(where / f"{key}{SUFFIX}") for key in keys])
    return matrix, {embedder.model: _total(usages)} if usages else {}


def _embedded(
    batch: list[str], embedder: Endpoint, embedding: Callable[..., Any] | None
) -> tuple[np.ndarray, dict[str, Any]]:
    """``batch``'s vectors by ``embedder``, in float32, and the call's usage; each
    call retried by litellm ``EMBED_RETRIES`` times, as LC-EBG retries its own, and a
    reply with another count of vectors refused. A server at a base URL without a key
    of its own gets ``NO_KEY``, never a key litellm would read from the environment."""
    api_key = embedder.api_key
    if api_key is None and embedder.base_url is not None:
        api_key = NO_KEY
    register_key(embedder.api_key)
    embed = embedding or litellm.embedding
    response = embed(
        model=embedder.model,
        input=batch,
        api_base=embedder.base_url,
        api_key=api_key,
        num_retries=EMBED_RETRIES,
    )
    rows = [item["embedding"] for item in response.data]
    if len(rows) != len(batch):
        raise ValueError(f"{len(batch)} texts sent, {len(rows)} vectors received")
    return np.array(rows, dtype=np.float32), response_usage(response)


def _save(path: Path, row: np.ndarray) -> None:
    """Writes ``row`` to ``path`` whole or not at all; its temporary file is removed
    when the write fails."""
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".partial", delete_on_close=False
    ) as partial:
        np.save(partial, row)
        partial.close()
        os.replace(partial.name, path)


def _total(usages: list[dict[str, Any]]) -> dict[str, Any]:
    """The ``tokens`` and ``usd`` of ``usages`` added up: ``tokens`` ``None`` when no
    call counted any, ``usd`` when one could not be priced."""
    counted = [usage["tokens"] for usage in usages if usage["tokens"] is not None]
    tokens = None
    if counted:
        tokens = {kind: sum(t[kind] for t in counted) for kind in TOKEN_KINDS}
    costs = [usage["usd"] for usage in usages]
    return {"tokens": tokens, "usd": None if None in costs else float(sum(costs))}


def add_usage(*usages: Usage) -> Usage:
    """``usages`` merged by model, the calls of one model added up."""
    merged: dict[str, list[dict[str, Any]]] = {}
    for usage in usages:
        for model, its in usage.items():
            merged.setdefault(model, []).append(its)
    return {model: _total(its) for model, its in merged.items()}
