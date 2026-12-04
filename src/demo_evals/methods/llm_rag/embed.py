"""Precompute llm-rag's embeddings of a benchmark, its corpus's chunks and its tasks'
questions, into the runs folder's cache, the only place they are embedded: a run only
retrieves. Then, with ``--recall-k``, print the retrieval recall of the RAG haystacks
of those tasks at each K, from the cache, no answering model asked, against the gold
lines of the benchmark's variant, if one is named (``multihop-rag:n90``); the chunks and
questions, and so the cache, are the same in every variant.

    uv run python -m demo_evals.methods.llm_rag.embed multihop-rag --embedder text-embedding-3-large
    uv run python -m demo_evals.methods.llm_rag.embed multihop-rag:n90 --embedder text-embedding-3-large --limit 50 --recall-k 4 10

``--embedder`` names the litellm embedding model, served at ``--embedder-base-url`` if
given (an OpenAI-compatible ``/v1/embeddings``, as vLLM serves one), its key in the
variable ``--embedder-api-key-env`` names, if any. Only what the cache lacks is
embedded; the calls' tokens and cost are logged.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import dotenv
import structlog

from demo_evals import run
from demo_evals.benchmarks import BENCHMARKS, benchmark_tasks
from demo_evals.config import DOTENV
from demo_evals.core import Endpoint
from demo_evals.methods.llm_rag import embeddings, llm_rag

log = structlog.get_logger()

PERCENT = 100


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    dotenv.load_dotenv(DOTENV)
    api_key = run.api_key_of(args.embedder_api_key_env, "--embedder-api-key-env")
    embedder = Endpoint(args.embedder, args.embedder_base_url, api_key)
    retriever = llm_rag.RETRIEVERS[args.benchmark.partition(":")[0]]
    cache = embeddings.cache_root(args.runs_dir)
    tasks = list(run.selected(benchmark_tasks(args.benchmark), None, args.limit))
    _, chunk_usage = retriever.chunk_matrix(embedder, cache, embed=True)
    questions = retriever.queries(tasks)
    _, query_usage = retriever.query_vectors(questions, embedder, cache, embed=True)
    log.info(
        "embedded",
        embedder=args.embedder,
        cache=str(cache),
        chunks=len(retriever.chunks()),
        queries=len(tasks),
        usage=embeddings.add_usage(chunk_usage, query_usage),
    )
    if args.recall_k:
        rows = retriever.recall(tasks, args.recall_k, embedder, cache)
        sys.stdout.write(_table(rows) + "\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m demo_evals.methods.llm_rag.embed")
    parser.add_argument(
        "benchmark",
        choices=[
            f"{name}:{variant}" if variant else name
            for name in sorted(llm_rag.RETRIEVERS)
            for variant in BENCHMARKS[name].VARIANTS or [""]
        ],
        help="name:variant, or a bare name; the variant decides only --recall-k's gold "
        "lines",
    )
    parser.add_argument("--embedder", required=True, help="a litellm embedding model")
    parser.add_argument("--embedder-base-url")
    parser.add_argument(
        "--embedder-api-key-env",
        help="the environment variable holding the embedder's API key, if any",
    )
    parser.add_argument(
        "--limit",
        type=run.positive,
        help="embed only the first N tasks' questions (every chunk is embedded)",
    )
    parser.add_argument(
        "--recall-k",
        type=run.positive,
        nargs="+",
        help="then print the retrieval recall at each of these K",
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    return parser


def _table(rows: list[dict[str, Any]]) -> str:
    """``rows`` of :func:`recall` as a Markdown table, shares in percent."""
    header = (
        "| K | Tasks | Median tokens | Gold lines in haystack | Tasks with all gold "
        "lines | Facts in top-K chunks (LC-EBG) | Tasks with all facts (LC-EBG) |"
    )
    lines = [header, "|" + " --- |" * 7]
    for row in rows:
        shares = (
            row[name]
            for name in (
                "gold_line_recall",
                "all_gold_lines",
                "fact_coverage",
                "all_facts",
            )
        )
        cells = [row["k"], row["tasks"], row["median_tokens"]]
        cells += [
            "n/a" if share is None else f"{PERCENT * share:.1f}%" for share in shares
        ]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
