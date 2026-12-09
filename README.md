# r3trace-evaluation

Benchmarks, baselines, saved runs, and analysis notebook for the [r3trace](https://github.com/michaeltheologitis/r3trace) NAACL demo paper.

## Setup

```bash
uv sync
```

The `openhands` method runs in an environment of its own (its SDK's dependencies conflict with `dr-agent`'s):

```bash
uv sync --project envs/openhands
```

Put API keys in a `.env` file (git-ignored), e.g. `OPENAI_API_KEY` for judging and RAG embeddings. The judge model (`openai/gpt-6-luna`) is configured in [`evals.toml`](evals.toml).

## Benchmarks

| Benchmark | Split / Variants | Corpus | Scoring |
| --- | --- | --- | --- |
| [`multihop-rag`](src/demo_evals/benchmarks/multihop_rag/README.md) | `multihop-rag` (20 distractors), `:n50`, `:n90`, `:n200`, `:nall` (2,255 questions; paper uses `:nall` with `--limit 200`) | 22–609 news articles per question (50.7k–1.40M tokens) | Answer accuracy (`ans`, LLM judge), strict evidence recall (`evid`), `joint` (`ans` & `evid`), citation precision/recall/F1 |
| [`running-example-2`](src/demo_evals/benchmarks/running_example_2/README.md) | `running-example-2` (1 question: `promise-pay`) | 449 Seattle public records (1.41M tokens) | 2 binary criteria (`promise_correct`, `funding_found`) via LLM judge |

## Methods

- **`r3trace`** — [`r3trace`](https://github.com/michaeltheologitis/r3trace) multi-round pipeline with claim-level quote attribution (`--summary-rounds N`, default 2).
- **`llm`** — Single-call full-context baseline (middle-truncated to 90% of context window when needed).
- **`llm-rag`** — LC-EBG RAG@K over 256-token chunks (`multihop-rag:nall` only; requires `--rag-k`, `--embedder`, and precomputed embeddings).
- **`gpt-researcher`** — GPT-Researcher (`0.17.0`) in local-document mode with local BM25, offline (`multihop-rag` only).
- **`dr-tulu`** — DR-Tulu (`dr-agent`) iterative search harness with local BM25 over 256-token chunks (`multihop-rag` only).
- **`openhands`** — OpenHands (`openhands-sdk` and `openhands-tools` `1.66.0`) with its default CLI agent (terminal, file editor, task tracker) over the articles as files, without a sandbox (`multihop-rag` only; requires its own environment, above).
- **`claude-code`** — Headless Claude Code (`claude -p`) in a sandboxed directory (`--effort {low,medium,high,xhigh,max}`; requires `claude`, `bwrap`, and `socat`).

## How to Run

### 1. Precompute embeddings (only for `llm-rag`)

```bash
uv run python -m demo_evals.methods.llm_rag.embed multihop-rag --embedder text-embedding-3-large
```

Vectors are cached under `runs/embeddings/` and reused across models and `K` values.

### 2. Run a benchmark

Runs write to `runs/<benchmark>/<method>/<run-folder>/` and resume automatically on re-run.

```bash
# r3trace against a vLLM server (MultiHop-RAG paper setting)
uv run python -m demo_evals.run \
  --benchmark multihop-rag:nall --limit 200 \
  --method r3trace --model hosted_vllm/google/gemma-4-26B-A4B-it \
  --base-url http://localhost:8000/v1 --max-tokens 8192 --workers 16

# Full-context LLM against an API model
uv run python -m demo_evals.run \
  --benchmark multihop-rag:nall --limit 200 \
  --method llm --model openai/gpt-6-luna --api-key-env OPENAI_API_KEY

# RAG@K baseline (after precomputing embeddings)
uv run python -m demo_evals.run \
  --benchmark multihop-rag:nall --limit 200 \
  --method llm-rag --rag-k 100 --embedder text-embedding-3-large \
  --model hosted_vllm/google/gemma-4-26B-A4B-it \
  --base-url http://localhost:8000/v1 --max-tokens 8192

# Claude Code on the running example
uv run python -m demo_evals.run \
  --benchmark running-example-2 \
  --method claude-code --model claude-opus-5-5 --effort high --workers 1
```

Common flags: `--limit N`, `--ids FILE`, `--workers N`, `--seed N`, `--max-tokens N`, `--summary-rounds N` (`r3trace`), `--effort LEVEL` (`claude-code`), `--repeat N` (`>= 2`), `--runs-dir DIR`.

### 3. Score and report

```bash
uv run python -m demo_evals.score runs/multihop-rag-nall/r3trace/<run-folder> --workers 16
uv run python -m demo_evals.report
```

### 4. Ask follow-up questions over a finished `r3trace` run

Reuses the saved evidence representation from a completed `r3trace` run (requires the local run directory `<task>/<timestamp>_<hex>/`):

```bash
uv run python -m demo_evals.ask \
  --benchmark running-example-2 --task promise-pay \
  --model hosted_vllm/google/gemma-4-26B-A4B-it \
  --base-url http://localhost:8000/v1 --seed 5 --max-tokens 8192 \
  "Who proposed using the general fund, and what did the Mayor think?"
```

## Reproducing Paper Results

The paper's runs are committed under [`runs/`](runs/). All paper tables and figures are generated from them by [`notebooks/results.ipynb`](notebooks/results.ipynb) (paired with [`notebooks/results.py`](notebooks/results.py) via jupytext):

```bash
uv run --group notebook jupyter lab notebooks/results.ipynb
```

Or execute headlessly:

```bash
uv run --group notebook jupytext --sync notebooks/results.py
uv run --group notebook jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb
```

## Tests and Linting

```bash
uv run pytest
uv run ruff check
uv run ruff format --check
```
