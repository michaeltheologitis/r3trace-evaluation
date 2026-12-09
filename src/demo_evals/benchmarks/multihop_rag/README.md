# MultiHop-RAG

MultiHop-RAG ([Tang & Yang, 2024](https://arxiv.org/abs/2401.15391); [`yixuantt/MultiHopRAG`](https://huggingface.co/datasets/yixuantt/MultiHopRAG)), constructed and evaluated following LC-EBG ([Banerjee, 2026](https://arxiv.org/abs/2610.26951), [`debobanerjee/LC-EBG`](https://github.com/debobanerjee/LC-EBG)).

## Dataset and Variants

Uses all 2,255 non-null queries across 609 news articles in LC-EBG's fixed seed-0 shuffle (`--limit 200` is the paper's evaluation set). Each article is rendered with a `[DOC] title | source | date` header followed by one sentence per line, numbered from 0 across the task haystack.

| `--benchmark` | Distractors | Docs / question | Tokens / question (median) |
| --- | --- | --- | --- |
| `multihop-rag` | 20 (LC-EBG default) | 22–24 | 50.7k |
| `multihop-rag:n50` | 50 | 52–54 | 120k |
| `multihop-rag:n90` | 90 | 92–94 | 212k |
| `multihop-rag:n200` | 200 | 202–204 | 466k |
| `multihop-rag:nall` | all others (605–607) | 609 | 1.40M |

## Scoring

- **`ans`**: Answer accuracy judged by `openai/gpt-6-luna` against the gold answer (replaces LC-EBG's string match).
- **`evid`**: Strict citation recall — 1 if all gold evidence lines are cited, else 0.
- **`joint`**: 1 if both `ans` and `evid` are 1 (primary score).
- **`citation_precision`**, **`citation_recall`**, **`citation_f1`**: Line-level citation retrieval metrics against gold evidence lines.

Cited lines come from line numbers parsed from the reply (`llm`, `llm-rag`, `gpt-researcher`, `openhands`, `claude-code`) and/or haystack lines overlapped by located quotes (`r3trace` evidence trail, `dr-tulu` `<cite>` snippets). `llm-rag` maps cited chunk lines back to the task's full haystack numbering.

## Methods

- **`r3trace`**: Bare question + unnumbered articles; scored on its evidence-trail quotes.
- **`llm`**: LC-EBG prompt + line-numbered haystack (whole lines middle-truncated when over 90% of context window).
- **`llm-rag`** (`multihop-rag:nall` only): Top-`K` 256-token chunks (`cl100k_base`, 10% overlap) ranked by cosine similarity across all 609 articles, using the `llm` prompt.
- **`gpt-researcher`**: Bare question as query, line-numbered articles as local documents, and the `llm` prompt as `custom_prompt`.
- **`dr-tulu`**: Bare question in exact-answer mode (`<answer>\boxed{}</answer>`), searching 256-token chunks via local BM25; `<cite>` snippet spans map to article body lines (excluding `[DOC]` headers).
- **`openhands`**: The `llm` prompt, then that the documents are the files in the current folder and that each line begins with its line number; line-numbered articles as files in the agent's working folder.

## How to Run

Precompute embeddings once for `llm-rag` (optional `--recall-k` prints retrieval recall):

```bash
uv run python -m demo_evals.methods.llm_rag.embed multihop-rag --embedder text-embedding-3-large
```

Run and score on the paper's 200-question `nall` split:

```bash
uv run python -m demo_evals.run \
  --benchmark multihop-rag:nall --limit 200 \
  --method r3trace --model hosted_vllm/google/gemma-4-26B-A4B-it \
  --base-url http://localhost:8000/v1 --max-tokens 8192 --workers 16

uv run python -m demo_evals.score runs/multihop-rag-nall/r3trace/<run-folder> --workers 16
```
