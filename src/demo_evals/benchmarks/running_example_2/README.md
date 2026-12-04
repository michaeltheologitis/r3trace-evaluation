# Running Example 2

The paper's running example: one question ([`questions.json`](questions.json), id `promise-pay`) over 449 Seattle public records (~1.41M tokens):

> *"What happened with Mayor Wilson's promise of free food for all Seattle public school students, and how will Seattle pay for it?"*

## Corpus

449 documents (434 PDF, 15 Word; 1,408,046 `o200k_base` tokens) selected from a 917-file public-records collection scraped on 2026-11-12. Original files live in [`corpus/`](corpus/), pre-extracted text read by benchmarks in `corpus-text/`, per-file metadata in [`selection.jsonl`](selection.jsonl) and [`documents.md`](documents.md), and collector records/scripts in [`_collect/`](_collect/).

| Organization | Files | Tokens |
| --- | ---: | ---: |
| City Council (`city-council/`) | 291 | 843,554 |
| Mayor (`mayor/`) | 82 | 308,770 |
| Seattle Public Schools (`school-district/`) | 54 | 201,076 |
| Office of Sustainability and Environment (`sustainability-office/`) | 22 | 54,646 |
| **Total** | **449** | **1,408,046** |

**Selection rule** ([`selection.py`](selection.py)):
1. Include all City Council, Mayor, and OSE records; from Seattle Public Schools, include only news posts and the 2026–27 budget book (excluding board meeting packets).
2. Keep files dated Apr 29 – Sep 30, 2026 (inclusive).
3. Deduplicate exact-text copies (keeping the first by sorted path).

## Scoring

`openai/gpt-6-luna` grades free-text answers against the gold answer in [`questions.json`](questions.json) on two binary criteria ([`prompts/judge_system.j2`](prompts/judge_system.j2)):

- **`promise_correct`**: States that free school meals for all SPS students start in the 2026–27 school year.
- **`funding_found`**: Identifies Seattle's 2026–27 funding plan (one-time funds / $3.6M JumpStart payroll-tax funds moved from Northgate Commons).

The task score is the fraction of criteria met (`0`, `0.5`, or `1`).

**Human validation** ([`human-grading/`](human-grading/)): Two co-authors independently graded 30 randomly sampled answers (60 binary verdicts each). Judge agreement was 91.7% (κ = 0.75) and 95.0% (κ = 0.83); inter-annotator agreement was 90.0% (κ = 0.67).

## How to Run

```bash
# r3trace (default 2 summary rounds; add --summary-rounds 1 for 1-round ablation)
uv run python -m demo_evals.run \
  --benchmark running-example-2 --method r3trace \
  --model hosted_vllm/google/gemma-4-26B-A4B-it \
  --base-url http://localhost:8000/v1 --seed 5 --max-tokens 8192

# Claude Code (receives copies of the original PDF/Word files in corpus/)
uv run python -m demo_evals.run \
  --benchmark running-example-2 --method claude-code \
  --model claude-opus-5-5 --effort high --workers 1

# Score a run
uv run python -m demo_evals.score runs/running-example-2/r3trace/<run-folder>

# Follow-up question over a finished r3trace run
uv run python -m demo_evals.ask \
  --benchmark running-example-2 --task promise-pay \
  --model hosted_vllm/google/gemma-4-26B-A4B-it \
  --base-url http://localhost:8000/v1 --seed 5 --max-tokens 8192 \
  "Who proposed using the general fund, and what did the Mayor think?"
```

The paper's walkthrough example uses `r3trace` with Gemma-4-26B-A4B (`seed-5`), whose full run directory and follow-up asks are committed under [`runs/running-example-2/r3trace/hosted_vllm_google_gemma-4-26B-A4B-it-bb354bce_seed-5/`](../../../../runs/running-example-2/r3trace/hosted_vllm_google_gemma-4-26B-A4B-it-bb354bce_seed-5/).

## Rebuilding `corpus-text/` or Re-running Selection

If `corpus/` changes, rebuild `corpus-text/` from the repo root:

```bash
uv run --no-sync python -m demo_evals.benchmarks.running_example_2.text_corpus
```

To rebuild `corpus/`, `corpus-text/`, `selection.jsonl`, and `documents.md` from the full 917-file source collection (not stored in this repo):

```bash
uv run python -m demo_evals.benchmarks.running_example_2.selection <source-collection-dir>
```
