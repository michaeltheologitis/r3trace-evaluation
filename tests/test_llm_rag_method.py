import json

import pytest

from demo_evals.benchmarks.multihop_rag import multihop_rag as benchmark
from demo_evals.core import Endpoint
from demo_evals.methods.llm import multihop_rag as llm_multihop_rag
from demo_evals.methods.llm_rag import llm_rag

ENDPOINT = Endpoint("hosted_vllm/test-model")
EMBEDDER = Endpoint("text-embedding-3-large")
QUESTION = "Which company expects its new chip to ship in 2024?"


def chip_task():
    return next(task for task in benchmark.tasks() if task.id == "4")


def ask(completion, folder, endpoint=ENDPOINT, benchmark_name="multihop-rag"):
    return llm_rag.answer(
        chip_task(),
        endpoint,
        folder,
        completion=completion,
        benchmark=benchmark_name,
        rag_k=2,
        embedder=EMBEDDER,
        runs_dir=folder / "runs",
    )


@pytest.fixture
def cached(precompute_llm_rag, tmp_path):
    """Every vector precomputed in the runs folder ``ask`` gives."""
    precompute_llm_rag(tmp_path / "runs" / "embeddings")


def test_the_question_is_asked_over_the_rag_haystack_in_the_llm_baselines_prompt(
    cached, fake_embedder, model, tmp_path
):
    completion = model("Delta Co (line 2)")

    answer = ask(completion, tmp_path)

    (request,) = completion.requests
    assert answer.text == "Delta Co (line 2)"
    assert request["messages"] == [
        {"role": "system", "content": llm_multihop_rag.SYSTEM_MESSAGE},
        {
            "role": "user",
            "content": "<context>\n"
            "0: [CHUNK 1 | Delta]\n"
            "1: Profits rose.\n"
            "2: Delta Co expects its new chip to ship to customers in 2024.\n"
            "3: 3 suppliers agreed.\n"
            "4: [CHUNK 2 | Gamma]\n"
            "5: Gamma Ltd reported record revenue of $2 billion.\n"
            '6: "We are thrilled," its founder said.\n'
            "</context>\n\n"
            f"Question: {QUESTION}",
        },
    ]


def test_the_rag_haystack_and_its_line_map_are_saved_in_the_task_folder(
    cached, fake_embedder, model, tmp_path
):
    ask(model("Delta Co"), tmp_path)

    rag = json.loads((tmp_path / "rag.json").read_text(encoding="utf-8"))
    assert rag["lines"][0] == "[CHUNK 1 | Delta]"
    assert rag["lcebg_commit"] == "2c7ba814daeee2d7cda2627096db1166c54f8a5c"
    assert rag["task_lines_of"] == [[12], [13], [14], [15], [9], [10], [11]]
    assert (rag["k"], rag["embedder"], rag["chunking"]) == (
        2,
        "text-embedding-3-large",
        "cl100k_base-256-overlap-0.1",
    )


def test_the_answer_embeds_nothing_and_its_usage_is_the_models(
    cached, fake_embedder, model, tmp_path
):
    answer = ask(model("Delta Co"), tmp_path)

    assert fake_embedder.requests == []
    assert set(answer.usage) == {ENDPOINT.model}


def test_the_seed_and_max_tokens_go_on_the_models_call_only(
    cached, fake_embedder, model, tmp_path
):
    completion = model("Delta Co")
    endpoint = Endpoint(ENDPOINT.model, seed=3, max_tokens=8192)

    ask(completion, tmp_path, endpoint=endpoint)

    (request,) = completion.requests
    assert (request["seed"], request["max_tokens"]) == (3, 8192)
    assert not any(
        {"seed", "max_tokens"} & request.keys() for request in fake_embedder.requests
    )


def test_a_cache_miss_fails_the_task_and_calls_no_embedder_or_model(
    multihop_rag_downloads, fake_embedder, model, tmp_path
):
    completion = model("Delta Co")

    answer = ask(completion, tmp_path)

    where = tmp_path / "runs" / "embeddings" / EMBEDDER.model
    assert answer.text == ""
    assert answer.error == (
        f"retrieval: 6 of 6 vectors not in {where / 'cl100k_base-256-overlap-0.1'}; "
        "precompute them: uv run python -m demo_evals.methods.llm_rag.embed "
        f"multihop-rag --embedder text-embedding-3-large --runs-dir {tmp_path}/runs"
    )
    assert fake_embedder.requests == []
    assert completion.requests == []
    assert not (tmp_path / "rag.json").exists()


@pytest.mark.parametrize("benchmark_name", ["running-example-2", None])
def test_any_benchmark_but_multihop_rag_is_refused(benchmark_name, tmp_path):
    with pytest.raises(ValueError, match="only to multihop-rag, not"):
        ask(None, tmp_path, benchmark_name=benchmark_name)


def test_the_parse_maps_the_cited_rag_lines_to_the_tasks_own(
    cached, model, judge_replies, tmp_path
):
    ask(model("Delta Co (lines 1-2)"), tmp_path)
    judge_replies(json.dumps({"ranges": [{"start": 1, "end": 2}]}))

    parsed = llm_rag.parse(
        chip_task(), "Delta Co (lines 1-2)", tmp_path, benchmark="multihop-rag"
    )

    assert json.loads(parsed)["lines"] == [13, 14]


def test_versions_are_the_retrievals_libraries():
    assert set(llm_rag.versions()) == {"litellm", "numpy", "tiktoken"}
