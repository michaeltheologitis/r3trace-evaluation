import pytest

from demo_evals.core import Endpoint
from demo_evals.methods.llm_rag import embed, embeddings
from demo_evals.methods.llm_rag import multihop_rag as retriever

CHUNKS = "runs/embeddings/text-embedding-3-large/cl100k_base-256-overlap-0.1"
QUERIES = "runs/embeddings/text-embedding-3-large/queries"
EMBEDDER = "--embedder=text-embedding-3-large"


@pytest.fixture(autouse=True)
def dotenv_file(tmp_path, monkeypatch):
    """A ``.env`` of the test's own in place of the repo's."""
    path = tmp_path / ".env"
    monkeypatch.setattr(embed, "DOTENV", path)
    return path


def precompute(tmp_path, *arguments, embedder=EMBEDDER, benchmark="multihop-rag"):
    runs = f"--runs-dir={tmp_path / 'runs'}"
    embed.main([benchmark, runs, *([embedder] if embedder else []), *arguments])


def files(folder):
    return len(list(folder.glob("*.npy")))


def test_every_chunk_and_every_tasks_question_is_cached_in_the_runs_folder(
    multihop_rag_downloads, fake_embedder, tmp_path
):
    precompute(tmp_path)

    assert files(tmp_path / CHUNKS) == 6
    assert files(tmp_path / QUERIES) == 3
    assert {request["model"] for request in fake_embedder.requests} == {
        "text-embedding-3-large"
    }


def test_limit_caches_only_the_first_tasks_questions(
    multihop_rag_downloads, fake_embedder, tmp_path
):
    precompute(tmp_path, "--limit=1")

    assert files(tmp_path / CHUNKS) == 6
    assert files(tmp_path / QUERIES) == 1


def test_a_second_precompute_embeds_nothing(
    multihop_rag_downloads, fake_embedder, tmp_path
):
    precompute(tmp_path)
    retriever._matrices.clear()
    embedded = len(fake_embedder.requests)

    precompute(tmp_path)

    assert len(fake_embedder.requests) == embedded


def test_another_embedder_is_called_at_its_server_and_cached_apart(
    multihop_rag_downloads, fake_embedder, tmp_path
):
    model = "hosted_vllm/Qwen/Qwen3-Embedding-8B"
    base_url = "http://127.0.0.1:1/v1"

    precompute(
        tmp_path, f"--embedder-base-url={base_url}", embedder=f"--embedder={model}"
    )

    assert {request["api_base"] for request in fake_embedder.requests} == {base_url}
    folder = embeddings.embedder_name(Endpoint(model, base_url))
    assert files(tmp_path / "runs" / "embeddings" / folder / "queries") == 3


def test_the_embedder_must_be_named(
    multihop_rag_downloads, fake_embedder, tmp_path, capsys
):
    with pytest.raises(SystemExit):
        precompute(tmp_path, embedder=None)

    assert "required: --embedder" in capsys.readouterr().err
    assert fake_embedder.requests == []


def test_recall_k_prints_gold_line_recall_beside_lc_ebgs_needle_coverage(
    multihop_rag_downloads, fake_embedder, tmp_path, capsys
):
    precompute(tmp_path, "--recall-k", "1", "6")

    out = capsys.readouterr().out.splitlines()
    table = [line for line in out if line.startswith("|")]
    assert table[0].startswith("| K | Tasks | Median tokens | Gold lines in haystack")
    assert [row.split(" | ")[0] for row in table[2:]] == ["| 1", "| 6"]
    assert table[3].endswith("| 100.0% | 100.0% | 100.0% | 100.0% |")


@pytest.mark.parametrize("variant", ["n50", "nall"])
def test_recall_k_of_a_variant_finds_its_own_gold_lines_in_the_haystack(
    multihop_rag_fillers, fake_embedder, tmp_path, capsys, variant
):
    precompute(tmp_path, "--recall-k", "1000", benchmark=f"multihop-rag:{variant}")

    table = [line for line in capsys.readouterr().out.splitlines() if "|" in line]
    assert table[2].endswith("| 100.0% | 100.0% | 100.0% | 100.0% |")


def test_an_unset_key_variable_is_refused(
    multihop_rag_downloads, fake_embedder, tmp_path
):
    with pytest.raises(SystemExit, match="--embedder-api-key-env: NO_SUCH_KEY"):
        precompute(tmp_path, "--embedder-api-key-env=NO_SUCH_KEY")
