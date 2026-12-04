import http.server
import json
import threading

import numpy as np
import pytest
from conftest import EMBEDDING_USD_PER_TOKEN, bag_of_words

from demo_evals.core import Endpoint
from demo_evals.methods.llm_rag import embeddings

EMBEDDER = Endpoint("text-embedding-3-large")
SPACE = "cl100k_base-256-overlap-0.1"
BATCH_SIZE = 4
SECRET = "secret-judge-key"


def embed(texts, cache, embedder=EMBEDDER, space=SPACE, **options):
    """``texts``' vectors, embedding those ``cache`` lacks, as the precompute does."""
    options = {"batch_size": BATCH_SIZE, "embed": True, **options}
    return embeddings.vectors(texts, embedder, cache, space, **options)


def cached(cache, embedder=EMBEDDER, space=SPACE):
    folder = cache / embeddings.embedder_name(embedder) / space
    return sorted(path.name for path in folder.iterdir())


def test_each_text_gets_its_vector_as_the_embedder_gives_it(fake_embedder, tmp_path):
    matrix, _ = embed(["the harbour", "a ship"], tmp_path)

    assert matrix.dtype == np.float32
    assert matrix.tolist() == [bag_of_words("the harbour"), bag_of_words("a ship")]


def test_a_second_call_embeds_nothing_and_reads_the_same_vectors(
    fake_embedder, tmp_path
):
    first, usage = embed(["a", "b"], tmp_path)

    again, no_usage = embed(["a", "b"], tmp_path)

    assert len(fake_embedder.requests) == 1
    assert (again == first).all()
    assert usage[EMBEDDER.model]["tokens"]["total"] == 2
    assert no_usage == {}


def test_without_embed_the_cached_vectors_are_read(fake_embedder, tmp_path):
    first, _ = embed(["a", "b"], tmp_path)

    again, usage = embeddings.vectors(
        ["b", "a"], EMBEDDER, tmp_path, SPACE, batch_size=BATCH_SIZE
    )

    assert again.tolist() == first[::-1].tolist()
    assert usage == {}
    assert len(fake_embedder.requests) == 1


def test_without_embed_a_missing_vector_is_refused_and_nothing_is_embedded(
    fake_embedder, tmp_path
):
    embed(["a"], tmp_path)
    where = tmp_path / "text-embedding-3-large" / SPACE

    with pytest.raises(
        embeddings.MissingVectors, match=f"2 of 3 vectors not in {where}"
    ):
        embeddings.vectors(
            ["a", "b", "c"], EMBEDDER, tmp_path, SPACE, batch_size=BATCH_SIZE
        )

    assert len(fake_embedder.requests) == 1
    assert len(cached(tmp_path)) == 1


def test_only_the_texts_not_cached_are_embedded_each_once(fake_embedder, tmp_path):
    embed(["a", "b"], tmp_path)

    embed(["b", "c", "c"], tmp_path)

    assert [request["input"] for request in fake_embedder.requests] == [
        ["a", "b"],
        ["c"],
    ]


def test_each_embedder_and_space_has_its_own_cache(fake_embedder, tmp_path):
    other = Endpoint("hosted_vllm/Qwen/Qwen3-Embedding-8B", "http://127.0.0.1:1/v1")

    embed(["a"], tmp_path)
    embed(["a"], tmp_path, embedder=other)
    embed(["a"], tmp_path, space="queries")

    assert len(fake_embedder.requests) == 3
    assert {path.name for path in tmp_path.iterdir()} == {
        "text-embedding-3-large",
        embeddings.embedder_name(other),
    }
    assert fake_embedder.requests[1]["api_base"] == "http://127.0.0.1:1/v1"


def test_each_server_of_one_embedder_model_has_its_own_cache(fake_embedder, tmp_path):
    model = "hosted_vllm/Qwen/Qwen3-Embedding-8B"
    servers = [Endpoint(model, f"http://127.0.0.1:{port}/v1") for port in (1, 2)]

    for embedder in servers:
        embed(["a"], tmp_path, embedder=embedder)

    assert len(fake_embedder.requests) == 2
    names = [embeddings.embedder_name(embedder) for embedder in servers]
    assert names[0] != names[1]
    assert all(
        name.startswith("hosted_vllm_Qwen_Qwen3-Embedding-8B-") for name in names
    )
    assert all("_at-" in name for name in names)
    assert {path.name for path in tmp_path.iterdir()} == set(names)


def test_an_embedder_at_openais_default_has_no_server_in_its_name():
    assert embeddings.embedder_name(EMBEDDER) == "text-embedding-3-large"


def test_texts_are_sent_as_given_with_no_other_parameters(fake_embedder, tmp_path):
    embed(["", "x" * 30_001], tmp_path)

    (request,) = fake_embedder.requests
    assert request["input"] == ["", "x" * 30_001]
    assert request["model"] == "text-embedding-3-large"
    assert not {"dimensions", "encoding_format"} & request.keys()


def test_texts_go_in_batches_each_saved_as_it_comes(fake_embedder, tmp_path):
    texts = [f"text {n}" for n in range(6)]

    def fail_second_batch(**request):
        if len(fake_embedder.requests) == 1:
            fake_embedder.error = RuntimeError("connection reset")
        return fake_embedder(**request)

    with pytest.raises(RuntimeError, match="connection reset"):
        embed(texts, tmp_path, embedding=fail_second_batch)
    fake_embedder.error = None
    embed(texts, tmp_path)

    sizes = [len(request["input"]) for request in fake_embedder.requests]
    assert sizes == [4, 2, 2]
    assert len(cached(tmp_path)) == 6
    assert not list((tmp_path / EMBEDDER.model / SPACE).glob("*.partial"))


def test_a_vector_that_cannot_be_saved_leaves_no_partial_file(
    fake_embedder, tmp_path, monkeypatch
):
    def disk_full(file, row):
        file.write(b"half a vec")
        raise OSError("No space left on device")

    monkeypatch.setattr(np, "save", disk_full)

    with pytest.raises(OSError, match="No space left"):
        embed(["a"], tmp_path)

    assert cached(tmp_path) == []


def test_the_usage_adds_up_the_calls_tokens_and_cost(fake_embedder, tmp_path):
    texts = [f"two words {n}" for n in range(10)]

    _, usage = embed(texts, tmp_path)

    tokens = 3 * 10
    assert usage == {
        EMBEDDER.model: {
            "tokens": {"prompt": tokens, "completion": 0, "total": tokens},
            "usd": pytest.approx(tokens * EMBEDDING_USD_PER_TOKEN),
        }
    }


def test_a_reply_with_another_count_of_vectors_is_refused(fake_embedder, tmp_path):
    def one_short(**request):
        return fake_embedder(**{**request, "input": request["input"][1:]})

    with pytest.raises(ValueError, match="2 texts sent, 1 vectors received"):
        embed(["a", "b"], tmp_path, embedding=one_short)


def test_merged_usage_adds_up_each_models_calls():
    one = {"usd": 0.1, "tokens": {"prompt": 1, "completion": 0, "total": 1}}
    unpriced = {"usd": None, "tokens": None}

    merged = embeddings.add_usage({"e": one}, {"e": one, "m": unpriced})

    assert merged["e"] == {
        "tokens": {"prompt": 2, "completion": 0, "total": 2},
        "usd": 0.2,
    }
    assert merged["m"] == {"tokens": None, "usd": None}


@pytest.mark.parametrize(
    ("embedder", "runs_dir", "command"),
    [
        (
            EMBEDDER,
            "runs",
            (
                "uv run python -m demo_evals.methods.llm_rag.embed multihop-rag "
                "--embedder text-embedding-3-large --runs-dir runs"
            ),
        ),
        (
            Endpoint("hosted_vllm/Qwen/Qwen3-Embedding-8B", "http://127.0.0.1:1/v1"),
            "my runs",
            (
                "uv run python -m demo_evals.methods.llm_rag.embed multihop-rag "
                "--embedder hosted_vllm/Qwen/Qwen3-Embedding-8B "
                "--embedder-base-url http://127.0.0.1:1/v1 "
                "--embedder-api-key-env EMBEDDER_KEY --runs-dir 'my runs'"
            ),
        ),
    ],
)
def test_the_precompute_command_names_the_embedder_and_the_runs_folder(
    embedder, runs_dir, command, tmp_path
):
    key_env = "EMBEDDER_KEY" if embedder.base_url else None

    given = embeddings.precompute_command("multihop-rag", embedder, runs_dir, key_env)

    assert given == command


@pytest.fixture
def embedding_server():
    """A local server answering ``POST <base_url>/embeddings`` as vLLM does, each
    text's vector its length and 1; returns its base URL, each request's body and each
    request's ``Authorization`` header."""
    bodies, authorizations = [], []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            authorizations.append(self.headers.get("Authorization"))
            data = [
                {"object": "embedding", "index": i, "embedding": [len(text), 1.0]}
                for i, text in enumerate(body["input"])
            ]
            usage = {"prompt_tokens": 5, "total_tokens": 5}
            reply = json.dumps(
                {"object": "list", "data": data, "model": body["model"], "usage": usage}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", bodies, authorizations
    server.shutdown()
    server.server_close()


def test_an_openai_compatible_server_embeds_through_litellm(embedding_server, tmp_path):
    base_url, bodies, _ = embedding_server
    embedder = Endpoint("hosted_vllm/Qwen/Qwen3-Embedding-8B", base_url)

    matrix, usage = embed(["ab", "cde"], tmp_path, embedder=embedder)

    assert matrix.tolist() == [[2.0, 1.0], [3.0, 1.0]]
    assert bodies == [{"model": "Qwen/Qwen3-Embedding-8B", "input": ["ab", "cde"]}]
    assert usage[embedder.model]["tokens"]["total"] == 5


@pytest.mark.parametrize(
    "model", ["hosted_vllm/Qwen/Qwen3-Embedding-8B", "openai/Qwen/Qwen3-Embedding-8B"]
)
def test_the_judges_key_never_reaches_the_embedders_server(
    embedding_server, model, monkeypatch, tmp_path
):
    base_url, _, authorizations = embedding_server
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", SECRET)

    embed(["ab"], tmp_path, embedder=Endpoint(model, base_url))

    assert len(authorizations) == 1
    assert SECRET not in str(authorizations)


def test_no_authorization_is_sent_to_a_vllm_server_without_a_key(
    embedding_server, monkeypatch, tmp_path
):
    base_url, _, authorizations = embedding_server
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", SECRET)

    embed(["ab"], tmp_path, embedder=Endpoint("hosted_vllm/embedder", base_url))

    assert authorizations == [None]


def test_the_embedders_own_key_reaches_its_server(embedding_server, tmp_path):
    base_url, _, authorizations = embedding_server
    embedder = Endpoint("hosted_vllm/embedder", base_url, "embedder-key")

    embed(["ab"], tmp_path, embedder=embedder)

    assert authorizations == ["Bearer embedder-key"]
