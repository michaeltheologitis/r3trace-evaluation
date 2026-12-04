import dataclasses
import hashlib
import json

import huggingface_hub
import numpy as np
import pytest
import tiktoken

from demo_evals.benchmarks.multihop_rag import multihop_rag as benchmark
from demo_evals.core import Endpoint, Task
from demo_evals.methods.llm_rag import embeddings, multihop_rag
from demo_evals.methods.llm_rag import multihop_rag_lcebg as lcebg

EMBEDDER = Endpoint("text-embedding-3-large")
ENCODER = tiktoken.get_encoding("cl100k_base")
HARBOUR = " ".join(f"Sentence {n} tells of the harbour." for n in range(1, 41))
PARROT = "Birds sing." + " word" * 251 + " 🦜 is a parrot. It talks."


def lc_ebg_chunk_tokens(body, encoder, target_tokens=256, overlap=0.1):
    """LC-EBG's ``chunk_tokens`` as its ``embed_and_rank.py`` has it, word for word.
    Copyright (c) 2026 Debopriyo Banerjee, MIT: the licence notice is in
    ``src/demo_evals/methods/llm_rag/multihop_rag_lcebg.py``."""
    ids = encoder.encode(body)
    if not ids:
        return []
    step = max(1, int(target_tokens * (1.0 - overlap)))
    out = []
    i = 0
    while i < len(ids):
        window = ids[i : i + target_tokens]
        out.append(encoder.decode(window))
        if i + target_tokens >= len(ids):
            break
        i += step
    return out


@pytest.fixture
def serve_corpus(tmp_path, monkeypatch, fake_embedder):
    """Serves the given articles as MultiHop-RAG's ``corpus.json``."""

    def serve(*bodies):
        articles = [
            {
                "title": title,
                "source": "Wire",
                "published_at": "2023-10-01T00:00:00+00:00",
                "body": body,
            }
            for title, body in bodies
        ]
        path = tmp_path / "corpus.json"
        path.write_text(json.dumps(articles), encoding="utf-8")
        monkeypatch.setattr(
            huggingface_hub, "hf_hub_download", lambda *args, **kwargs: str(path)
        )
        return articles

    return serve


def task_of(*articles):
    """A task over ``articles`` rendered as the benchmark renders them."""
    documents = {article["title"]: benchmark._render(article) for article in articles}
    return Task("0", "Where is the harbour?", "", documents, gold={}, metadata={})


def chip_task():
    return next(task for task in benchmark.tasks() if task.id == "4")


@pytest.mark.parametrize("tokens", [1, 255, 256, 257, 486, 487, 700])
def test_chunking_is_lc_ebgs_256_token_windows_with_10_percent_overlap(tokens):
    body = ENCODER.decode([ENCODER.encode(" harbour")[0]] * tokens)
    ids = ENCODER.encode(body)

    windows = lcebg.chunk_windows(len(ids))

    chunks = [ENCODER.decode(ids[start:end]) for start, end in windows]
    assert chunks == lc_ebg_chunk_tokens(body, ENCODER)


def test_chunk_windows_step_230_tokens_and_end_with_the_body():
    assert lcebg.chunk_windows(700) == [(0, 256), (230, 486), (460, 700)]
    assert lcebg.chunk_windows(486) == [(0, 256), (230, 486)]
    assert lcebg.chunk_windows(0) == []


def test_the_whole_corpus_is_chunked_in_order_by_cl100k_base(serve_corpus):
    serve_corpus(("Harbour", HARBOUR), ("Parrot", PARROT))

    chunks = multihop_rag.chunks()

    expected = lc_ebg_chunk_tokens(HARBOUR, ENCODER) + lc_ebg_chunk_tokens(
        PARROT, ENCODER
    )
    assert [chunk.text for chunk in chunks] == expected
    assert [chunk.chunk_id for chunk in chunks] == list(range(len(expected)))
    assert [chunk.title for chunk in chunks] == [
        "Harbour",
        "Harbour",
        "Parrot",
        "Parrot",
    ]


def test_chunks_rank_by_descending_cosine_similarity():
    chunks = lcebg.normalized(
        np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 0.1]])
    )
    query = lcebg.normalized(np.array([[1.0, 0.0]]))[0]

    order, sims = lcebg.ranked(chunks, query)

    assert order.tolist() == [0, 3, 1, 2]
    assert sims[order].tolist() == sorted(sims.tolist(), reverse=True)


def test_vectors_are_normalised_and_a_zero_vector_stays_zero():
    vectors = lcebg.normalized(np.array([[3.0, 4.0], [0.0, 0.0]]))

    assert vectors.dtype == np.float32
    assert vectors.tolist() == [[0.6000000238418579, 0.800000011920929], [0.0, 0.0]]


def test_the_rag_haystack_is_the_top_k_chunks_in_rank_order_under_their_headers(
    precompute_llm_rag, tmp_path
):
    precompute_llm_rag(tmp_path)

    rag = multihop_rag.retrieved(chip_task(), 2, EMBEDDER, tmp_path)

    assert rag["lines"] == [
        "[CHUNK 1 | Delta]",
        "Profits rose.",
        "Delta Co expects its new chip to ship to customers in 2024.",
        "3 suppliers agreed.",
        "[CHUNK 2 | Gamma]",
        "Gamma Ltd reported record revenue of $2 billion.",
        '"We are thrilled," its founder said.',
    ]
    assert [chunk["title"] for chunk in rag["chunks"]] == ["Delta", "Gamma"]
    first, second = (chunk["similarity"] for chunk in rag["chunks"])
    assert first > second
    assert (rag["k"], rag["embedder"]) == (2, EMBEDDER.model)


def test_each_rag_line_maps_to_the_tasks_own_line(precompute_llm_rag, tmp_path):
    task = chip_task()
    own = benchmark.haystack(task.documents).split("\n")
    precompute_llm_rag(tmp_path)

    rag = multihop_rag.retrieved(task, 2, EMBEDDER, tmp_path)

    assert rag["task_lines_of"] == [[12], [13], [14], [15], [9], [10], [11]]
    assert own[12] == "[DOC] Delta | Herald | 2023-12-24"
    for line, (mapped,) in zip(rag["lines"][1:4], rag["task_lines_of"][1:4]):
        assert own[mapped] == line


def test_a_line_of_a_same_titled_article_the_task_has_not_maps_past_its_lines(
    precompute_llm_rag, tmp_path
):
    task = chip_task()
    precompute_llm_rag(tmp_path)

    rag = multihop_rag.retrieved(task, 3, EMBEDDER, tmp_path)

    assert rag["lines"][-2:] == ["[CHUNK 3 | Alpha]", "Short."]
    assert rag["task_lines_of"][-2:] == [[19], [20]]
    assert rag["task_lines"] == 19
    assert [chunk["in_task"] for chunk in rag["chunks"]] == [True, True, False]


def test_overlapping_chunks_map_their_shared_and_cut_lines_to_the_same_lines(
    serve_corpus,
):
    (article,) = serve_corpus(("Harbour", HARBOUR))
    task = task_of(article)
    own = task.documents["Harbour"].split("\n")
    first, second = multihop_rag.chunks()

    mapped, in_task = multihop_rag.line_map(task, [first, second])

    _, lines = lcebg.render_chunks(
        [dataclasses.asdict(first), dataclasses.asdict(second)]
    )
    assert in_task == {0, 1}
    assert all(len(targets) == 1 for targets in mapped)
    for line, (target,) in zip(lines, mapped):
        if not line.startswith("[CHUNK"):
            assert line in own[target]
    first_lines = {t for (t,) in mapped[1 : len(first.lines) + 1]}
    second_lines = {t for (t,) in mapped[len(first.lines) + 2 :]}
    assert first_lines == set(range(1, 33))
    assert second_lines == set(range(29, 41))
    cut_line = len(first.lines) + 2
    assert lines[cut_line] == "harbour."
    assert own[mapped[cut_line][0]] == "Sentence 29 tells of the harbour."


@pytest.mark.parametrize("cut", ["end", "start"])
def test_a_character_cut_by_a_window_maps_to_the_line_it_is_in(serve_corpus, cut):
    talks = "Birds sing." + " word" * 225 + " 🦜 talks. Yes." + " Again." * 40
    body = PARROT if cut == "end" else talks
    (article,) = serve_corpus(("Parrot", body))
    chunk = multihop_rag.chunks()[0 if cut == "end" else 1]
    own = task_of(article).documents["Parrot"].split("\n")

    mapped, _ = multihop_rag.line_map(task_of(article), [chunk])

    _, lines = lcebg.render_chunks([dataclasses.asdict(chunk)])
    (cut_line,) = [i for i, line in enumerate(lines) if "�" in line]
    (target,) = mapped[cut_line]
    assert "🦜" in own[target]


def test_a_chunk_of_an_article_not_in_the_task_maps_past_its_lines_once_per_line(
    serve_corpus,
):
    _, other = serve_corpus(("Harbour", HARBOUR), ("Other", "One. Two."))
    task = task_of(other)
    first, second, _ = multihop_rag.chunks()

    mapped, in_task = multihop_rag.line_map(task, [first, second])

    past = len(task.documents["Other"].split("\n"))
    assert in_task == set()
    assert all(target >= past for targets in mapped for target in targets)
    first_lines = {t for (t,) in mapped[1 : len(first.lines) + 1]}
    second_lines = {t for (t,) in mapped[len(first.lines) + 2 :]}
    assert len(first_lines & second_lines) == 4
    assert mapped[0] == mapped[len(first.lines) + 1] == [past]
    assert len({t for targets in mapped for t in targets}) == 1 + 40


def test_a_same_titled_copys_lines_map_to_the_tasks_lines_of_the_same_text(
    serve_corpus,
):
    kept, _ = serve_corpus(
        ("Harbour", HARBOUR),
        ("Harbour", "Sentence 2 tells of the harbour. A different ending."),
    )
    task = task_of(kept)
    own = task.documents["Harbour"].split("\n")
    *_, copy_chunk = multihop_rag.chunks()

    mapped, in_task = multihop_rag.line_map(task, [copy_chunk])

    past = len(own)
    assert copy_chunk.body_lines == (
        "Sentence 2 tells of the harbour.",
        "A different ending.",
    )
    assert mapped == [[past], [2], [past + 1]]
    assert own[2] == "Sentence 2 tells of the harbour."
    assert in_task == set()


def test_the_reply_cites_rag_lines_and_the_parse_gives_the_tasks_own(
    precompute_llm_rag, judge_replies, tmp_path
):
    task = chip_task()
    precompute_llm_rag(tmp_path)
    rag = multihop_rag.retrieved(task, 3, EMBEDDER, tmp_path)
    (tmp_path / "rag.json").write_text(json.dumps(rag), encoding="utf-8")
    ranges = [{"start": 1, "end": 2}, {"start": 8, "end": 8}, {"start": 90, "end": 99}]
    judge_replies(json.dumps({"ranges": ranges}))

    parsed = json.loads(multihop_rag.parse(task, "Delta Co (lines 1-2, 8)", tmp_path))

    assert parsed == {
        "answer": "Delta Co (lines 1-2, 8)",
        "lines": [13, 14, 20],
        "rag_lines": [1, 2, 8],
    }
    assert benchmark.parsed_answer(json.dumps(parsed)).lines == [13, 14, 20]


def test_the_scorer_scores_the_mapped_lines_against_the_tasks_gold(
    precompute_llm_rag, judge_replies, tmp_path
):
    task = chip_task()
    precompute_llm_rag(tmp_path)
    rag = multihop_rag.retrieved(task, 3, EMBEDDER, tmp_path)
    (tmp_path / "rag.json").write_text(json.dumps(rag), encoding="utf-8")
    judge_replies(
        json.dumps({"ranges": [{"start": 1, "end": 1}, {"start": 8, "end": 8}]})
    )
    parsed = multihop_rag.parse(task, "Delta Co (lines 1, 8)", tmp_path)
    judge_replies(json.dumps({"verdict": "correct"}))

    verdict = benchmark.score(task, parsed)

    assert task.gold["evidence_lines"] == [5, 13]
    assert verdict.metrics == {
        "ans": 1,
        "evid": 0,
        "joint": 0,
        "citation_recall": 0.5,
        "citation_precision": 0.5,
        "citation_f1": 0.5,
    }


def test_recall_counts_gold_lines_in_the_haystack_and_lc_ebgs_needles(
    precompute_llm_rag, fake_embedder, tmp_path
):
    task = chip_task()
    precompute_llm_rag(tmp_path)

    one, everything = multihop_rag.recall([task], [1, 6], EMBEDDER, tmp_path)

    assert one["gold_line_recall"] == 0.5
    assert one["all_gold_lines"] == 0.0
    assert one["fact_coverage"] == pytest.approx(1 / 3)
    assert one["all_facts"] == 0.0
    assert everything["gold_line_recall"] == 1.0
    assert everything["all_gold_lines"] == 1.0
    assert everything["fact_coverage"] == 1.0
    assert everything["all_facts"] == 1.0
    assert one["median_tokens"] < everything["median_tokens"]
    assert fake_embedder.requests == []


def test_a_vector_missing_from_the_cache_is_refused_and_nothing_is_embedded(
    precompute_llm_rag, fake_embedder, tmp_path
):
    precompute_llm_rag(tmp_path)
    task = dataclasses.replace(chip_task(), question="A question never embedded?")

    with pytest.raises(embeddings.MissingVectors, match="1 of 1 vectors not in"):
        multihop_rag.retrieved(task, 2, EMBEDDER, tmp_path)

    assert fake_embedder.requests == []


def test_no_chunk_vectors_cached_is_refused_naming_how_many_and_where(
    multihop_rag_downloads, fake_embedder, tmp_path
):
    where = tmp_path / "text-embedding-3-large" / "cl100k_base-256-overlap-0.1"

    with pytest.raises(
        embeddings.MissingVectors, match=f"6 of 6 vectors not in {where}"
    ):
        multihop_rag.retrieved(chip_task(), 2, EMBEDDER, tmp_path)

    assert fake_embedder.requests == []


def test_questions_are_embedded_as_lc_ebg_sends_them_in_batches_of_256(
    fake_embedder, tmp_path
):
    questions = ["", "x" * 30_001, *(f"question {n}" for n in range(298))]

    vectors, _ = multihop_rag.query_vectors(questions, EMBEDDER, tmp_path, embed=True)

    first, second = fake_embedder.requests
    assert first["input"][:2] == [" ", "x" * 30_000]
    assert (len(first["input"]), len(second["input"])) == (256, 44)
    assert vectors.shape[0] == 300
    key = hashlib.sha256(b" ").hexdigest()
    assert (tmp_path / "text-embedding-3-large" / "queries" / f"{key}.npy").exists()
