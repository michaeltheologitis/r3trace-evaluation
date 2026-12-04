import pytest

from demo_evals.methods.dr_tulu import bm25

# Each value below is what Anserini 2.3.0 (pyserini 2.4.0's jar) gave for the same
# input: DefaultEnglishAnalyzer's terms, SimpleSearcher's hits and scores at k1 0.9 and
# b 0.4 over an index of DOCUMENTS built as pyserini builds one, and Lucene's
# SmallFloat norms.
DOCUMENTS = {
    "d1": "Delta Co expects its new chip to ship to customers in 2024. Chips, chips and "
    "more chips.",
    "d2": "Alpha Corp's factory in Ohio will employ 500 people; the company's chip "
    "plant opens in 2024.",
    "d3": "Beta Inc said its chief executive will step down in December.",
    "b": "Gamma reported record revenue.",
    "a": "Gamma reported record revenue.",
}


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        (
            "The company's U.S. sales rose 3.5% — don't 'em ❤️ e-mail RUNNING runs ran",
            [
                *("compani", "u.", "sale", "rose", "3.5", "don't", "em", "❤️"),
                *("e", "mail", "run", "run", "ran"),
            ],
        ),
        (
            "Ünïcode café's naïve 1,000.50 x_y 'quoted' rock'n'roll 日本語 🇺🇸 ½",
            [
                *("ünïcode", "café", "naïv", "1,000.50", "x_y", "quot", "rock'n'rol"),
                *("日", "本", "語", "🇺🇸"),
            ],
        ),
    ],
)
def test_text_is_analyzed_as_anserinis_default_english_analyzer(text, terms):
    assert bm25.analyzed(text) == terms


def index():
    return bm25.build(DOCUMENTS, DOCUMENTS.values())


@pytest.mark.parametrize(
    ("query", "hits"),
    [
        ("Which company's new chip ships in 2024?", [("d1", 2.4266), ("d2", 1.5272)]),
        ("chip chip Ohio", [("d2", 1.5272), ("d1", 1.3741)]),
        ("Gamma revenue", [("a", 1.0231), ("b", 1.0231)]),
    ],
)
def test_search_ranks_and_scores_as_pyserinis_lucene_searcher(query, hits):
    assert bm25.search(index(), query, 10) == hits


def test_only_the_k_best_documents_holding_a_query_term_are_hits():
    assert bm25.search(index(), "Gamma chip", 3) == [
        ("d1", 0.687),
        ("a", 0.5115),
        ("b", 0.5115),
    ]
    assert bm25.search(index(), "nothing matches", 10) == []


@pytest.mark.parametrize("k", [0, -1])
def test_fewer_than_one_hit_is_refused(k):
    with pytest.raises(ValueError, match="k must be at least 1"):
        bm25.search(index(), "chip", k)


@pytest.mark.parametrize(
    ("length", "norm", "decoded"),
    [
        (0, 0, 0),
        (23, 23, 23),
        (24, 24, 24),
        (40, 40, 40),
        (100, 57, 96),
        (180, 65, 168),
        (184, 66, 184),
        (256, 70, 248),
        (1000, 87, 984),
    ],
)
def test_lengths_are_stored_as_lucenes_norms(length, norm, decoded):
    assert bm25._norm(length) == norm
    assert bm25._length(norm) == decoded


def test_a_saved_index_loads_to_the_same_search(tmp_path):
    bm25.save(index(), tmp_path / "index")

    loaded = bm25.load(tmp_path / "index")

    for query in ("chip chip Ohio", "Gamma revenue", "December executive"):
        assert bm25.search(loaded, query, 10) == bm25.search(index(), query, 10)
