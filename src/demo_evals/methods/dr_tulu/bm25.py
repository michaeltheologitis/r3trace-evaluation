"""BM25 search as pyserini's ``LuceneSearcher`` does it over an index pyserini builds
with its defaults, the search dr-agent's ``BM25Searcher`` runs
(``dr_agent/mcp_backend/local/search/bm25_retriever.py``), in Python: pyserini's Lucene
searcher needs Java and imports torch, several GB with CUDA, so it stands in for it.

- **Analysis**, Anserini's ``DefaultEnglishAnalyzer``: Lucene's ``StandardTokenizer``
  (Unicode word segmentation, UAX #29, here the ``regex`` module's ``WORD`` mode: a
  token for each word with a letter or digit and each emoji), then
  ``EnglishPossessiveFilter``, ``LowerCaseFilter``, ``StopFilter`` with Lucene's 33
  English stop words and ``PorterStemFilter`` (NLTK's Porter stemmer with Martin
  Porter's extensions, which stems as Lucene's does).
- **Scoring**, Lucene's ``BM25Similarity`` at pyserini's k1 0.9 and b 0.4, in float32 as
  Lucene computes it, each document's length encoded as Lucene stores it in its norm
  (``SmallFloat.intToByte4``) and the clause scores summed in float64, as Lucene's
  ``BooleanScorer`` sums them. The query is Anserini's ``BagOfWordsQueryGenerator``'s:
  each of its terms once, boosted by how often it occurs.
- **Ranking**, Anserini's ``SimpleSearcher``'s: by score, then by docid, of the
  documents holding a query term, each score rounded to 4 decimals as its
  ``ScoreTiesAdjusterReranker`` gives it.

Checked against Anserini 2.3.0 (pyserini 2.4.0's jar), 2026-11-22: over MultiHop-RAG's
6,296 chunks, with front matter, and its 2,556 questions, it gave Anserini's terms for
all but 1 of the 8,852 texts (a "♬" Anserini keeps as an emoji) and its top 50, in
order, for every question, each score within 0.0001.
"""

import collections
import dataclasses
import functools
import json
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import regex
import scipy.sparse
from nltk.stem.porter import PorterStemmer

K1 = np.float32(0.9)
B = np.float32(0.4)
SCORE_DIGITS = 4
WORD_BREAKS = regex.compile(r"\b", regex.WORD | regex.V1)
EMOJI = regex.compile(r"\p{Extended_Pictographic}|\p{Regional_Indicator}{2}")
QUOTE_EDGES = "'‘’"
POSSESSIVE_MARKS = ("'", "’", "＇")
POSSESSIVE_ENDS = "sS"
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "if",
        "in",
        "into",
        "is",
        "it",
        "no",
        "not",
        "of",
        "on",
        "or",
        "such",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "will",
        "with",
    ]
)
# Lucene's SmallFloat.intToByte4: lengths below FREE_LENGTHS exact, the rest in 4 bits.
FREE_LENGTHS = 24
SIGNIFICANT_BITS = 4
MANTISSA_MASK = 0x07
NORMS = 256
DOCIDS, TERMS, FREQUENCIES, NORMS_FILE = (
    "docids.json",
    "terms.json",
    "frequencies.npz",
    "norms.npy",
)


@dataclasses.dataclass(frozen=True)
class Index:
    """A BM25 index: each document's id, in the order given; each term's row;
    ``frequencies``, each term's count in each document, terms by documents; and each
    document's ``norms``, its length as Lucene encodes it."""

    docids: list[str]
    terms: dict[str, int]
    frequencies: scipy.sparse.csr_matrix
    norms: np.ndarray

    @functools.cached_property
    def inverse_norms(self) -> np.ndarray:
        """Each document's ``1 / (k1 * (1 - b + b * length / average length))``, as
        Lucene's ``BM25Similarity`` caches it for each norm, in float32."""
        lengths = np.array([_length(norm) for norm in range(NORMS)], dtype=np.float32)
        decoded = lengths[self.norms]
        average = np.float32(decoded.size and self.total_length / decoded.size)
        cache = np.float32(1) / (K1 * ((np.float32(1) - B) + B * lengths / average))
        return cache[self.norms]

    @functools.cached_property
    def total_length(self) -> int:
        return int(self.frequencies.sum())

    @functools.cached_property
    def docid_order(self) -> np.ndarray:
        """Each document's place among the ids in string order, the tie-break."""
        order = np.empty(len(self.docids), dtype=np.int64)
        order[np.argsort(np.array(self.docids, dtype=object), kind="stable")] = (
            np.arange(len(self.docids))
        )
        return order


def analyzed(text: str) -> list[str]:
    """``text``'s terms, as Anserini's ``DefaultEnglishAnalyzer`` gives them."""
    terms = []
    for word in WORD_BREAKS.split(text):
        word = word.strip()
        if not _has_letter_or_digit(word):
            if EMOJI.search(word):
                terms.append(word)
            continue
        word = word.strip(QUOTE_EDGES)
        if word[-1:] in POSSESSIVE_ENDS and word[-2:-1] in POSSESSIVE_MARKS:
            word = word[:-2]
        word = word.lower()
        if word and word not in STOP_WORDS:
            terms.append(_stem(word))
    return terms


def _has_letter_or_digit(word: str) -> bool:
    return any(char.isalpha() or char.isdecimal() for char in word)


@functools.cache
def _stem(word: str) -> str:
    return _stemmer().stem(word, to_lowercase=False)


@functools.cache
def _stemmer() -> PorterStemmer:
    return PorterStemmer(mode=PorterStemmer.MARTIN_EXTENSIONS)


def build(docids: Iterable[str], texts: Iterable[str]) -> Index:
    """The index of the documents ``texts``, of ids ``docids``, in that order."""
    ids, terms, rows, columns, counts, norms = [], {}, [], [], [], []
    for column, (docid, text) in enumerate(zip(docids, texts, strict=True)):
        ids.append(docid)
        found = collections.Counter(analyzed(text))
        for term, count in found.items():
            rows.append(terms.setdefault(term, len(terms)))
            columns.append(column)
            counts.append(count)
        norms.append(_norm(sum(found.values())))
    frequencies = scipy.sparse.csr_matrix(
        (np.array(counts, dtype=np.float32), (rows, columns)),
        shape=(len(terms), len(ids)),
    )
    return Index(ids, terms, frequencies, np.array(norms, dtype=np.uint8))


def search(index: Index, query: str, k: int) -> list[tuple[str, float]]:
    """The ``k`` best documents of ``index`` for ``query``, each its id and score;
    refused for a ``k`` below 1, as Lucene refuses it."""
    if k < 1:
        raise ValueError(f"k must be at least 1, not {k}")
    documents = len(index.docids)
    totals = np.zeros(documents, dtype=np.float64)
    matched = np.zeros(documents, dtype=bool)
    for term, count in collections.Counter(analyzed(query)).items():
        row = index.terms.get(term)
        if row is None:
            continue
        start, end = index.frequencies.indptr[row : row + 2]
        holding = index.frequencies.indices[start:end]
        frequency = index.frequencies.data[start:end]
        weight = np.float32(count) * _idf(documents, end - start)
        normalized = np.float32(1) + frequency * index.inverse_norms[holding]
        totals[holding] += weight - weight / normalized
        matched[holding] = True
    candidates = np.flatnonzero(matched)
    scores = totals[candidates].astype(np.float32)
    order = np.lexsort((index.docid_order[candidates], -scores))[:k]
    return [
        (index.docids[candidates[i]], round(float(scores[i]), SCORE_DIGITS))
        for i in order
    ]


def _idf(documents: int, holding: int) -> np.float32:
    """Lucene's BM25 idf, computed in double and kept as a float."""
    return np.float32(math.log(1 + (documents - holding + 0.5) / (holding + 0.5)))


def _norm(length: int) -> int:
    """``length`` as Lucene's ``SmallFloat.intToByte4`` encodes it."""
    if length < FREE_LENGTHS:
        return length
    return FREE_LENGTHS + _int4(length - FREE_LENGTHS)


def _length(norm: int) -> int:
    """The length Lucene's ``SmallFloat.byte4ToInt`` decodes ``norm`` to."""
    if norm < FREE_LENGTHS:
        return norm
    encoded = norm - FREE_LENGTHS
    shift = (encoded >> 3) - 1
    mantissa = encoded & MANTISSA_MASK
    return FREE_LENGTHS + (mantissa if shift < 0 else (mantissa | 0x08) << shift)


def _int4(value: int) -> int:
    """Lucene's ``SmallFloat.longToInt4``: ``value`` kept to its 4 most significant
    bits."""
    bits = value.bit_length()
    if bits < SIGNIFICANT_BITS:
        return value
    shift = bits - SIGNIFICANT_BITS
    return ((value >> shift) & MANTISSA_MASK) | ((shift + 1) << 3)


def save(index: Index, folder: Path) -> None:
    """Writes ``index`` to ``folder``, which it makes."""
    folder.mkdir(parents=True)
    (folder / DOCIDS).write_text(json.dumps(index.docids), encoding="utf-8")
    (folder / TERMS).write_text(
        json.dumps(sorted(index.terms, key=index.terms.get), ensure_ascii=False),
        encoding="utf-8",
    )
    scipy.sparse.save_npz(folder / FREQUENCIES, index.frequencies)
    np.save(folder / NORMS_FILE, index.norms)


def load(folder: Path) -> Index:
    """The index :func:`save` wrote to ``folder``."""
    terms = json.loads((folder / TERMS).read_text(encoding="utf-8"))
    return Index(
        docids=json.loads((folder / DOCIDS).read_text(encoding="utf-8")),
        terms={term: row for row, term in enumerate(terms)},
        frequencies=scipy.sparse.load_npz(folder / FREQUENCIES).tocsr(),
        norms=np.load(folder / NORMS_FILE),
    )
