"""LC-EBG's MultiHop-RAG retrieval, vendored: the corpus's chunking, the embedding
batches' clean-up and normalisation, the ranking, the RAG haystack's layout, and the
match of a gold fact to the chunks holding it.

Copied from https://github.com/debobanerjee/LC-EBG at commit
2c7ba814daeee2d7cda2627096db1166c54f8a5c, ``multidocument_qa/multihop_rag/``:
``embed_and_rank.py`` (``chunk_tokens``'s loop, ``build_chunks``, ``embed_texts``'s
batch size, input clean-up and normalisation, ``normalize_for_match``,
``find_gold_chunk_ids``), ``build_rag_haystack.py`` (``render_chunks`` and the ranking
of ``build_per_query``) and ``build_haystack.py`` (``split_into_lines``). Changes,
none to what they compute: ``chunk_tokens``'s loop is ``chunk_windows``, which
``build_chunks`` uses in its place, so a chunk also carries its token window;
``build_chunks`` has the ``tokens256`` chunker only; the embedding call itself is the
caller's, through litellm, so any embedder can be used; reformatted by ruff.

MIT License

Copyright (c) 2026 Debopriyo Banerjee

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import re

import numpy as np

COMMIT = "2c7ba814daeee2d7cda2627096db1166c54f8a5c"
ENCODING = "cl100k_base"
TARGET_TOKENS = 256
OVERLAP = 0.1
BATCH_SIZE = 256
MAX_INPUT_CHARS = 30000

SENT_SPLIT_RE = re.compile(r"(?<=[\.\?\!])\s+(?=[A-Z0-9\"\'])")


def split_into_lines(body: str) -> list[str]:
    body = body.replace("\r", " ")
    body = re.sub(r"\n{2,}", "\n", body)
    out = []
    for paragraph in body.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for s in SENT_SPLIT_RE.split(paragraph):
            s = s.strip()
            if s:
                out.append(s)
    return out


def chunk_windows(
    n_ids: int, target_tokens: int = TARGET_TOKENS, overlap: float = OVERLAP
) -> list[tuple[int, int]]:
    """The token windows ``chunk_tokens`` cuts ``n_ids`` token ids into, as
    ``ids[start:end]``: 256-token windows with 10% overlap on raw token ids (matches
    the MultiHop-RAG paper's ``SentenceSplitter(chunk_size=256)`` setting closely
    enough for retrieval-rank comparison)."""
    if not n_ids:
        return []
    step = max(1, int(target_tokens * (1.0 - overlap)))
    out = []
    i = 0
    while i < n_ids:
        out.append((i, min(i + target_tokens, n_ids)))
        if i + target_tokens >= n_ids:
            break
        i += step
    return out


def build_chunks(corpus: list[dict], encoder) -> list[dict]:
    """Return list of {chunk_id, doc_idx, title, text, tokens}, ``tokens`` the
    window of the body's token ids the chunk is."""
    chunks: list[dict] = []
    for doc_idx, doc in enumerate(corpus):
        body = doc.get("body", "") or ""
        ids = encoder.encode(body)
        for start, end in chunk_windows(len(ids)):
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "doc_idx": doc_idx,
                    "title": doc["title"],
                    "text": encoder.decode(ids[start:end]),
                    "tokens": (start, end),
                }
            )
    return chunks


def clean_batch(batch: list[str]) -> list[str]:
    """``batch`` as ``embed_texts`` sends it: an empty text as a space, every text
    cut to ``MAX_INPUT_CHARS`` characters."""
    # OpenAI replaces empty strings with a single space silently in some
    # SDKs; do it ourselves to avoid surprises.
    batch = [t if t.strip() else " " for t in batch]
    # Truncate to 8192 tokens (the model's input cap) by characters as a
    # cheap safeguard; sentence/256-token chunks are well below this.
    return [t[:MAX_INPUT_CHARS] for t in batch]


def normalized(vecs: np.ndarray) -> np.ndarray:
    """``vecs`` as float32, L2-normalized so cosine sim becomes a plain dot
    product later."""
    vecs = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def ranked(
    chunk_emb: np.ndarray, query_vec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The chunk ids by descending cosine similarity to the query, and each chunk's
    similarity, both normalized, as ``build_per_query`` ranks them."""
    sims = chunk_emb @ query_vec
    order = np.argsort(-sims)
    return order, sims


def render_chunks(chunks_top: list[dict]) -> tuple[str, list[str]]:
    """Concatenate retrieved chunks into a sentence-per-line numbered context.

    Each retrieved chunk gets a one-line header ``[CHUNK rank|title]`` so the
    model sees explicit chunk boundaries.
    """
    raw_lines: list[str] = []
    for rank, ch in enumerate(chunks_top, start=1):
        raw_lines.append(f"[CHUNK {rank} | {ch['title']}]")
        raw_lines.extend(split_into_lines(ch["text"]))
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(raw_lines))
    return numbered, raw_lines


def normalize_for_match(s: str) -> str:
    """Match the MultiHop-RAG ``retrieval_evaluate.py`` normalization:
    strip whitespace + newlines so 'fact in chunk' is robust to wrapping."""
    return s.replace(" ", "").replace("\n", "")


def find_gold_chunk_ids(fact: str, chunks_norm: list[str]) -> list[int]:
    """Return all chunk ids whose normalized text contains the fact."""
    f = normalize_for_match(fact)
    if not f:
        return []
    return [i for i, c in enumerate(chunks_norm) if f in c]
