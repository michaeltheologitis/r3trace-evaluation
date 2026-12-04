"""LC-EBG's chunking of the MultiHop-RAG corpus, vendored: the 256-token windows of
each article's body that llm-rag ranks, as dr-tulu's search index.

Copied from llm-rag's copy (``demo_evals.methods.llm_rag.multihop_rag_lcebg``), not
imported, so that each method's code for a benchmark stands alone; it is from
https://github.com/debobanerjee/LC-EBG at commit
2c7ba814daeee2d7cda2627096db1166c54f8a5c, ``multidocument_qa/multihop_rag/
embed_and_rank.py``: ``chunk_tokens``'s loop, as ``chunk_windows``, and
``build_chunks``, its ``tokens256`` chunker only, each chunk with its token window.
Reformatted by ruff.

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

COMMIT = "2c7ba814daeee2d7cda2627096db1166c54f8a5c"
ENCODING = "cl100k_base"
TARGET_TOKENS = 256
OVERLAP = 0.1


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
