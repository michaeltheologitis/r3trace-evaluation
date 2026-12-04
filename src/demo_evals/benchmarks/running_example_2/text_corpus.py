"""Saves r3trace's text of running-example-2's corpus, so runs needn't re-read its PDFs.

    uv run --no-sync python -m demo_evals.benchmarks.running_example_2.text_corpus

Each file a walk of ``corpus/`` beside this module reads becomes
``corpus-text/<its path>.txt`` beside it, the text ``r3trace.read_documents`` gives it; a
file r3trace drops (no text) gets none. Rebuilt from scratch each time; the benchmark reads
``corpus-text/``.
"""

import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import r3trace
import structlog
from r3trace.documents import TEXT_SUFFIXES

FOLDER = Path(__file__).parent

log = structlog.get_logger()


def walked(corpus: Path, path: Path) -> bool:
    """Whether read_documents(corpus) reads path, as its docstring says: one of its
    suffixes, not a lock file, nothing hidden or under __MACOSX."""
    parts = path.relative_to(corpus).parts
    return (
        path.name.lower().endswith(tuple(TEXT_SUFFIXES))
        and not path.name.startswith("~$")
        and not any(part.startswith(".") or part == "__MACOSX" for part in parts)
    )


def extract(path: Path, out: Path) -> bool:
    texts = list(r3trace.read_documents(path).values())
    if texts:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(texts[0], encoding="utf-8", newline="")
    return bool(texts)


def main() -> None:
    corpus, done, building = (
        FOLDER / "corpus",
        FOLDER / "corpus-text",
        FOLDER / "corpus-text.partial",
    )
    files = [p for p in corpus.rglob("*") if p.is_file()]
    read = sorted(
        (p for p in files if walked(corpus, p)),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir()
    outs = [building / f"{p.relative_to(corpus)}.txt" for p in read]
    with ProcessPoolExecutor() as pool:
        kept = list(pool.map(extract, read, outs))
    shutil.rmtree(done, ignore_errors=True)
    building.rename(done)
    not_read = sorted(str(p.relative_to(corpus)) for p in set(files) - set(read))
    dropped = sorted(str(p.relative_to(corpus)) for p, k in zip(read, kept) if not k)
    log.info("not_read", count=len(not_read), files=not_read)
    log.info("dropped", count=len(dropped), files=dropped)
    log.info("built", out=str(done), files=len(files), documents=sum(kept))


if __name__ == "__main__":
    main()
