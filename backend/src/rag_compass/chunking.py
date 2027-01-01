"""Page-aware text chunking with deterministic boundaries."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class TextChunk:
    text: str
    page_number: int
    chunk_index: int


def _split_words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def iter_page_chunks(
    page_number: int,
    text: str,
    chunk_size: int = 900,
    overlap: int = 150,
) -> Iterator[TextChunk]:
    """Yield overlapping chunks for one page without retaining the full chunk list."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    words = _split_words(text or "")
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        yield TextChunk(" ".join(window), page_number, start // step)
        if start + chunk_size >= len(words):
            break


def iter_chunk_pages(
    pages: Iterable[tuple[int, str]],
    chunk_size: int = 900,
    overlap: int = 150,
) -> Iterator[TextChunk]:
    """Yield page-aware chunks with a monotonically increasing chunk index."""
    next_index = 0
    for page_number, text in pages:
        for chunk in iter_page_chunks(page_number, text, chunk_size, overlap):
            yield TextChunk(chunk.text, chunk.page_number, next_index)
            next_index += 1


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[TextChunk]:
    """Materialize page-aware chunks for callers that need a list.

    A chunk never crosses a page boundary, so page-level citations remain exact.
    chunk_size and overlap are measured in whitespace-delimited words.
    """
    return list(iter_chunk_pages(pages, chunk_size, overlap))
