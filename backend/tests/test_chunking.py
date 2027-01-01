import pytest

from rag_compass.chunking import chunk_pages, iter_chunk_pages


def test_chunks_keep_page_boundaries():
    chunks = chunk_pages([(1, "one two three four"), (2, "five six")], 3, 1)
    assert [chunk.page_number for chunk in chunks] == [1, 1, 2]
    assert chunks[0].text == "one two three"
    assert chunks[1].text == "three four"


def test_chunking_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_pages([(1, "some text")], 10, 10)


def test_empty_pages_are_skipped():
    assert chunk_pages([(1, " "), (2, "hello world")], 10, 0)[0].page_number == 2


def test_lazy_chunk_iterator_matches_list_api():
    pages = [(1, "one two three four five"), (2, "six seven eight")]
    assert list(iter_chunk_pages(iter(pages), 3, 1)) == chunk_pages(pages, 3, 1)
