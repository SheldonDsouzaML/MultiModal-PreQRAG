import pytest

from rag_compass.storage import SQLiteStore


def test_document_and_chunk_persistence(tmp_path):
    store = SQLiteStore(tmp_path / "store.sqlite3")
    store.add_document(
        "doc-1",
        "example.pdf",
        1,
        [{
            "chunk_id": "chunk-1",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Example evidence",
            "embedding": [0.1, 0.2],
        }],
    )
    assert store.list_documents()[0]["chunk_count"] == 1
    chunks = store.get_chunks()
    assert chunks[0]["text"] == "Example evidence"
    assert chunks[0]["embedding"] == [0.1, 0.2]
    assert store.delete_document("doc-1") is True
    assert store.get_chunks() == []


def test_streaming_insert_rolls_back_document_when_iterator_fails(tmp_path):
    store = SQLiteStore(tmp_path / "atomic.sqlite3")

    def failing_chunks():
        yield {
            "chunk_id": "chunk-before-error",
            "page_number": 1,
            "chunk_index": 0,
            "text": "First chunk",
            "embedding": [0.1, 0.2],
        }
        raise RuntimeError("simulated embedding failure")

    with pytest.raises(RuntimeError, match="simulated embedding failure"):
        store.add_document_stream(
            "doc-failed", "failed.pdf", 1, failing_chunks(), batch_size=1
        )

    assert store.list_documents() == []
    assert store.get_chunks() == []
