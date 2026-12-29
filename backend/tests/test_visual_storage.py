from rag_compass.storage import SQLiteStore


def test_visual_vector_round_trips_and_old_rows_remain_compatible(tmp_path):
    store = SQLiteStore(tmp_path / "visual.sqlite3")
    store.add_document("d1", "visual.pdf", 1, [
        {
            "chunk_id": "image-1", "page_number": 1, "chunk_index": 0,
            "text": "Figure on page one", "embedding": [0.1, 0.2],
            "modality": "image", "asset_path": "figure.png",
            "visual_embedding": [0.3, 0.4, 0.5],
            "metadata": {"element_id": "p1-figure1", "related_caption_ids": ["p1-e2"]},
        },
        {
            "chunk_id": "text-1", "page_number": 1, "chunk_index": 1,
            "text": "Page text", "embedding": [0.2, 0.3],
        },
    ])
    chunks = store.get_chunks(["d1"])
    assert chunks[0]["visual_embedding"] == [0.3, 0.4, 0.5]
    assert chunks[0]["metadata"]["related_caption_ids"] == ["p1-e2"]
    assert chunks[1]["visual_embedding"] is None
