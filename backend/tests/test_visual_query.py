from rag_compass.embeddings import FakeEmbedder
from rag_compass.services import QueryService
from rag_compass.storage import SQLiteStore


class FakeVisualQueryEncoder:
    def embed_text(self, text):
        return [1.0, 0.0]


class EvidenceGenerator:
    def generate(self, question, evidence):
        return "The source contains a relevant figure."


def test_query_service_fuses_native_visual_candidates(tmp_path):
    store = SQLiteStore(tmp_path / "visual-query.sqlite3")
    text_vector = FakeEmbedder().embed(["unrelated paragraph"])[0].astype(float).tolist()
    store.add_document("d1", "visual.pdf", 1, [
        {
            "chunk_id": "text-chunk", "page_number": 1, "chunk_index": 0,
            "text": "unrelated paragraph", "embedding": text_vector, "modality": "text",
        },
        {
            "chunk_id": "12345678-abcd-1234-abcd-123456789012",
            "page_number": 1, "chunk_index": 1,
            "text": "Figure 1: plotted values", "embedding": text_vector,
            "visual_embedding": [1.0, 0.0], "modality": "image",
            "metadata": {"element_id": "p1-figure1"},
        },
    ])
    service = QueryService(
        store, FakeEmbedder(), EvidenceGenerator(), visual_embedder=FakeVisualQueryEncoder()
    )
    result = service.answer("Find the plotted values", ["d1"], 2)
    assert result["retrieval_trace"]["visual_retrieval_calls"] == 1
    assert any(item["modality"] == "image" for item in result["evidence"])
