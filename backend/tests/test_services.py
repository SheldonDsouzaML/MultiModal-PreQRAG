from rag_compass.embeddings import FakeEmbedder
from rag_compass.multimodal_ingestion import EvidenceElement
from rag_compass.services import DocumentService, QueryService
from rag_compass.storage import SQLiteStore


def test_document_service_indexes_page_aware_chunks(tmp_path, monkeypatch, test_settings):
    monkeypatch.setattr(
        "rag_compass.services.extract_multimodal_pdf",
        lambda data, asset_dir, max_pages, vision: (2, [
            EvidenceElement(
                "The first page describes gradient descent and optimization.", 1, "text", {}
            ),
            EvidenceElement(
                "The second page describes evaluation metrics and results.", 2, "text", {}
            ),
        ]),
    )
    store = SQLiteStore(tmp_path / "service.sqlite3")
    service = DocumentService(test_settings, store, FakeEmbedder())
    result = service.ingest_pdf("research.pdf", b"test pdf bytes")

    assert result["status"] == "indexed"
    assert result["page_count"] == 2
    chunks = store.get_chunks([result["document_id"]])
    assert {chunk["page_number"] for chunk in chunks} == {1, 2}
    assert all(chunk["embedding"] for chunk in chunks)


def test_document_service_embeds_and_persists_in_bounded_batches(
    tmp_path, monkeypatch, test_settings
):
    class TrackingEmbedder:
        def __init__(self):
            self.batch_sizes = []
            self.delegate = FakeEmbedder()

        def embed(self, texts):
            self.batch_sizes.append(len(texts))
            return self.delegate.embed(texts)

    monkeypatch.setattr(
        "rag_compass.services.extract_multimodal_pdf",
        lambda data, asset_dir, max_pages, vision: (1, [
            EvidenceElement("one two three four five six seven eight", 1, "text", {}),
            EvidenceElement("A table of measured results", 1, "table", {"rows": 2}),
            EvidenceElement("A figure showing a trend", 1, "image", {}, "figure.png"),
        ]),
    )
    test_settings.chunk_size = 2
    test_settings.chunk_overlap = 0
    test_settings.embedding_batch_size = 2
    embedder = TrackingEmbedder()
    store = SQLiteStore(tmp_path / "batched.sqlite3")
    result = DocumentService(test_settings, store, embedder).ingest_pdf(
        "batched.pdf", b"test"
    )

    assert embedder.batch_sizes == [2, 2, 2]
    assert result["chunk_count"] == 6
    assert result["modality_counts"] == {"text": 4, "table": 1, "image": 1}
    assert len(store.get_chunks([result["document_id"]])) == 6


class EvidenceOnlyGenerator:
    def generate(self, question, evidence):
        return "Evidence retrieved."


def test_query_service_returns_inspectable_adaptive_plan(tmp_path):
    store = SQLiteStore(tmp_path / "query.sqlite3")
    embedder = FakeEmbedder()
    for document_id, filename, content in [
        ("doc-a", "a.pdf", "Model size affects accuracy and inference latency."),
        ("doc-b", "b.pdf", "Training data quality affects model accuracy."),
    ]:
        vector = embedder.embed([content])[0].astype(float).tolist()
        store.add_document(
            document_id=document_id,
            filename=filename,
            page_count=1,
            chunks=[{
                "chunk_id": f"chunk-{document_id}",
                "page_number": 1,
                "chunk_index": 0,
                "text": content,
                "embedding": vector,
            }],
        )

    service = QueryService(store, embedder, EvidenceOnlyGenerator(), candidate_limit=10)
    response = service.answer(
        "Compare model size and training data impact on accuracy",
        document_ids=None,
        top_k=2,
    )

    trace = response["retrieval_trace"]
    assert trace["query_scope"] == "multi_document"
    assert trace["query_complexity"] == "multi_hop"
    assert trace["retrieval_strategy"] == "deterministic_fallback"
    assert trace["retrieval_calls"] >= 2
    assert response["evidence"]
    assert trace["fusion"] == "reciprocal_rank_fusion"
