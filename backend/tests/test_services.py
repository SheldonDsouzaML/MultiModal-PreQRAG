from rag_compass.embeddings import FakeEmbedder
from rag_compass.multimodal_ingestion import EvidenceElement
from rag_compass.services import DocumentService, QueryService
from rag_compass.storage import SQLiteStore


def test_document_service_indexes_page_aware_chunks(tmp_path, monkeypatch, test_settings):
    monkeypatch.setattr(
        "rag_compass.services.extract_multimodal_pdf",
        lambda data, asset_dir, max_pages, vision, progress_callback=None: (2, [
            EvidenceElement(
                "The first page describes gradient descent and optimization.", 1, "text",
                {"structure": [
                    {"element_id": "p1-e0", "element_type": "paragraph", "reading_order": 0}
                ]},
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
    page_one = next(chunk for chunk in chunks if chunk["page_number"] == 1)
    assert page_one["metadata"]["page_structure"][0]["element_id"] == "p1-e0"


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
    assert trace["retrieval_strategy"] == "rule_based_classification"
    assert trace["retrieval_calls"] >= 2
    assert response["evidence"]
    assert trace["fusion"] == "reciprocal_rank_fusion"

def test_document_service_persists_native_visual_vectors(tmp_path, monkeypatch, test_settings):
    image_path = test_settings.asset_dir / "figure.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(b"fake image bytes")
    monkeypatch.setattr(
        "rag_compass.services.extract_multimodal_pdf",
        lambda data, asset_dir, max_pages, vision, progress_callback=None: (1, [
            EvidenceElement("Page text describes an experiment.", 1, "text", {}),
            EvidenceElement(
                "Figure 1. Experiment results.", 1, "image",
                {"element_id": "p1-figure1", "related_caption_ids": ["p1-e2"]},
                "figure.png",
            ),
        ]),
    )
    from rag_compass.visual_embeddings import FakeVisualEmbedder

    store = SQLiteStore(tmp_path / "visual-service.sqlite3")
    service = DocumentService(test_settings, store, FakeEmbedder(), FakeVisualEmbedder())
    result = service.ingest_pdf("visual-paper.pdf", b"test pdf bytes")
    chunks = store.get_chunks([result["document_id"]])
    figure = next(item for item in chunks if item["modality"] == "image")
    assert len(figure["visual_embedding"]) == 32
    assert result["native_visual_vectors"] == 1
