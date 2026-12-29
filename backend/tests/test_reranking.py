from rag_compass.reranking import CrossEncoderReranker


def test_cross_encoder_reranks_candidates_and_limits_results():
    class FakeCrossEncoder:
        def predict(self, pairs, show_progress_bar=False):
            assert pairs == [
                ["What is retrieval?", "low relevance passage"],
                ["What is retrieval?", "high relevance passage"],
            ]
            return [0.1, 0.9]

    reranker = CrossEncoderReranker("test-model")
    reranker._model = FakeCrossEncoder()
    candidates = [
        {"chunk_id": "a", "text": "low relevance passage"},
        {"chunk_id": "b", "text": "high relevance passage"},
    ]
    ranked = reranker.rerank("What is retrieval?", candidates, top_k=1)
    assert len(ranked) == 1
    assert ranked[0]["chunk_id"] == "b"
    assert ranked[0]["rerank_score"] == 0.9


def test_cross_encoder_returns_empty_list_for_empty_candidates():
    reranker = CrossEncoderReranker("test-model")
    assert reranker.rerank("question", [], top_k=3) == []
