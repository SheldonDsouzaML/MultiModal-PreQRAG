"""Optional cross-encoder reranking stage used by the PreQRAG pipeline."""

from typing import Protocol


class Reranker(Protocol):
    def rerank(self, question: str, candidates: list[dict], top_k: int) -> list[dict]: ...


class CrossEncoderReranker:
    """Lazy cross-encoder reranker; weights load only when the first query runs."""

    def __init__(self, model_name: str) -> None:
        if not model_name.strip():
            raise ValueError("A cross-encoder model name is required.")
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    'Install the reranker extra with: pip install -e ".[rerank]"'
                ) from exc
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, question: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        pairs = [[question, item["text"]] for item in candidates]
        scores = self._load().predict(pairs, show_progress_bar=False)
        ranked = []
        for item, score in zip(candidates, scores, strict=True):
            enriched = item.copy()
            enriched["rerank_score"] = float(score)
            ranked.append(enriched)
        ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
        return ranked[:top_k]
