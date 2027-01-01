"""Application services for multimodal ingestion and evidence retrieval."""
from itertools import islice
import uuid
from pathlib import Path

from rag_compass.chunking import iter_chunk_pages
from rag_compass.config import Settings
from rag_compass.embeddings import Embedder
from rag_compass.evidence import assess_evidence_sufficiency, validate_citation_references
from rag_compass.multimodal_ingestion import VisionDescriber, extract_multimodal_pdf
from rag_compass.query_planning import AdaptiveQueryPlanner
from rag_compass.retrieval import HybridRetriever, reciprocal_rank_fusion
from rag_compass.storage import SQLiteStore


class DocumentService:
    def __init__(self, settings: Settings, store: SQLiteStore, embedder: Embedder) -> None:
        self.settings, self.store, self.embedder = settings, store, embedder
        self.vision = (
            VisionDescriber(settings.openai_compatible_base_url, settings.vision_model,
                            settings.openai_compatible_api_key)
            if settings.vision_model and settings.openai_compatible_base_url else None
        )

    def ingest_pdf(self, filename: str, data: bytes | Path) -> dict:
        page_count, elements = extract_multimodal_pdf(
            data, self.settings.asset_dir, self.settings.max_pdf_pages, self.vision
        )
        text_pages = (
            (element.page_number, element.text)
            for element in elements if element.modality == "text"
        )
        batch_size = max(1, self.settings.embedding_batch_size)

        def prepared_items():
            for chunk in iter_chunk_pages(
                text_pages, self.settings.chunk_size, self.settings.chunk_overlap
            ):
                yield {
                    "text": chunk.text,
                    "page_number": chunk.page_number,
                    "modality": "text",
                    "metadata": {"chunk_index": chunk.chunk_index},
                    "asset_path": None,
                }
            for element in elements:
                if element.modality in {"table", "image"}:
                    yield {
                        "text": element.text,
                        "page_number": element.page_number,
                        "modality": element.modality,
                        "metadata": element.metadata,
                        "asset_path": element.asset_path,
                    }

        def embedded_items():
            prepared = iter(prepared_items())
            chunk_index = 0
            while batch := list(islice(prepared, batch_size)):
                texts = [item["text"] for item in batch]
                vectors = self.embedder.embed(texts)
                if len(vectors) != len(texts):
                    raise RuntimeError(
                        "Embedding provider returned an unexpected number of vectors."
                    )
                for item, vector in zip(batch, vectors, strict=True):
                    yield {
                        "chunk_id": str(uuid.uuid4()),
                        "page_number": item["page_number"],
                        "chunk_index": chunk_index,
                        "text": item["text"],
                        "embedding": vector.astype(float).tolist(),
                        "modality": item["modality"],
                        "metadata": item["metadata"],
                        "asset_path": item["asset_path"],
                    }
                    chunk_index += 1

        document_id = str(uuid.uuid4())
        filename = Path(filename).name
        try:
            chunk_count = self.store.add_document_stream(
                document_id, filename, page_count, embedded_items(), batch_size=batch_size
            )
        except Exception:
            # Figure assets are uniquely named for this ingestion; remove them if the
            # corresponding database transaction cannot be committed.
            for element in elements:
                if element.asset_path and Path(element.asset_path).name == element.asset_path:
                    (self.settings.asset_dir / element.asset_path).unlink(missing_ok=True)
            raise

        if chunk_count == 0:
            raise ValueError("No searchable evidence was extracted from the PDF.")

        modality_counts = {"text": 0, "table": 0, "image": 0}
        for item in self.store.get_chunks([document_id]):
            modality_counts[item["modality"]] = modality_counts.get(item["modality"], 0) + 1
        return {
            "document_id": document_id, "filename": filename,
            "page_count": page_count, "chunk_count": chunk_count, "status": "indexed",
            "modality_counts": modality_counts,
        }


class QueryService:
    def __init__(
        self, store: SQLiteStore, embedder: Embedder, generator,
        default_top_k: int = 5, candidate_limit: int = 100,
    ) -> None:
        self.store, self.retriever, self.generator = store, HybridRetriever(embedder), generator
        self.planner = AdaptiveQueryPlanner(
            rewriter=getattr(generator, "rewrite_queries", None),
            classifier=getattr(generator, "classify_scope", None),
        )
        self.default_top_k, self.candidate_limit = default_top_k, candidate_limit

    def answer(self, question: str, document_ids: list[str] | None, top_k: int) -> dict:
        chunks = self.store.get_chunks(document_ids)
        count = len({item["document_id"] for item in chunks})
        plan = self.planner.plan(question, count)
        ranked, stats_list, candidates = [], [], {}
        for query in plan.queries:
            results, stats = self.retriever.search(
                query, chunks, top_k=max(top_k or self.default_top_k, self.candidate_limit),
                candidate_limit=self.candidate_limit,
            )
            ranked.append([item["chunk_id"] for item in results])
            stats_list.append(stats)
            candidates.update({item["chunk_id"]: item for item in results})
        fused = reciprocal_rank_fusion(ranked)
        ids = sorted(fused, key=fused.get, reverse=True)[:top_k or self.default_top_k]
        results = []
        for chunk_id in ids:
            item = candidates[chunk_id].copy()
            item["score"] = float(fused[chunk_id])
            results.append(item)
        lexical_total = max((s["lexical_candidates"] for s in stats_list), default=0)
        sufficiency, sufficiency_reason = assess_evidence_sufficiency(
            results, plan.complexity, lexical_total
        )
        answer = (
            self.generator.generate(question, results)
            if results else "I could not find supporting evidence in the indexed documents."
        )
        answer, citation_stats = validate_citation_references(
            answer, {item["chunk_id"] for item in results}
        )
        if sufficiency == "partial":
            answer = (
                "The retrieved evidence is incomplete for this multi-document question. "
                + answer
            )
        evidence = [{
            "chunk_id": item["chunk_id"], "document_id": item["document_id"],
            "filename": item["filename"], "page_number": item["page_number"],
            "text": item["text"], "score": item["score"],
            "lexical_rank": item.get("lexical_rank"), "dense_rank": item.get("dense_rank"),
            "modality": item.get("modality", "text"), "metadata": item.get("metadata", {}),
            "asset_url": f"/api/v1/assets/{item['asset_path']}" if item.get("asset_path") else None,
        } for item in results]
        return {
            "answer": answer, "generation_mode": self.generator.__class__.__name__,
            "evidence": evidence,
            "retrieval_trace": {
                **plan.as_trace(), "indexed_chunks": len(chunks),
                "returned_evidence": len(evidence),
                "retrieval_calls": len(plan.queries) if chunks else 0,
                "lexical_candidates": lexical_total,
                "dense_candidates": max(
                    (s["dense_candidates"] for s in stats_list), default=0
                ),
                "modalities_retrieved": ",".join(sorted({e["modality"] for e in evidence})),
                "evidence_sufficiency": sufficiency,
                "evidence_sufficiency_reason": sufficiency_reason,
                **citation_stats,
                "fusion": "reciprocal_rank_fusion",
            },
        }
