"""Application services for ingestion, adaptive retrieval and evidence verification."""
import uuid
from pathlib import Path
from collections.abc import Callable

import numpy as np

from rag_compass.chunking import chunk_pages
from rag_compass.config import Settings
from rag_compass.embeddings import Embedder
from rag_compass.evidence import assess_evidence_sufficiency, validate_citation_references
from rag_compass.multimodal_ingestion import VisionDescriber, extract_multimodal_pdf
from rag_compass.query_planning import AdaptiveQueryPlanner
from rag_compass.reranking import Reranker
from rag_compass.retrieval import HybridRetriever, reciprocal_rank_fusion
from rag_compass.storage import SQLiteStore
from rag_compass.verification import ClaimVerifier


def _cosine_rank(query_vector: np.ndarray, candidates: list[dict], vector_key: str) -> list[str]:
    scored = []
    q = np.asarray(query_vector, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    for item in candidates:
        raw = item.get(vector_key)
        if raw is None:
            continue
        vector = np.asarray(raw, dtype=np.float32)
        if vector.shape != q.shape:
            continue
        denominator = q_norm * np.linalg.norm(vector)
        score = float(np.dot(q, vector) / denominator) if denominator else 0.0
        scored.append((item["chunk_id"], score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [chunk_id for chunk_id, _ in scored]


class DocumentService:
    def __init__(
        self, settings: Settings, store: SQLiteStore, embedder: Embedder,
        visual_embedder=None,
    ) -> None:
        self.settings, self.store, self.embedder = settings, store, embedder
        self.visual_embedder = visual_embedder
        self.vision = (
            VisionDescriber(
                settings.openai_compatible_base_url,
                settings.vision_model,
                settings.openai_compatible_api_key,
            )
            if settings.vision_model and settings.openai_compatible_base_url
            else None
        )

    def ingest_pdf(
        self, filename: str, data: bytes | Path,
        progress_callback: Callable[[str, float, int, int, str], None] | None = None,
    ) -> dict:
        def report(stage: str, progress: float, total: int, completed: int, message: str):
            if progress_callback:
                progress_callback(stage, progress, total, completed, message)

        report('extracting', 0.02, 0, 0, 'Opening PDF and extracting page content.')
        page_count, elements = extract_multimodal_pdf(
            data, self.settings.asset_dir, self.settings.max_pdf_pages, self.vision,
            progress_callback=lambda stage, current, total, message: report(
                stage,
                (0.05 + 0.30 * current / max(total, 1))
                if stage == 'extracting'
                else (0.35 + 0.25 * current / max(total, 1)),
                total, current, message,
            ),
        )
        report('chunking', 0.62, page_count, page_count, 'Building searchable evidence passages.')
        page_metadata = {
            element.page_number: element.metadata
            for element in elements if element.modality == "text"
        }
        pages = [(element.page_number, element.text)
                 for element in elements if element.modality == "text"]
        chunks = chunk_pages(
            pages, chunk_size=self.settings.chunk_size, overlap=self.settings.chunk_overlap
        )
        prepared = [{
            "text": chunk.text, "page_number": chunk.page_number, "modality": "text",
            "metadata": {
                "chunk_index": chunk.chunk_index,
                "page_structure": page_metadata.get(chunk.page_number, {}).get(
                    "structure", []
                ),
            },
            "asset_path": None,
        } for chunk in chunks]
        prepared.extend({
            "text": element.text, "page_number": element.page_number,
            "modality": element.modality, "metadata": element.metadata,
            "asset_path": element.asset_path,
        } for element in elements if element.modality in {"table", "image", "caption"})
        if not prepared:
            raise ValueError("No searchable evidence was extracted from the PDF.")

        batch_size = max(1, min(self.settings.embedding_batch_size, 32))
        vectors = []
        total_batches = (len(prepared) + batch_size - 1) // batch_size
        report('embedding', 0.65, page_count, page_count,
               f'Generating embeddings for {len(prepared)} evidence passages.')
        for batch_number, start in enumerate(range(0, len(prepared), batch_size), start=1):
            texts = [item["text"] for item in prepared[start:start + batch_size]]
            batch = self.embedder.embed(texts)
            if len(batch) != len(texts):
                raise RuntimeError("Embedding provider returned an unexpected number of vectors.")
            vectors.extend(batch)
            report('embedding', 0.65 + 0.25 * batch_number / max(total_batches, 1),
                   page_count, page_count,
                   f'Embedded batch {batch_number} of {total_batches}.')

        visual_vectors: dict[int, list[float]] = {}
        if self.visual_embedder is not None:
            image_indices = [
                index for index, item in enumerate(prepared)
                if item["modality"] == "image" and item["asset_path"]
            ]
            image_paths = [self.settings.asset_dir / prepared[index]["asset_path"]
                           for index in image_indices]
            encoded = self.visual_embedder.embed_images(image_paths)
            if len(encoded) != len(image_indices):
                raise RuntimeError("Visual encoder returned an unexpected number of vectors.")
            visual_vectors = {
                index: vector.astype(float).tolist()
                for index, vector in zip(image_indices, encoded, strict=True)
            }

        document_id = str(uuid.uuid4())
        stored = [{
            "chunk_id": str(uuid.uuid4()), "page_number": item["page_number"],
            "chunk_index": index, "text": item["text"],
            "embedding": vector.astype(float).tolist(),
            "visual_embedding": visual_vectors.get(index),
            "modality": item["modality"], "metadata": item["metadata"],
            "asset_path": item["asset_path"],
        } for index, (item, vector) in enumerate(zip(prepared, vectors, strict=True))]
        report('saving', 0.94, page_count, page_count, 'Saving indexed passages to the library.')
        self.store.add_document(document_id, Path(filename).name, page_count, stored)
        report('completed', 1.0, page_count, page_count, 'Document indexing completed.')
        modalities = ("text", "table", "image", "caption")
        return {
            "document_id": document_id, "filename": Path(filename).name,
            "page_count": page_count, "chunk_count": len(stored), "status": "indexed",
            "modality_counts": {
                kind: sum(item["modality"] == kind for item in stored) for kind in modalities
            },
            "native_visual_vectors": len(visual_vectors),
        }


class QueryService:
    def __init__(
        self, store: SQLiteStore, embedder: Embedder, generator,
        default_top_k: int = 3, candidate_limit: int = 100,
        reranker: Reranker | None = None, visual_embedder=None,
        verifier: ClaimVerifier | None = None,
    ) -> None:
        self.store = store
        self.retriever = HybridRetriever(embedder)
        self.generator = generator
        self.reranker = reranker
        self.visual_embedder = visual_embedder
        self.verifier = verifier or ClaimVerifier()
        self.planner = AdaptiveQueryPlanner(
            rewriter=getattr(generator, "rewrite_queries", None),
            classifier=getattr(generator, "classify_scope", None),
        )
        self.default_top_k = default_top_k
        self.candidate_limit = candidate_limit

    def answer(self, question: str, document_ids: list[str] | None, top_k: int) -> dict:
        chunks = self.store.get_chunks(document_ids)
        document_count = len({item["document_id"] for item in chunks})
        plan = self.planner.plan(question, document_count)
        ranked_lists: list[list[str]] = []
        stats_list: list[dict] = []
        candidates: dict[str, dict] = {}
        image_chunks = [item for item in chunks if item["modality"] == "image"]
        visual_calls = 0

        for sparse_query, dense_query in plan.retrieval_pairs:
            results, stats = self.retriever.search(
                question, chunks, top_k=self.candidate_limit,
                candidate_limit=self.candidate_limit,
                lexical_query=sparse_query, dense_query=dense_query,
            )
            ranked_lists.append([item["chunk_id"] for item in results])
            stats_list.append(stats)
            candidates.update({item["chunk_id"]: item for item in results})

            # Native image-text retrieval: query text and stored image pixels occupy
            # the same OpenCLIP embedding space, independent of generated captions.
            if self.visual_embedder is not None and image_chunks:
                query_vector = self.visual_embedder.embed_text(dense_query)
                visual_ids = _cosine_rank(query_vector, image_chunks, "visual_embedding")
                if visual_ids:
                    ranked_lists.append(visual_ids[:self.candidate_limit])
                    candidates.update({
                        item["chunk_id"]: item for item in image_chunks
                        if item["chunk_id"] in set(visual_ids[:self.candidate_limit])
                    })
                    visual_calls += 1

        fused_scores = reciprocal_rank_fusion(ranked_lists)
        candidate_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[
            :self.candidate_limit
        ]
        candidate_items = []
        for chunk_id in candidate_ids:
            item = candidates[chunk_id].copy()
            item["score"] = float(fused_scores[chunk_id])
            candidate_items.append(item)

        final_k = top_k or self.default_top_k
        if self.reranker is not None and candidate_items:
            results = self.reranker.rerank(question, candidate_items, final_k)
            reranking_mode = "cross_encoder"
        else:
            results = candidate_items[:final_k]
            reranking_mode = "rrf_only"

        lexical_total = sum(item["lexical_candidates"] for item in stats_list)
        dense_total = sum(item["dense_candidates"] for item in stats_list)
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
        verification = (
            self.verifier.verify(answer, results)
            if results else {
                "claims": [],
                "claim_count": 0,
                "supported_claims": 0,
                "unverified_claims": 0,
                "unsupported_claims": 0,
                "abstained": False,
                "verification_mode": "not_applicable_no_evidence",
            }
        )
        if verification["abstained"]:
            answer = (
                "I’m unable to provide a reliable answer because none of the generated "
                "claims could be verified against the retrieved evidence. Please inspect "
                "the source passages below."
            )
        elif (
            verification["unsupported_claims"]
            and verification["verification_mode"] == "nli_cross_encoder"
        ):
            answer = (
                "Evidence check warning: some claims were unsupported or contradicted. "
                "Treat the answer as provisional and inspect the claim-level verification."
                + "\n\n" + answer
            )
        if sufficiency == "partial":
            answer = (
                "The retrieved evidence may be incomplete for this multi-document question. "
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
            "evidence": evidence, "claim_verification": verification,
            "retrieval_trace": {
                **plan.as_trace(), "indexed_chunks": len(chunks),
                "returned_evidence": len(evidence),
                "retrieval_calls": len(plan.retrieval_pairs) if chunks else 0,
                "lexical_candidates": lexical_total, "dense_candidates": dense_total,
                "visual_retrieval_calls": visual_calls,
                "native_visual_indexed": sum(
                    item.get("visual_embedding") is not None for item in image_chunks
                ),
                "modalities_retrieved": ",".join(sorted({item["modality"] for item in results})),
                "evidence_sufficiency": sufficiency,
                "evidence_sufficiency_reason": sufficiency_reason,
                "reranking": reranking_mode, "verification_mode": verification["verification_mode"],
                "verified_claims": verification["supported_claims"],
                "unsupported_claims": verification["unsupported_claims"],
                **citation_stats, "fusion": "reciprocal_rank_fusion",
            },
        }
