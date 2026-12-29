#!/usr/bin/env python3
"""Three-arm benchmark: conventional RAG, PreQRAG text, and multimodal PreQRAG.

JSONL records require question and relevant_chunk_ids. Optional document_ids,
gold_scope, and gold_complexity are supported. Enable --visual to evaluate stored
OpenCLIP vectors (requires the visual extra and matching ingestion configuration).
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from rag_compass.embeddings import FastEmbedder
from rag_compass.evaluation import mean_metrics, retrieval_metrics
from rag_compass.query_planning import AdaptiveQueryPlanner
from rag_compass.retrieval import HybridRetriever, reciprocal_rank_fusion
from rag_compass.reranking import CrossEncoderReranker
from rag_compass.storage import SQLiteStore
from rag_compass.visual_embeddings import OpenCLIPEmbedder


def read_dataset(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not item.get("question") or not item.get("relevant_chunk_ids"):
            raise ValueError(f"Line {line_no} needs question and relevant_chunk_ids.")
        rows.append(item)
    if not rows:
        raise ValueError("No labelled evaluation rows found.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--database", type=Path, default=Path("data/rag_compass.sqlite3"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--visual", action="store_true")
    parser.add_argument("--reranker-model", default="")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")

    store = SQLiteStore(args.database)
    retriever = HybridRetriever(FastEmbedder(args.embedding_model))
    planner = AdaptiveQueryPlanner()
    visual = OpenCLIPEmbedder() if args.visual else None
    reranker = CrossEncoderReranker(args.reranker_model) if args.reranker_model else None
    rows = read_dataset(args.dataset)
    arms = {"conventional_rag": [], "preqrag_text": [], "preqrag_multimodal": []}
    timings = {name: [] for name in arms}
    details = []

    for record in rows:
        chunks = store.get_chunks(record.get("document_ids"))
        gold = record["relevant_chunk_ids"]
        question = record["question"]
        started = perf_counter()
        baseline, _ = retriever.search(
            question, chunks, max(100, args.top_k), max(100, args.top_k)
        )
        if reranker:
            baseline = reranker.rerank(question, baseline, args.top_k)
        else:
            baseline = baseline[:args.top_k]
        timings["conventional_rag"].append(perf_counter() - started)
        arms["conventional_rag"].append(
            retrieval_metrics([x["chunk_id"] for x in baseline], gold, args.top_k)
        )

        plan = planner.plan(question, len({x["document_id"] for x in chunks}))
        started = perf_counter()
        text_lists = []
        for sparse, dense in plan.retrieval_pairs:
            found, _ = retriever.search(
                question, chunks, max(100, args.top_k), max(100, args.top_k),
                lexical_query=sparse, dense_query=dense,
            )
            text_lists.append([x["chunk_id"] for x in found])
        text_scores = reciprocal_rank_fusion(text_lists)
        candidate_ids = sorted(
            text_scores, key=text_scores.get, reverse=True
        )[:max(100, args.top_k)]
        by_id = {item["chunk_id"]: item for item in chunks}
        text_candidates = [by_id[item_id] for item_id in candidate_ids]
        text_candidates = (
            reranker.rerank(question, text_candidates, args.top_k)
            if reranker else text_candidates[:args.top_k]
        )
        text_ids = [item["chunk_id"] for item in text_candidates]
        timings["preqrag_text"].append(perf_counter() - started)
        arms["preqrag_text"].append(retrieval_metrics(text_ids, gold, args.top_k))

        started = perf_counter()
        multimodal_ids = list(text_ids)
        if visual:
            visual_lists = []
            image_chunks = [x for x in chunks if x.get("modality") == "image"]
            for _, dense in plan.retrieval_pairs:
                qvec = visual.embed_text(dense)
                scored = []
                for item in image_chunks:
                    if item.get("visual_embedding") is None:
                        continue
                    vec = np.asarray(item["visual_embedding"], dtype=np.float32)
                    if vec.shape == qvec.shape:
                        scored.append((item["chunk_id"], float(np.dot(qvec, vec))))
                scored.sort(key=lambda pair: pair[1], reverse=True)
                visual_lists.append([chunk_id for chunk_id, _ in scored])
            combined = reciprocal_rank_fusion(text_lists + visual_lists)
            candidate_ids = sorted(
                combined, key=combined.get, reverse=True
            )[:max(100, args.top_k)]
            multimodal_candidates = [
                by_id[item_id] for item_id in candidate_ids if item_id in by_id
            ]
            multimodal_candidates = (
                reranker.rerank(question, multimodal_candidates, args.top_k)
                if reranker else multimodal_candidates[:args.top_k]
            )
            multimodal_ids = [item["chunk_id"] for item in multimodal_candidates]
        timings["preqrag_multimodal"].append(perf_counter() - started)
        arms["preqrag_multimodal"].append(
            retrieval_metrics(multimodal_ids, gold, args.top_k)
        )
        details.append({
            "question": question, "plan": plan.as_trace(),
            "retrieved": {
                "conventional_rag": [x["chunk_id"] for x in baseline],
                "preqrag_text": text_ids, "preqrag_multimodal": multimodal_ids,
            },
        })

    report = {
        "dataset": str(args.dataset), "database": str(args.database),
        "top_k": args.top_k, "queries_evaluated": len(rows),
        "visual_evaluation_enabled": bool(visual),
        "reranker_model": args.reranker_model or None,
        "macro_metrics": {
            name: mean_metrics(values) for name, values in arms.items()
        },
        "mean_latency_seconds": {
            name: sum(values) / len(values) for name, values in timings.items()
        },
        "per_query": details,
        "interpretation": (
            "These are local results on the supplied labelled set. The multimodal arm "
            "falls back to text-only if visual vectors are absent. Do not claim a gain "
            "without adequate corpus diversity, multiple annotators, and uncertainty analysis."
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
