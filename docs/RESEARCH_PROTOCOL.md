# Research evaluation protocol

## Research question

Does query classification and preprocessing improve retrieval over conventional hybrid RAG, and does adding native visual retrieval improve access to figure evidence?

## Experimental arms

1. **Conventional hybrid RAG:** original user query sent unchanged to BM25 and FastEmbed dense retrieval; fuse rankings with RRF.
2. **PreQRAG text:** classify the information need; apply BM25-oriented and dense-semantic rewrites for single-document questions, or two bounded subquestions for multi-document questions; retrieve and fuse.
3. **PreQRAG multimodal:** same adaptive text pipeline plus OpenCLIP text-to-image retrieval over stored figure vectors; fuse visual and text rankings.

Use the same source corpus, page parser, chunking, text embedding model, candidate pool and final top-k across arms. If reranking is enabled in an experiment, apply the same reranker and candidate budget to every arm.

## Annotation protocol

Each JSONL record includes a question and one or more relevant chunk UUIDs. Annotators should judge relevance against the original question, not generated rewrites. Label query scope and complexity independently where possible. For image-centric queries, relevant visual chunk IDs must be labelled explicitly. Keep a held-out test set; do not tune thresholds on it.

Recommended annotation practice:
- At least two independent annotators for a representative subset.
- Report agreement and adjudicate disagreements.
- Include direct fact lookup, comparison, cross-document synthesis, figure retrieval, table retrieval and unanswerable questions.
- Include hard negatives and questions whose answer is absent from the corpus.

## Metrics

Report Recall@K, Precision@K, MRR and nDCG@K. Also report mean/median latency, retrieval calls, candidate counts, model identifiers, CPU/GPU, RAM/VRAM, software commit, and per-query failures. For generation/verification, separately measure citation precision, claim support rate, contradiction detection and abstention precision/recall on a claim-labelled set.

## Reproducibility

Freeze dataset and document hashes, chunking configuration, model IDs/versions, top-k and candidate limits. Run repeated trials where nondeterminism exists. Publish aggregate metrics with confidence intervals (e.g. bootstrap over queries), plus per-query output. Never infer general superiority from a tiny convenience sample.

## Limitations

The current benchmark script measures retrieval ranking, not answer correctness. It does not replace a human-annotated claim-verification benchmark. The current rule-based classifier is a deterministic baseline; model-assisted query planning should be evaluated as a separate condition. OpenCLIP results depend on which figures were extracted and indexed. NLI cross-encoder outputs are probabilistic and should not be treated as formal proof.
