# MultiModal PreQRAG — Project Status

Last updated: 2026-12-29

## Implemented in the repository
- FastAPI backend and React frontend.
- PDF page-text extraction, table extraction, raster-image extraction, optional OCR and vision descriptions.
- FastEmbed text embeddings, BM25+dense hybrid retrieval, and reciprocal-rank fusion.
- PreQRAG-inspired bounded query planning and deterministic fallback.
- SQLite persistence, optional local/cloud generation adapters, retrieval traces, evidence metadata, structural citation-reference checks.
- Retrieval metric utilities, evaluation scripts, tests, Docker Compose, and CI.

## Known gaps — do not overstate capabilities
- This is inspired by PreQRAG, not verified as an exact reproduction of the full SIGIR 2025 LiveRAG system.
- Figures are currently represented in retrieval using extracted text/vision descriptions embedded by a text model; native shared image-text vector retrieval is not yet implemented.
- Structural citation-reference validation does not establish semantic entailment between claims and cited evidence.
- Heuristic evidence sufficiency is not a calibrated confidence estimate.
- Tests/CI do not establish empirical retrieval-quality improvements.
- No benchmark performance claim should be made until controlled, labelled evaluation has been run.

## Research-grade completion criteria
1. E0–E4 baselines are implemented or explicitly excluded with justification.
2. Modality-aware retrieval and evidence provenance work end to end.
3. A human-reviewed, source-document-separated evaluation set and licence/acquisition notes exist.
4. Baseline, ablation, and proposed-method experiments are reproducible from saved configurations.
5. Quality, grounding, latency, memory, and cost results are reported, including negative results.
6. Tests, lint, frontend build, container build, and local end-to-end smoke tests pass.
7. Any public deployment includes authentication, authorization, upload protections, and workspace isolation.

## Immediate research priority
Establish a trustworthy baseline and labelled evaluation before adding complexity. Then implement modality-aware retrieval and test whether it improves required-evidence coverage without unacceptable latency or cost.
