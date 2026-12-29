# Development Roadmap — MultiModal PreQRAG

A milestone is complete only when implementation, automated tests, documentation, and relevant evaluation evidence are present. Unit tests or UI changes alone do not complete a research milestone.

## M0 — Research foundation
**Status:** Initialized. Research specification, questions, hypotheses, architecture, dataset plan, related work, and ADRs exist.

## M1 — Reproducible text RAG baseline
**Code status:** Core implementation present; empirical baseline pending.
- Run local FastEmbed ingestion/query smoke tests.
- Create and manually validate a labelled corpus/query set.
- Freeze source-document-level splits.
- Run baseline metrics and retain per-query predictions.
- Record parsing/retrieval failures and latency.

## M2 — PreQRAG-inspired adaptive text retrieval
**Code status:** Initial bounded planner and paired evaluation harness present; measured benefit not established.
- Review scope and complexity labels against human gold labels.
- Run paired baseline/adaptive experiments with matched corpus, model, top-K, and context budget.
- Audit rewrite drift and decomposition failures.
- Evaluate rewriting, decomposition, and fusion separately.
- Add reranking only after a measured baseline exists.

## M3 — Multimodal ingestion
- Preserve stable element IDs, page IDs, bounding boxes, modality, and source offsets.
- Support text, tables, raster figures, and rendered vector/chart regions.
- Add scanned-page OCR and extraction-quality diagnostics.
- Preserve relationships among captions, paragraphs, tables, and figures.
- Manually audit extraction samples.

## M4 — Modality-aware retrieval
- Predict evidence modalities required by a query.
- Add modality-specific candidate generation and optional shared image-text embeddings.
- Compare text-description retrieval with native visual embeddings.
- Fuse candidates and log each modality's contribution.
- Add relationship-aware expansion for related page elements.
- Evaluate modality coverage and retrieval quality against fixed-plan baselines.

## M5 — Evidence intelligence
- Define per-query evidence coverage requirements.
- Add bounded retrieval retries with strict call/latency budgets.
- Surface conflicting evidence.
- Associate factual answer claims with source document/page/element references.
- Validate references and separately evaluate semantic claim entailment.
- Add calibrated abstention for insufficient evidence.

## M6 — Research evaluation
- Freeze dataset versions and document-level splits.
- Build benchmark questions spanning text, tables, charts, figures, cross-modal, multi-document, conflict, and insufficient-evidence tasks.
- Run E0–E4 and component ablations.
- Report retrieval, grounding, abstention, latency, memory, and cost.
- Repeat stochastic runs where warranted and publish negative findings.

## M7 — Productization and deployment
- Complete document viewer and evidence explorer.
- Add authentication, authorization, upload controls, and workspace isolation before public hosting.
- Add structured logging, metrics, health/readiness checks, and storage lifecycle management.
- Document local CPU/GPU and cloud-provider modes.
- Add end-to-end tests, CI, release checks, and deployment instructions.

## Immediate sequence
1. Validate tests, lint, frontend build, and Docker build on a clean environment.
2. Run a CPU embedding and PDF ingestion/query smoke test.
3. Create and freeze a small human-labelled evaluation set.
4. Generate baseline/adaptive metrics.
5. Implement optional visual-embedding retrieval.
6. Add modality-specific traces and coverage metrics.
