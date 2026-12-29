# MultiModal PreQRAG

**Research-driven multimodal retrieval, reasoning, and evidence intelligence for complex document collections.**

MultiModal PreQRAG is a local-first research and engineering project for answering questions over PDF collections while preserving inspectable, page-linked evidence. It builds on a PreQRAG-inspired adaptive query-planning baseline and extends the retrieval problem toward text, tables, figures, diagrams, and charts.

> **Research integrity:** This repository is an implementation inspired by PreQRAG, not a claim of exact reproduction of the SIGIR 2025 LiveRAG Challenge system. Proposed extensions are research hypotheses, not established contributions. No retrieval or answer-quality improvement is claimed until supported by controlled, labelled experiments.

## Research foundation

Martinez, D., Riano, C., & Fang, H. (2025). *PreQRAG – Classify and Rewrite for Enhanced RAG*. SIGIR 2025 LiveRAG Challenge. [arXiv:2506.17493](https://arxiv.org/abs/2506.17493).

The current system implements a bounded query-planning approach inspired by the paper: question scope classification, query rewriting/decomposition, hybrid sparse+dense retrieval, and Reciprocal Rank Fusion (RRF). The multimodal research extension investigates whether question-aware modality routing, relationship-aware evidence retrieval, and evidence sufficiency checks can improve retrieval quality and grounding.

See:
- [Research specification](docs/RESEARCH_SPECIFICATION.md)
- [Technical architecture](docs/TECHNICAL_ARCHITECTURE.md)
- [Dataset and evaluation plan](docs/DATASET_AND_EVALUATION_PLAN.md)
- [Development roadmap](docs/ROADMAP.md)
- [Related work](docs/RELATED_WORK.md)

## Research questions

1. Does question-aware modality routing improve required-evidence coverage and retrieval efficiency?
2. Does query rewriting and decomposition improve multi-page and cross-document retrieval?
3. Does retrieving relevant tables, diagrams, figures, and charts improve answer completeness over text-only retrieval?
4. Do relationship-aware evidence expansion and bounded iterative retrieval reduce missing evidence?
5. Can claim-level citations and abstention reduce unsupported answers at an acceptable latency and cost?

These hypotheses may be rejected by the experiments. The project will report negative as well as positive results.

## Current implementation

- **API:** FastAPI, with versioned document, query, asset, and health endpoints.
- **PDF ingestion:** page-aware text extraction with PyMuPDF, table extraction with pdfplumber, and embedded raster-image extraction.
- **Visual enrichment:** optional OpenAI-compatible vision descriptions and optional Tesseract OCR.
- **Embeddings:** FastEmbed text embeddings.
- **Retrieval:** BM25 + dense retrieval, multi-query retrieval, and RRF fusion.
- **Planning:** PreQRAG-inspired single-/multi-document planning, bounded rewrite/decomposition, and deterministic fallback.
- **Evidence:** document/page/element metadata, retrieval traces, evidence sufficiency signals, and citation-reference validation.
- **Generation:** evidence-only mode, optional Ollama, and optional OpenAI-compatible providers.
- **Persistence:** SQLite and local asset storage.
- **Frontend:** React application.
- **Deployment and quality:** Docker Compose, automated tests, lint/build checks, and embedding smoke-test workflow.

### Important scope boundary

The current implementation embeds extracted text, table text, and figure descriptions with a text embedding model. It does **not** yet provide a native shared image-text embedding space, complete page-layout graph reasoning, reliable chart reconstruction, calibrated evidence sufficiency, or semantic claim-to-citation entailment. These are explicit development targets, not current capabilities.

## Architecture at a glance

```text
PDF collection
  └─ ingestion
      ├─ page text ───────────────┐
      ├─ tables ──────────────────┤
      └─ figures / OCR / captions ┤
                                  v
                         evidence elements
                                  |
                         embeddings + BM25
                                  |
Question -> planner -> query variants
                                  |
                    dense + lexical retrieval
                                  |
                         RRF candidate fusion
                                  |
                     evidence coverage checks
                                  |
                 answer with source references
                    or evidence-only fallback
```

## Quick start

Prerequisites: Docker Engine/Desktop with the Compose plugin.

```bash
git clone https://github.com/SheldonDsouzaML/MultiModal-PreQRAG.git
cd MultiModal-PreQRAG
docker compose up --build
```

| Service | Local URL |
|---|---|
| Web application | http://localhost:3000 |
| API | http://localhost:8000 |
| API documentation | http://localhost:8000/docs |

For backend development:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -e "./backend[local,dev]"
uvicorn rag_compass.main:app --app-dir backend/src --reload
```

Backend API and optional provider details are documented in [backend/README.md](backend/README.md). Copy `.env.example` to `.env` and configure only the providers you intend to use. Never commit credentials, private documents, benchmark contents, or model weights.

## Evaluation: do not confuse tests with research results

Passing unit tests and CI demonstrates software behaviour; it does not demonstrate retrieval quality. Research claims require a frozen, manually reviewed relevance/evidence set and controlled paired experiments.

The evaluation plan defines:
- E0: conventional text-only RAG;
- E1: PreQRAG-inspired adaptive text RAG;
- E2: fixed-plan multimodal RAG;
- E3: adaptive multimodal retrieval without evidence verification;
- E4: full proposed system.

Report retrieval metrics (Recall@K, Precision@K, MRR, nDCG@K, required-evidence recall, modality coverage), planning metrics, answer grounding/citation metrics, abstention metrics, and system cost (latency, memory, tokens, and cost). Split by source document, record versions/configuration/commit SHA, audit labels, and publish error analysis. See [the evaluation plan](docs/DATASET_AND_EVALUATION_PLAN.md).

## Development status

The project is under active research and engineering development. See [ROADMAP.md](docs/ROADMAP.md) for milestone exit criteria. A milestone is complete only when implementation, tests, documentation, and the relevant evaluation evidence are present.

## Limitations and safe use

- OCR and visual descriptions can be incomplete or incorrect.
- A generated answer is not proof that its citations support every claim.
- SQLite and in-memory retrieval are intended for small local collections.
- Authentication and multi-user isolation are not included. Do not expose the service publicly without adding authentication, authorization, upload controls, and tenant isolation.
- Check the licences and terms of every dataset, model, and third-party dependency before use or redistribution.

## Development principles

1. Preserve the original question and every transformation in the retrieval trace.
2. Keep evidence linked to its source document, page, modality, and element.
3. Prefer abstention or explicit uncertainty when evidence is insufficient.
4. Separate software correctness from empirical quality claims.
5. Make experiments reproducible and report failures and negative results.

## License

See the repository license file. Dataset, pretrained model, and third-party service terms remain separate.
