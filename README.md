# MultiModal Pre Query Retrieval Augmented Generation — Multimodal Document Intelligence

**A local-first research assistant for querying PDF collections with retrieval, evidence tracing and optional model-generated answers.**

RAG Compass combines document ingestion, retrieval planning and source-linked evidence in a web application. The project explores how adaptive query preprocessing can improve the retrieval workflow while keeping the original question and retrieved evidence visible.

> **Research note:** This implementation is inspired by PreQRAG; it is not a reproduction of the complete research system. No retrieval-quality improvement is claimed without a controlled, labelled evaluation.

## Overview

- **Backend:** FastAPI
- **Frontend:** React
- **Document processing:** page-aware PDF text extraction, table extraction and embedded raster-figure extraction
- **Retrieval:** FastEmbed text embeddings with hybrid BM25 and dense retrieval
- **Query planning:** PreQRAG-inspired classification, rewrite and decomposition, with deterministic fallback
- **Evidence:** page-linked results, retrieval traces and Reciprocal Rank Fusion (RRF)
- **Generation:** optional Ollama or OpenAI-compatible endpoint; evidence-only fallback is available
- **Deployment:** Docker Compose

## How it works

1. **Ingest** — upload PDFs and extract page-aware text, tables and embedded figures.
2. **Enrich** — optionally describe figures with a compatible vision model or extract text using OCR.
3. **Plan** — classify the question as single-document or multi-document; rewrite or decompose it when appropriate.
4. **Retrieve** — search each planned query using BM25 and dense retrieval.
5. **Fuse** — combine ranked results with Reciprocal Rank Fusion.
6. **Inspect** — review page-linked evidence and the retrieval trace before relying on an answer.
7. **Answer** — use a configured local/cloud model, or return evidence without generated prose.

## Current capabilities

- Upload, list, select and delete PDF documents.
- Page-aware text extraction, table extraction and embedded raster-figure extraction.
- Optional vision-model descriptions for figures through an OpenAI-compatible vision endpoint.
- Optional Tesseract OCR for embedded figure text.
- Local persistence of figure assets and previews in the web interface.
- CPU-friendly FastEmbed embeddings and hybrid BM25 + dense retrieval.
- Model-assisted query rewrite/decomposition with deterministic fallback.
- RRF across planned queries, page-linked evidence and retrieval traces.
- Optional Ollama or OpenAI-compatible answer generation.
- Docker Compose deployment and CI checks for backend tests/lint, frontend production build, container builds and a CPU embedding-model smoke test.

## Run locally with Docker

**Prerequisites:** Docker Engine/Desktop with the Compose plugin.

```bash
git clone https://github.com/SheldonDsouzaML/Rag-Compass-Multimodal.git
cd Rag-Compass-Multimodal
docker compose up --build
```

| Service | Local URL |
| --- | --- |
| Web application | http://localhost:3000 |
| API | http://localhost:8000 |
| API documentation | http://localhost:8000/docs |

For provider configuration, create a local `.env` file using the repository's environment template. Never commit API keys or credentials.

## Optional vision and answer generation

The application supports an OpenAI-compatible vision endpoint. Configure the provider in your local environment:

```env
OPENAI_COMPATIBLE_BASE_URL=https://your-provider.example/v1
OPENAI_COMPATIBLE_API_KEY=your-secret
VISION_MODEL=your-vision-capable-model
```

The selected model must accept image input in chat-completions requests. Tesseract can be installed as an optional OCR fallback. Answer generation can use Ollama or an OpenAI-compatible endpoint; the application can also operate in evidence-only mode.

## Research foundation

The adaptive query-preprocessing stage is inspired by:

Martinez, D., Riano, C., & Fang, H. (2025). *PreQRAG – Classify and Rewrite for Enhanced RAG*. SIGIR 2025 LiveRAG Challenge. [arXiv:2506.17493](https://arxiv.org/abs/2506.17493).

The implementation classifies information needs as single-document or multi-document, rewrites or decomposes queries, bounds the number of sub-queries, and fuses results with RRF. A deterministic planner is used when a model provider is unavailable or fails.

## Evaluation and limitations

Unit tests and CI validate software behaviour; they do not establish retrieval quality. Claims about retrieval performance require a representative, manually labelled dataset and paired baseline-versus-adaptive experiments with documented model versions and compute budgets.

Current limitations:

- Text embeddings are used for extracted text, table content and figure descriptions; there is no native shared image-text embedding space such as CLIP.
- Full page-layout graph reasoning and vector-graphic chart reconstruction are not implemented.
- OCR coverage for scanned PDFs is not guaranteed.
- Claim-level citation entailment and calibrated evidence sufficiency are not yet implemented.
- SQLite and in-memory retrieval are intended for small local libraries.
- Authentication and multi-user isolation are not included. **Do not expose this service publicly without adding appropriate access controls.**

## Development principles

- Keep evidence inspectable and linked to its source page.
- Preserve the original user query alongside any rewritten or decomposed queries.
- Treat model output as fallible; do not present generated answers as verified facts.
- Separate software correctness from empirical retrieval-quality claims.

## License

See the repository license file for licensing terms. Dataset, model and third-party service terms remain separate.
