# MultiModal PreQRAG — Multimodal Document Intelligence

**A local-first research assistant for searching, understanding and verifying evidence across PDF collections.**

MultiModal PreQRAG implements a PreQRAG-inspired adaptive retrieval pipeline and extends it with optional native image-text retrieval, page-structure relationships, claim-level evidence checks and a modern React research workspace.

> Research integrity: this repository is a research implementation inspired by PreQRAG, not a reproduction of the SIGIR LiveRAG challenge system. No retrieval-quality improvement is claimed without a controlled labelled evaluation.

## Product capabilities

- **PDF intelligence:** extract page text, tables, embedded figures, captions and page-level reading-order metadata.
- **Adaptive query planning:** classify single-document versus multi-document questions; create sparse/dense rewrites or bounded subquestions.
- **Hybrid text retrieval:** BM25 + dense FastEmbed retrieval with Reciprocal Rank Fusion.
- **Native visual retrieval (optional):** OpenCLIP embeds image pixels and query text in a shared embedding space; visual candidates are fused with text results.
- **Reranking (optional):** cross-encoder reranking of fused candidates.
- **Evidence verification:** citation integrity checks by default; optional NLI cross-encoder checks entailment and contradiction at claim level, with abstention when every claim is unsupported.
- **Document structure:** connect page elements, section headings, captions, figures and source metadata.
- **Research evaluation:** three-arm benchmark for conventional hybrid RAG, PreQRAG text retrieval and multimodal PreQRAG.
- **Modern frontend:** responsive research workspace, library management, query composer, capability dashboard, claim review, evidence cards and retrieval traces.
- **Local security:** optional Bearer API key, configurable CORS origins, safe asset paths and security headers.

## Architecture

```text
PDF library
   │
   ├── Text / paragraphs / headings ── FastEmbed ──┐
   ├── Tables / captions ──────────── FastEmbed ──┤
   └── Figure pixels ──────────────── OpenCLIP ────┤
                                                  ▼
Question → classify → rewrite / decompose → BM25 + dense + visual retrieval
                                                  │
                                           Reciprocal Rank Fusion
                                                  │
                                      optional cross-encoder reranker
                                                  │
                                    grounded generation with source IDs
                                                  │
                               citation integrity + optional NLI verification
                                                  │
                                  answer, claim checks, evidence, trace
```

## Quick start — lightweight text mode

Requirements: Python 3.11/3.12, Node 22, and Docker (optional).

```bash
git clone https://github.com/SheldonDsouzaML/MultiModal-PreQRAG.git
cd MultiModal-PreQRAG
cp .env.example .env
docker compose up --build
```

Open the application at http://localhost:3000 and API documentation at http://localhost:8000/docs.

The default profile is CPU-friendly text retrieval with evidence-only answers. Model downloads occur on first use.

## Enable native visual retrieval and NLI verification

These optional model stacks are resource-intensive. On machines with limited RAM/VRAM, start with text mode and enable one feature at a time.

In `.env`:

```env
INSTALL_VISUAL=true
VISUAL_RETRIEVAL_ENABLED=true
INSTALL_VERIFY=true
VERIFICATION_MODEL=cross-encoder/nli-deberta-v3-base
```

Then rebuild:

```bash
docker compose up --build
```

OpenCLIP uses `ViT-B-32` with `laion2b_s34b_b79k` by default. The visual encoder stores image vectors separately from text vectors; text queries are embedded into the same OpenCLIP space to retrieve images directly. Existing documents ingested before enabling visual retrieval need to be re-uploaded to populate visual vectors.

To enable cross-encoder reranking, set `INSTALL_RERANKER=true` and `RERANKER_MODEL=BAAI/bge-reranker-v2-m3`. You can enable this independently.

## Configure local generation

For Ollama, set `GENERATION_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://host.docker.internal:11434`, and `OLLAMA_MODEL` to a model already pulled in Ollama. Alternatively, configure an OpenAI-compatible endpoint with `GENERATION_PROVIDER=openai-compatible`, `OPENAI_COMPATIBLE_BASE_URL`, `OPENAI_COMPATIBLE_API_KEY`, and `GENERATION_MODEL`.

A compatible vision endpoint can be configured with `VISION_MODEL` to generate figure descriptions. Native OpenCLIP retrieval does not depend on a vision-captioning API.

## API

- `GET /api/v1/health` — health and active capability flags.
- `GET /api/v1/metrics` — process-local request counts, error rate and average latency.
- `POST /api/v1/documents` — upload and index a PDF.
- `GET /api/v1/documents` — list indexed documents.
- `DELETE /api/v1/documents/{document_id}` — remove a document and its assets.
- `POST /api/v1/query` — adaptive multimodal retrieval and answer.
- `GET /api/v1/assets/{asset_name}` — safe access to extracted figure assets.

If `API_KEY` is set, send `Authorization: Bearer <key>` on all API calls except health. The UI has a session-memory key field under Settings. Set `CORS_ORIGINS` to the exact origins you intend to serve.

## Research benchmark

Prepare a JSONL file with one record per query:

```json
{"question":"Which figure reports retrieval accuracy?","document_ids":["optional-document-id"],"relevant_chunk_ids":["gold-chunk-uuid"],"gold_scope":"single_document","gold_complexity":"single_hop"}
```

Run from `backend/` after indexing the benchmark corpus:

```bash
pip install -e ".[local,dev]"
python scripts/evaluate_research.py --dataset evaluation/queries.jsonl --top-k 5
# Optional: pip install -e ".[rerank]" then add --reranker-model BAAI/bge-reranker-v2-m3
```

For the multimodal arm, install the visual extra, ingest the corpus with visual retrieval enabled, then run:

```bash
pip install -e ".[local,visual]"
python scripts/evaluate_research.py --dataset evaluation/queries.jsonl --top-k 5 --visual
# Optional reranking (install .[rerank] first): add --reranker-model BAAI/bge-reranker-v2-m3
```

The report compares conventional hybrid retrieval, PreQRAG-style adaptive text retrieval and the multimodal arm using Recall@K, Precision@K, MRR, nDCG and latency. Relevant chunk IDs must be manually annotated. For publication-quality results, use multiple annotators, report inter-annotator agreement, freeze corpus/model versions and run repeated trials. Do not interpret a small or single-corpus score as general proof of improvement.

## Research foundation

Martinez, D., Riano, C., & Fang, H. (2025). *PreQRAG – Classify and Rewrite for Enhanced RAG*. SIGIR 2025 LiveRAG Challenge. [arXiv:2506.17493](https://arxiv.org/abs/2506.17493).

## Known boundaries

- The default database and in-memory retrieval are designed for small local collections, not high-concurrency multi-tenant deployment.
- OpenCLIP and NLI are optional extras; they are not silently enabled in lightweight mode.
- NLI outputs are model-based estimates, not formal proof of entailment.
- Caption association is spatial/heuristic and can be imperfect in complex layouts.
- Scanned PDF OCR and vector-chart reconstruction remain imperfect.
- No authentication system replaces network isolation, TLS, secret management or production security review.

## Development

Backend tests and lint: `cd backend && pip install -e ".[dev]" && ruff check src tests scripts && pytest`.

Frontend production build: `cd frontend && npm install && npm run build`.

Docker/Compose and CPU embedding smoke checks run in GitHub Actions.
