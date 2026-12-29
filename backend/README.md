# Backend — MultiModal PreQRAG

## Installation

Python 3.11 or 3.12 is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e "./backend[local,dev,ocr]"
```

Optional extras:

- `pip install -e "./backend[visual]"` — OpenCLIP shared image-text embeddings.
- `pip install -e "./backend[rerank]"` — BGE-style cross-encoder reranking.
- `pip install -e "./backend[verify]"` — NLI cross-encoder claim verification.
- `pip install -e "./backend[local,dev,ocr,visual,rerank,verify]"` — all local capabilities.

OpenCLIP and NLI model weights download lazily on first use. The visual stack includes PyTorch and can be memory-intensive. Enable one optional model family at a time on low-memory systems.

## Run locally

From repository root:

```bash
uvicorn rag_compass.main:app --app-dir backend/src --reload
```

API docs: http://127.0.0.1:8000/docs

## Retrieval architecture

1. **Question classification and preprocessing:** classify information need as single-document or multi-document. Single-document questions get a BM25-oriented sparse rewrite and semantic dense rewrite; multi-document questions are decomposed into up to two focused subquestions.
2. **Text retrieval:** BM25 and FastEmbed dense retrieval run independently, then RRF fuses ranked candidates.
3. **Native visual retrieval:** when enabled, OpenCLIP encodes image pixels and question text in the same vector space. Visual results are fused with text results. Figure descriptions remain a separate text evidence channel.
4. **Reranking:** optional cross-encoder reranks the fused candidate pool.
5. **Generation:** answer from the top-k source passages, preserving exact chunk IDs, document names and page numbers.
6. **Verification:** citation IDs are validated. When an NLI model is configured, each answer claim is compared with its cited evidence; entailment and contradiction scores are exposed. If all claims are unsupported, the system abstains.

The original paper reports BGE reranking and a top-three context configuration. This repository does not reproduce the original corpus, Falcon model, OpenSearch indices, challenge runtime or evaluation set; its reported scores are not expected to match the paper.

## Environment configuration

```env
GENERATION_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=your-local-model

VISUAL_RETRIEVAL_ENABLED=true
VISUAL_MODEL_NAME=ViT-B-32
VISUAL_PRETRAINED=laion2b_s34b_b79k

RERANKER_MODEL=BAAI/bge-reranker-v2-m3
VERIFICATION_MODEL=cross-encoder/nli-deberta-v3-base

API_KEY=
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
```

Each optional model requires its matching package extra. For Docker, use `INSTALL_VISUAL=true`, `INSTALL_VERIFY=true`, and/or `INSTALL_RERANKER=true` at build time, then set the runtime model variables. Keep API keys in an untracked `.env`; never commit secrets or private documents.

## Document structure and storage

PyMuPDF extracts page text, block bounding boxes, embedded images and page visuals. Page text blocks are annotated with reading order, element type and nearest section heading. Figure assets retain their bounding boxes and nearest detected caption IDs. pdfplumber extracts tables with row/column boundaries. SQLite stores text embeddings and optional OpenCLIP vectors separately. Schema migration adds visual vector storage to existing databases; existing PDFs must be re-indexed to create native visual vectors.

Caption/figure linking uses spatial heuristics and should be inspected on multi-column or highly designed PDFs. It is not a complete document-layout graph.

## API quick start

`GET /api/v1/health` exposes active capability flags; `GET /api/v1/metrics` reports process-local request counts, error rate and average request duration. Request timing is also logged and returned in `X-Request-Duration-Ms`.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/documents -F "file=@./sample.pdf"
curl http://127.0.0.1:8000/api/v1/documents
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Find the figure showing accuracy trends","top_k":5}'
```

If `API_KEY` is configured, include `-H "Authorization: Bearer $API_KEY"` on API requests except health.


## Large-document ingestion

The research studio uses the asynchronous job API for uploads:

- `POST /api/v1/documents/jobs` accepts a PDF and returns HTTP 202 with a `job_id`.
- `GET /api/v1/documents/jobs/{job_id}` returns persistent status, stage, percentage, page counters, message, error and final document result.
- `GET /api/v1/documents/jobs` lists active jobs.

Jobs are recorded in SQLite. The API streams the uploaded body to a temporary file in 1 MiB chunks, then performs CPU-heavy extraction and embedding in the thread pool so health checks and other API requests remain responsive. One ingestion job runs at a time per application process to avoid multiplying CPU and memory pressure on a local machine. Progress is reported during page extraction, table analysis, chunking, embedding and database persistence. The older synchronous `POST /api/v1/documents` route remains available for compatibility.

The current implementation persists job state and publishes a document only after all evidence has been embedded and stored. It does **not** yet checkpoint individual pages or resume an interrupted extraction after a process restart; an interrupted job must be uploaded again. The worker is in-process, not a distributed queue, so deploy a dedicated durable worker/queue before running multiple API replicas. Large PDFs can still take time: page complexity, vector drawings, embedded figures, OCR/vision settings and CPU performance all affect duration.

## Research evaluation

From `backend/`:

```bash
python scripts/evaluate_research.py --dataset evaluation/queries.jsonl --top-k 5
# Optional: pip install -e ".[rerank]" then add --reranker-model BAAI/bge-reranker-v2-m3
python scripts/evaluate_research.py --dataset evaluation/queries.jsonl --top-k 5 --visual
# Optional reranking (install .[rerank] first): add --reranker-model BAAI/bge-reranker-v2-m3
```

The benchmark compares conventional hybrid retrieval, adaptive PreQRAG-style text retrieval and multimodal retrieval. Records require manually judged `relevant_chunk_ids`; optional fields include `document_ids`, `gold_scope` and `gold_complexity`. Report Recall@K, Precision@K, MRR, nDCG and latency. For fair research comparisons, freeze corpus, chunking, embedding models and top-k; label enough diverse queries; use independent annotators; report agreement and per-query failures. The script's output is a local experiment, not a universal performance claim.

## Docker

From repository root:

```bash
docker compose up --build
```

Open UI at http://localhost:3000 and API docs at http://localhost:8000/docs. See the root README for optional model build flags and full environment setup.

## Operational boundaries

SQLite/in-memory retrieval target small personal research libraries. API key middleware and CORS are basic local protections, not a substitute for TLS, network isolation, robust identity management, rate limiting, audit logging or a security review. Do not expose the service publicly as-is. NLI scores are probabilistic estimates; human inspection remains necessary.
