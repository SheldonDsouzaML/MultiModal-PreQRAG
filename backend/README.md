# Backend — MultiModal PreQRAG

## Installation

Python 3.11 or 3.12 is required. From the repository root:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -e "./backend[local,dev]"

Optional extras:

    pip install -e "./backend[local,dev,ocr]"       # OCR; also install Tesseract
    pip install -e "./backend[local,dev,rerank]"    # Cross-encoder reranking

The default text embedding model is BAAI/bge-small-en-v1.5 via FastEmbed/ONNX Runtime. Model weights download on first use. The optional reranker is loaded lazily when RERANKER_MODEL is configured.

## Run locally

    uvicorn rag_compass.main:app --app-dir backend/src --reload

API docs: http://127.0.0.1:8000/docs

## PreQRAG query pipeline

This implementation follows the five-stage structure described in Martinez et al. (2025), while clearly distinguishing local engineering choices from the original LiveRAG challenge setup.

1. **Question classification:** a rule-based question classifier routes single-document versus multi-document information needs. Corpus size is not used as a substitute for question intent. A configured chat provider can supply classification.
2. **Question preprocessing:**
   - Single-document: create a concise BM25-oriented sparse rewrite and a fluent semantic dense rewrite.
   - Multi-document: decompose the information need into up to two focused subquestions.
3. **Hybrid retrieval:** BM25 and dense embedding retrieval run with their respective query strings; ranked candidates are fused with Reciprocal Rank Fusion.
4. **Reranking:** optionally rerank the fused candidate pool with a cross-encoder. Configure RERANKER_MODEL to enable it.
5. **Generation:** generate an answer from the top three passages by default, with evidence IDs and source/page metadata. Evidence-only mode remains available when no generation provider is configured.

The original paper reports BGE reranking and a top-three context configuration. This repository does not reproduce the original FineWeb corpus, Falcon model, OpenSearch indices, challenge runtime, or evaluation set; therefore its reported scores are not expected to match the paper.

## Provider configuration

Generation and query preprocessing can use Ollama or an OpenAI-compatible chat endpoint. Figure descriptions can use an OpenAI-compatible vision model.

    GENERATION_PROVIDER=openai-compatible
    OPENAI_COMPATIBLE_BASE_URL=https://your-provider.example/v1
    OPENAI_COMPATIBLE_API_KEY=your-secret
    GENERATION_MODEL=your-chat-model
    VISION_MODEL=your-vision-capable-model

To enable cross-encoder reranking:

    RERANKER_MODEL=BAAI/bge-reranker-v2-m3

Keep secrets in a local untracked .env file. Never commit credentials or private documents.

## Multimodal ingestion and current boundary

PyMuPDF extracts page text and embedded raster images. pdfplumber extracts tables as row-preserving text. Figure assets are persisted under the configured data directory. A configured vision model describes figures; otherwise Tesseract OCR is attempted. Current text, table text, OCR output, and figure descriptions are embedded using the text embedder. Native shared image-text vector retrieval, complete layout graphs, and reliable vector-chart reconstruction are not yet implemented.

## API quick start

    curl -X POST http://127.0.0.1:8000/api/v1/documents -F "file=@./sample.pdf"
    curl http://127.0.0.1:8000/api/v1/documents
    curl -X POST http://127.0.0.1:8000/api/v1/query -H "Content-Type: application/json" -d '{"question":"Compare the methods used across two papers","top_k":3}'

## Docker

From the repository root:

    docker compose up --build

Open the UI at http://localhost:3000 and API docs at http://localhost:8000/docs. Compose defaults to evidence-only generation, no vision model, and no reranker. To build the optional reranker into the backend image, set `INSTALL_RERANKER=true` and `RERANKER_MODEL=BAAI/bge-reranker-v2-m3` in `.env`, then rebuild with `docker compose up --build`. Set provider environment variables to enable query preprocessing/generation and figure descriptions.

## Evaluation and limitations

CI tests establish software behaviour, not research quality. Use the JSONL evaluation scripts with manually reviewed relevant chunk IDs. Compare original-query baseline and adaptive preprocessing on identical query/corpus/model/top-K settings. Report Recall@K, Precision@K, MRR, nDCG, latency, and per-query failures. Never claim improvements without measured results.

Scanned-page OCR, native visual embeddings, chart reconstruction, graph-based layout reasoning, calibrated evidence sufficiency, and semantic claim-to-citation entailment remain future work. SQLite and in-memory retrieval target small local corpora. Authentication and tenant isolation are not included; do not expose the service publicly without access controls.
