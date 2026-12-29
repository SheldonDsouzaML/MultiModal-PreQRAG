"""FastAPI application factory with optional local security and multimodal models."""
import asyncio
import hmac
import logging
import uuid
from time import perf_counter
import tempfile
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from rag_compass import __version__
from rag_compass.config import Settings, get_settings
from rag_compass.embeddings import Embedder, FastEmbedder
from rag_compass.generation import EvidenceOnlyGenerator, OllamaGenerator, OpenAICompatibleGenerator
from rag_compass.reranking import CrossEncoderReranker
from rag_compass.schemas import DocumentResponse, HealthResponse, QueryRequest, QueryResponse
from rag_compass.services import DocumentService, QueryService
from rag_compass.storage import SQLiteStore
from rag_compass.verification import ClaimVerifier, CrossEncoderNLIScorer
from rag_compass.visual_embeddings import OpenCLIPEmbedder

logger = logging.getLogger(__name__)


def build_generator(settings: Settings):
    provider = settings.generation_provider.lower()
    if provider == "ollama":
        return OllamaGenerator(settings.ollama_base_url, settings.ollama_model)
    if provider in {"openai", "openai-compatible"}:
        return OpenAICompatibleGenerator(
            settings.openai_compatible_base_url,
            settings.generation_model,
            settings.openai_compatible_api_key,
        )
    return EvidenceOnlyGenerator()


def create_app(
    settings: Settings | None = None,
    store: SQLiteStore | None = None,
    embedder: Embedder | None = None,
    generator=None,
    visual_embedder=None,
    verifier=None,
) -> FastAPI:
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.asset_dir.mkdir(parents=True, exist_ok=True)
    store = store or SQLiteStore(settings.database_path)
    embedder = embedder or FastEmbedder(settings.embedding_model)
    generator = generator or build_generator(settings)
    reranker = (
        CrossEncoderReranker(settings.reranker_model)
        if settings.reranker_model.strip()
        else None
    )
    if visual_embedder is None and settings.visual_retrieval_enabled:
        visual_embedder = OpenCLIPEmbedder(
            settings.visual_model_name, settings.visual_pretrained
        )
    if verifier is None:
        scorer = (
            CrossEncoderNLIScorer(settings.verification_model)
            if settings.verification_model else None
        )
        verifier = ClaimVerifier(scorer)

    document_service = DocumentService(settings, store, embedder, visual_embedder)
    query_service = QueryService(
        store, embedder, generator,
        default_top_k=settings.retrieval_top_k,
        candidate_limit=settings.max_retrieval_candidates,
        reranker=reranker,
        visual_embedder=visual_embedder,
        verifier=verifier,
    )
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "PreQRAG-inspired adaptive retrieval, native visual search, "
            "and claim-level evidence verification."
        ),
    )
    app.state.store = store
    app.state.metrics = {"requests": 0, "errors": 0, "total_duration_ms": 0.0}
    app.state.visual_retrieval_enabled = visual_embedder is not None
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def optional_api_key_auth(request: Request, call_next):
        # Health remains open for container orchestration. Set API_KEY before
        # exposing the service outside a trusted local machine.
        started = perf_counter()
        protected = request.url.path != "/api/v1/health"
        if settings.api_key and request.method != "OPTIONS" and protected:
            supplied = request.headers.get("authorization", "")
            if not hmac.compare_digest(supplied, f"Bearer {settings.api_key}"):
                response = JSONResponse(
                    status_code=401,
                    content={"detail": "A valid Bearer API key is required."},
                    headers={"WWW-Authenticate": "Bearer"},
                )
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)

        elapsed_ms = (perf_counter() - started) * 1000
        app.state.metrics["requests"] += 1
        app.state.metrics["total_duration_ms"] += elapsed_ms
        if response.status_code >= 400:
            app.state.metrics["errors"] += 1
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Request-Duration-Ms"] = f"{elapsed_ms:.2f}"
        logger.info(
            "request_complete method=%s path=%s status=%s duration_ms=%.2f",
            request.method, request.url.path, response.status_code, elapsed_ms,
        )
        return response

    @app.get("/api/v1/health", response_model=HealthResponse)
    def health():
        return HealthResponse(
            status="ok", service=settings.app_name, version=__version__,
            capabilities={
                "native_visual_retrieval": visual_embedder is not None,
                "claim_verification": verifier.scorer is not None,
                "cross_encoder_reranking": reranker is not None,
                "api_key_required": bool(settings.api_key),
            },
        )

    @app.get("/api/v1/metrics")
    def metrics():
        values = app.state.metrics
        count = values["requests"]
        return {
            "requests": count,
            "errors": values["errors"],
            "error_rate": values["errors"] / count if count else 0.0,
            "average_duration_ms": (
                values["total_duration_ms"] / count if count else 0.0
            ),
            "scope": "process_local_counters",
        }

    ingestion_semaphore = asyncio.Semaphore(1)
    app.state.ingestion_tasks = set()

    def schedule_ingestion_job(job_id: str, filename: str, source_path: str):
        task = asyncio.create_task(run_ingestion_job(job_id, filename, source_path))
        app.state.ingestion_tasks.add(task)
        task.add_done_callback(app.state.ingestion_tasks.discard)

    @app.on_event("startup")
    async def recover_ingestion_jobs():
        # Any "running" job found at startup belonged to a previous process:
        # its in-memory task cannot still be alive. Requeue it if the staged
        # PDF is present; otherwise fail it explicitly instead of blocking UI.
        for job in store.list_ingestion_jobs(active_only=True):
            path = Path(job["source_path"])
            if job["status"] == "running":
                # Page-level checkpoints are not implemented yet, so restarting
                # an interrupted extraction from page one would waste CPU and can
                # create duplicate user work. Fail it clearly; preserve queued jobs.
                store.update_ingestion_job(
                    job["job_id"], status="failed", stage="failed",
                    message="Processing was interrupted by an application restart. Please upload this PDF again.",
                    error="Interrupted jobs cannot yet resume from a page checkpoint.",
                )
                continue
            if job["status"] == "queued" and path.is_file():
                schedule_ingestion_job(job["job_id"], job["filename"], str(path))
            elif job["status"] == "queued":
                store.update_ingestion_job(
                    job["job_id"], status="failed", stage="failed",
                    message="Queued upload could not be recovered because its staged PDF is missing.",
                    error="Staged PDF file is missing after application restart.",
                )

    async def run_ingestion_job(job_id: str, filename: str, source_path: str):
        async with ingestion_semaphore:
            await process_ingestion_job(job_id, filename, source_path)

    async def process_ingestion_job(job_id: str, filename: str, source_path: str):
        path = Path(source_path)
        store.update_ingestion_job(
            job_id, status="running", stage="starting", progress=0.01,
            message="Preparing document ingestion.",
        )

        def report(stage: str, progress: float, total: int, completed: int, message: str):
            store.update_ingestion_job(
                job_id, status="running", stage=stage, progress=progress,
                pages_total=total, pages_completed=completed, message=message,
            )

        try:
            result = await run_in_threadpool(
                document_service.ingest_pdf, filename, path, report
            )
            store.update_ingestion_job(
                job_id, status="completed", stage="completed", progress=1.0,
                pages_total=result["page_count"], pages_completed=result["page_count"],
                message="Document indexed and added to your library.", result=result,
            )
        except Exception as exc:
            logger.exception("Background document indexing failed for job %s", job_id)
            store.update_ingestion_job(
                job_id, status="failed", stage="failed",
                message="Indexing failed. See the error details.",
                error=str(exc)[:1000],
            )
        finally:
            path.unlink(missing_ok=True)

    @app.post("/api/v1/documents/jobs", status_code=status.HTTP_202_ACCEPTED)
    async def create_document_job(
        background_tasks: BackgroundTasks, file: UploadFile = File(...)
    ):
        filename = Path(file.filename or "upload.pdf").name
        if Path(filename).suffix.lower() != ".pdf":
            raise HTTPException(status_code=415, detail="Only PDF uploads are supported.")
        upload_limit = settings.max_upload_mb * 1024 * 1024
        uploaded_bytes = 0
        job_id = str(uuid.uuid4())
        temporary_path = settings.upload_dir / f"{job_id}.pdf"
        try:
            with temporary_path.open("wb") as output:
                while chunk := await file.read(1024 * 1024):
                    uploaded_bytes += len(chunk)
                    if uploaded_bytes > upload_limit:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                f"PDF exceeds the configured {settings.max_upload_mb} MB "
                                "upload limit."
                            ),
                        )
                    output.write(chunk)
            store.create_ingestion_job(job_id, filename, str(temporary_path))
            background_tasks.add_task(run_ingestion_job, job_id, filename, str(temporary_path))
            return {
                "job_id": job_id, "filename": filename, "status": "queued",
                "stage": "queued", "progress": 0, "message": "Upload received; indexing queued.",
            }
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    @app.get("/api/v1/documents/jobs")
    def list_document_jobs():
        return {"jobs": store.list_ingestion_jobs(active_only=True)}

    @app.get("/api/v1/documents/jobs/{job_id}")
    def get_document_job(job_id: str):
        job = store.get_ingestion_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Ingestion job not found.")
        return job

    @app.post("/api/v1/documents", response_model=DocumentResponse,
              status_code=status.HTTP_201_CREATED)
    async def upload_document(file: UploadFile = File(...)):
        filename = Path(file.filename or "upload.pdf").name
        if Path(filename).suffix.lower() != ".pdf":
            raise HTTPException(status_code=415, detail="Only PDF uploads are supported.")
        upload_limit = settings.max_upload_mb * 1024 * 1024
        uploaded_bytes = 0
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=".pdf", prefix="upload-",
                dir=settings.upload_dir, delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                while chunk := await file.read(1024 * 1024):
                    uploaded_bytes += len(chunk)
                    if uploaded_bytes > upload_limit:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                f"PDF exceeds the configured "
                                f"{settings.max_upload_mb} MB upload limit."
                            ),
                        )
                    temporary_file.write(chunk)
            result = await run_in_threadpool(document_service.ingest_pdf, filename, temporary_path)
            return DocumentResponse(**result)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.exception("Document indexing failed")
            raise HTTPException(status_code=503, detail="Document indexing failed.") from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @app.get("/api/v1/documents")
    def list_documents():
        return {"documents": store.list_documents()}

    @app.get("/api/v1/assets/{asset_name}")
    def get_asset(asset_name: str):
        if Path(asset_name).name != asset_name:
            raise HTTPException(status_code=404, detail="Asset not found.")
        asset = (settings.asset_dir / asset_name).resolve()
        if asset.parent != settings.asset_dir.resolve() or not asset.is_file():
            raise HTTPException(status_code=404, detail="Asset not found.")
        return FileResponse(asset)

    @app.delete("/api/v1/documents/{document_id}")
    def delete_document(document_id: str):
        chunks = store.get_chunks([document_id])
        if not store.delete_document(document_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        for item in chunks:
            asset_name = item.get("asset_path")
            if asset_name and Path(asset_name).name == asset_name:
                (settings.asset_dir / asset_name).unlink(missing_ok=True)
        return {"deleted": True, "document_id": document_id}

    @app.post("/api/v1/query", response_model=QueryResponse)
    def query_documents(request: QueryRequest):
        try:
            return QueryResponse(**query_service.answer(
                request.question, request.document_ids, request.top_k
            ))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Query failed")
            raise HTTPException(status_code=503, detail="Retrieval or generation failed.") from exc

    return app


app = create_app()
