"""SQLite persistence for documents, evidence elements and visual vectors."""
from collections.abc import Iterator
from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Any


class SQLiteStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    job_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT 'queued',
                    progress REAL NOT NULL DEFAULT 0,
                    pages_total INTEGER NOT NULL DEFAULT 0,
                    pages_completed INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT '',
                    error TEXT,
                    result_json TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_status
                    ON ingestion_jobs(status, created_at);
            """)
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY, filename TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL, chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL, embedding_json TEXT NOT NULL,
                    modality TEXT NOT NULL DEFAULT 'text',
                    metadata_json TEXT NOT NULL DEFAULT '{}', asset_path TEXT,
                    visual_embedding_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(chunks)")}
            migrations = {
                "modality": "ALTER TABLE chunks ADD COLUMN modality TEXT NOT NULL DEFAULT 'text'",
                "metadata_json": (
                    "ALTER TABLE chunks ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'"
                ),
                "asset_path": "ALTER TABLE chunks ADD COLUMN asset_path TEXT",
                "visual_embedding_json": "ALTER TABLE chunks ADD COLUMN visual_embedding_json TEXT",
            }
            for name, statement in migrations.items():
                if name not in columns:
                    db.execute(statement)
            db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_modality ON chunks(modality)")

    def add_document(
        self, document_id: str, filename: str, page_count: int, chunks: list[dict[str, Any]]
    ) -> None:
        with self._connection() as db:
            db.execute(
                "INSERT INTO documents(document_id, filename, page_count) VALUES (?, ?, ?)",
                (document_id, filename, page_count),
            )
            db.executemany(
                """INSERT INTO chunks
                (chunk_id,document_id,page_number,chunk_index,text,embedding_json,
                 modality,metadata_json,asset_path,visual_embedding_json)
                 VALUES (?,?,?,?,?,?,?,?,?,?)""",
                [(
                    item["chunk_id"], document_id, item["page_number"], item["chunk_index"],
                    item["text"], json.dumps(item["embedding"]), item.get("modality", "text"),
                    json.dumps(item.get("metadata", {})), item.get("asset_path"),
                    (
                        json.dumps(item["visual_embedding"])
                        if item.get("visual_embedding") is not None else None
                    ),
                ) for item in chunks],
            )


    def create_ingestion_job(self, job_id: str, filename: str, source_path: str) -> None:
        with self._connection() as db:
            db.execute(
                """INSERT INTO ingestion_jobs(job_id,filename,source_path,status,stage,message)
                   VALUES (?,?,?,'queued','queued','Waiting for an available worker.')""",
                (job_id, filename, source_path),
            )

    def update_ingestion_job(self, job_id: str, **fields: Any) -> None:
        allowed = {
            "status", "stage", "progress", "pages_total", "pages_completed",
            "message", "error", "result_json",
        }
        updates = {key: value for key, value in fields.items() if key in allowed}
        if not updates:
            return
        if "result" in fields:
            updates["result_json"] = json.dumps(fields["result"])
        assignments = ", ".join(f"{key}=?" for key in updates)
        values = list(updates.values())
        with self._connection() as db:
            db.execute(
                f"UPDATE ingestion_jobs SET {assignments}, updated_at=CURRENT_TIMESTAMP "
                "WHERE job_id=?",
                (*values, job_id),
            )

    def get_ingestion_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connection() as db:
            row = db.execute(
                "SELECT * FROM ingestion_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        raw = item.pop("result_json")
        item["result"] = json.loads(raw) if raw else None
        return item

    def list_ingestion_jobs(self, active_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT job_id FROM ingestion_jobs"
        if active_only:
            query += " WHERE status IN ('queued','running')"
        query += " ORDER BY created_at DESC"
        with self._connection() as db:
            ids = [row["job_id"] for row in db.execute(query).fetchall()]
        return [self.get_ingestion_job(job_id) for job_id in ids]

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connection() as db:
            rows = db.execute("""
                SELECT d.document_id,d.filename,d.page_count,COUNT(c.chunk_id) AS chunk_count,
                       SUM(CASE WHEN c.modality='image' THEN 1 ELSE 0 END) AS image_count,
                       SUM(CASE WHEN c.modality='table' THEN 1 ELSE 0 END) AS table_count
                FROM documents d LEFT JOIN chunks c ON c.document_id=d.document_id
                GROUP BY d.document_id ORDER BY d.created_at DESC
            """).fetchall()
            return [dict(row) for row in rows]

    def get_chunks(self, document_ids: list[str] | None = None) -> list[dict[str, Any]]:
        query = """SELECT c.chunk_id,c.document_id,d.filename,c.page_number,c.chunk_index,
                          c.text,c.embedding_json,c.modality,c.metadata_json,c.asset_path,
                          c.visual_embedding_json
                   FROM chunks c JOIN documents d ON d.document_id=c.document_id"""
        params: list[str] = []
        if document_ids is not None:
            if not document_ids:
                return []
            query += " WHERE c.document_id IN (" + ",".join("?" for _ in document_ids) + ")"
            params.extend(document_ids)
        query += " ORDER BY c.document_id,c.chunk_index"
        with self._connection() as db:
            rows = db.execute(query, params).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["embedding"] = json.loads(item.pop("embedding_json"))
                item["metadata"] = json.loads(item.pop("metadata_json"))
                visual = item.pop("visual_embedding_json")
                item["visual_embedding"] = json.loads(visual) if visual else None
                result.append(item)
            return result

    def delete_document(self, document_id: str) -> bool:
        with self._connection() as db:
            cursor = db.execute("DELETE FROM documents WHERE document_id=?", (document_id,))
            return cursor.rowcount > 0
