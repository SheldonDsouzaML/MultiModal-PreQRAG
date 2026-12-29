from fastapi.testclient import TestClient

from rag_compass.config import Settings
from rag_compass.embeddings import FakeEmbedder
from rag_compass.generation import EvidenceOnlyGenerator
from rag_compass.main import create_app
from rag_compass.storage import SQLiteStore


def test_api_key_is_optional_but_enforced_when_configured(tmp_path):
    settings = Settings(
        _env_file=None, data_dir=tmp_path / "data",
        database_path=tmp_path / "data" / "api.sqlite3", api_key="test-secret",
    )
    app = create_app(
        settings=settings, store=SQLiteStore(settings.database_path),
        embedder=FakeEmbedder(), generator=EvidenceOnlyGenerator(),
    )
    client = TestClient(app)
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/documents").status_code == 401
    assert client.get(
        "/api/v1/documents", headers={"Authorization": "Bearer test-secret"}
    ).status_code == 200
