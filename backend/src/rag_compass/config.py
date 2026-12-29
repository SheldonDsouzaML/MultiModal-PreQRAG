"""Application settings loaded from environment variables."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    app_name: str = "MultiModal PreQRAG"
    app_env: str = "development"
    log_level: str = "INFO"
    data_dir: Path = Path("data")
    database_path: Path = Path("data/rag_compass.sqlite3")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    embedding_provider: str = "fastembed"
    generation_provider: str = "none"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = ""
    openai_compatible_base_url: str = ""
    openai_compatible_api_key: str = ""
    generation_model: str = ""
    vision_model: str = ""
    reranker_model: str = ""
    visual_retrieval_enabled: bool = False
    visual_model_name: str = "ViT-B-32"
    visual_pretrained: str = "laion2b_s34b_b79k"
    verification_model: str = ""
    api_key: str = ""
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173"
    max_upload_mb: int = 1024
    max_pdf_pages: int = 0
    chunk_size: int = 900
    chunk_overlap: int = 150
    embedding_batch_size: int = 64
    retrieval_top_k: int = 3
    max_retrieval_candidates: int = 100

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def asset_dir(self) -> Path:
        return self.data_dir / "assets"

    @property
    def allowed_origins(self) -> list[str]:
        return [value.strip() for value in self.cors_origins.split(",") if value.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
