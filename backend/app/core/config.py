from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> parents[3] resolves to the repository root (byte-rag/)
REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and root .env."""

    app_name: str = "BYTE Enterprise Investigation API"
    app_env: str = "development"
    app_version: str = "0.1.0"
    api_v1_prefix: str = "/api/v1"

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000

    dataset_dir: Path = Field(default=Path("../mwi_dataset"))
    google_api_key: SecretStr | None = None
    cohere_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None
    pinecone_index_name: str = "byte-semantic-evidence"
    pinecone_namespace: str = "mwi"

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def repo_root(self) -> Path:
        """Return the resolved repository root directory."""
        return REPO_ROOT

    @property
    def resolved_dataset_dir(self) -> Path:
        """Resolve dataset_dir relative to the repository root when relative."""
        if self.dataset_dir.is_absolute():
            return self.dataset_dir.resolve()
        return (REPO_ROOT / self.dataset_dir).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
