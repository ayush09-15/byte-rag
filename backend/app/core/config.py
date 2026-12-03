from functools import lru_cache
import math
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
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

    chat_provider: str = "cohere"
    cohere_chat_model: str = "command-a-03-2025"
    cohere_chat_timeout_seconds: float = 45.0
    cohere_chat_max_tokens: int = 2048
    cohere_chat_temperature: float = 0.0
    cohere_max_evidences_in_prompt: int = 30
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_chat_timeout_seconds: float = 45.0
    gemini_chat_max_tokens: int = 2048
    gemini_chat_temperature: float = 0.0
    gemini_max_evidences_in_prompt: int = 160

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("chat_provider", "cohere_chat_model", "gemini_chat_model")
    @classmethod
    def _validate_non_blank_str(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Configuration value must not be empty or whitespace-only.")
        return cleaned

    @field_validator(
        "cohere_chat_timeout_seconds",
        "cohere_chat_max_tokens",
        "cohere_chat_temperature",
        "cohere_max_evidences_in_prompt",
        "gemini_chat_timeout_seconds",
        "gemini_chat_max_tokens",
        "gemini_chat_temperature",
        "gemini_max_evidences_in_prompt",
        mode="before",
    )
    @classmethod
    def _reject_boolean_numbers(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Numeric configuration setting must not be a boolean.")
        return value

    @field_validator("cohere_chat_timeout_seconds", "gemini_chat_timeout_seconds")
    @classmethod
    def _validate_timeout_seconds(cls, value: float) -> float:
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError("Chat timeout_seconds must be a finite number > 0.")
        return float(value)

    @field_validator(
        "cohere_chat_max_tokens",
        "gemini_chat_max_tokens",
        "cohere_max_evidences_in_prompt",
        "gemini_max_evidences_in_prompt",
    )
    @classmethod
    def _validate_positive_int_setting(cls, value: int) -> int:
        if isinstance(value, bool) or value <= 0:
            raise ValueError("Integer limit setting must be a positive integer.")
        return int(value)

    @field_validator("cohere_chat_temperature", "gemini_chat_temperature")
    @classmethod
    def _validate_temperature(cls, value: float) -> float:
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError("Chat temperature must be a finite number >= 0.")
        return float(value)

    @property
    def max_evidences_in_prompt(self) -> int:
        """Return the prompt evidence budget for the configured chat provider."""
        if self.chat_provider.strip().lower() == "gemini":
            return self.gemini_max_evidences_in_prompt
        return self.cohere_max_evidences_in_prompt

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
