from pathlib import Path

from pydantic import SecretStr

from app.core import config
from app.core.config import REPO_ROOT, Settings


def test_settings_env_file_points_to_repo_root_dotenv() -> None:
    assert Settings.model_config.get("env_file") == REPO_ROOT / ".env"


def test_google_api_key_loads_from_root_dotenv_when_supplied(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GOOGLE_API_KEY=test-gemini-key\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)

    settings = Settings(_env_file=config.REPO_ROOT / ".env")

    assert isinstance(settings.google_api_key, SecretStr)
    assert settings.google_api_key.get_secret_value() == "test-gemini-key"
    assert "test-gemini-key" not in repr(settings)
    assert "test-gemini-key" not in str(settings.google_api_key)


def test_google_api_key_remains_none_when_absent(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("APP_NAME=BYTE Test\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)

    settings = Settings(_env_file=config.REPO_ROOT / ".env")

    assert settings.google_api_key is None


def test_pinecone_settings_load_from_env_and_mask_api_key(monkeypatch) -> None:
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "custom-index")
    monkeypatch.setenv("PINECONE_NAMESPACE", "custom-ns")

    settings = Settings(_env_file=None)

    assert isinstance(settings.pinecone_api_key, SecretStr)
    assert settings.pinecone_api_key.get_secret_value() == "test-pinecone-key"
    assert settings.pinecone_index_name == "custom-index"
    assert settings.pinecone_namespace == "custom-ns"
    assert "test-pinecone-key" not in repr(settings)
    assert "test-pinecone-key" not in str(settings.pinecone_api_key)


def test_pinecone_settings_defaults_when_absent(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_INDEX_NAME", raising=False)
    monkeypatch.delenv("PINECONE_NAMESPACE", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("APP_NAME=BYTE Test\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)

    settings = Settings(_env_file=config.REPO_ROOT / ".env")

    assert settings.pinecone_api_key is None
    assert settings.pinecone_index_name == "byte-semantic-evidence"
    assert settings.pinecone_namespace == "mwi"


def test_cohere_api_key_loads_from_root_dotenv_and_defaults_to_none(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("COHERE_API_KEY=test-cohere-key\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)

    loaded = Settings(_env_file=config.REPO_ROOT / ".env")
    assert isinstance(loaded.cohere_api_key, SecretStr)
    assert loaded.cohere_api_key.get_secret_value() == "test-cohere-key"
    assert "test-cohere-key" not in repr(loaded)
    assert "test-cohere-key" not in str(loaded.cohere_api_key)

    env_file.write_text("APP_NAME=BYTE Test\n", encoding="utf-8")
    absent = Settings(_env_file=config.REPO_ROOT / ".env")
    assert absent.cohere_api_key is None
