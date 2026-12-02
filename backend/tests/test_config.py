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
