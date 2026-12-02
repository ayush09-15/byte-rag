from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import REPO_ROOT, Settings
from app.main import app

client = TestClient(app)


def test_root_health_endpoint() -> None:
    """GET /health returns consistent OK schema."""
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"]
    assert payload["environment"]
    assert payload["version"]


def test_api_v1_health_endpoint_matches_root() -> None:
    """GET /api/v1/health returns the same schema and values as GET /health."""
    root_response = client.get("/health")
    v1_response = client.get("/api/v1/health")
    assert v1_response.status_code == 200
    assert v1_response.json() == root_response.json()


def test_dataset_dir_resolves_relative_to_repo_root(monkeypatch, tmp_path: Path) -> None:
    """Relative DATASET_DIR must resolve against REPO_ROOT regardless of cwd."""
    monkeypatch.chdir(tmp_path)
    settings = Settings(dataset_dir=Path("../mwi_dataset"))
    assert settings.resolved_dataset_dir == (REPO_ROOT.parent / "mwi_dataset").resolve()
