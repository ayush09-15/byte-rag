from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


def build_health_response(settings: Settings) -> HealthResponse:
    """Build a consistent HealthResponse from application settings."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        environment=settings.app_env,
        version=settings.app_version,
    )


@router.get("/health", response_model=HealthResponse, summary="Versioned service health check")
def get_v1_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service health metadata under the versioned API prefix."""
    return build_health_response(settings)
