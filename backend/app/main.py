from fastapi import Depends, FastAPI

from app.api.router import api_router
from app.api.routes.health import build_health_response
from app.core.config import Settings, get_settings
from app.schemas.health import HealthResponse


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["health"],
        summary="Root service health check",
    )
    def get_root_health(current_settings: Settings = Depends(get_settings)) -> HealthResponse:
        """Return service health metadata at the root health endpoint."""
        return build_health_response(current_settings)

    application.include_router(api_router, prefix=settings.api_v1_prefix)
    return application


app = create_app()
