from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Consistent health check payload shared across health endpoints."""

    status: Literal["ok"] = "ok"
    service: str
    environment: str
    version: str
