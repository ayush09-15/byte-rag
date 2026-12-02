from __future__ import annotations

from pydantic import BaseModel, Field, StrictInt, field_validator

from app.generation import AnswerStatus, CitedClaim


class InvestigateRequest(BaseModel):
    """Request payload for running a multi-source BYTE investigation."""

    question: str
    semantic_top_k: StrictInt | None = Field(default=None, ge=1, le=50)
    limit: StrictInt | None = Field(default=None, ge=1, le=100)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty or whitespace-only.")
        return cleaned


class SourceOutcomeResponse(BaseModel):
    """Execution outcome metadata for a single retrieval source operation."""

    source: str
    operation: str
    ok: bool
    evidence_count: int
    error: str | None = None


class InvestigateResponse(BaseModel):
    """Grounded investigation answer paired with retrieval routing and source metadata."""

    question: str
    status: AnswerStatus
    answer: str
    supported_facts: list[CitedClaim]
    inferences: list[CitedClaim]
    conflicts_or_gaps: list[str]
    citations: list[str]
    route: str
    selected_sources: list[str]
    source_outcomes: list[SourceOutcomeResponse]
    source_errors: dict[str, str]
