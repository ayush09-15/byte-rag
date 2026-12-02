from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class AnswerStatus(StrEnum):
    """Confidence and completeness status of a generated investigation answer."""

    ANSWERED = "answered"
    PARTIAL = "partial"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class CitedClaim(BaseModel):
    """A single supported fact or explicit inference backed by at least one citation."""

    statement: str
    citations: list[str] = Field(min_length=1)

    @field_validator("statement")
    @classmethod
    def _validate_statement(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("statement must not be empty or whitespace-only.")
        return cleaned

    @field_validator("citations")
    @classmethod
    def _validate_citations(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in values:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("citation entries must be non-empty strings.")
            trimmed = item.strip()
            if trimmed not in seen:
                seen.add(trimmed)
                cleaned.append(trimmed)
        if not cleaned:
            raise ValueError("citations must contain at least one citation.")
        return cleaned


class GeneratedAnswer(BaseModel):
    """Validated, citation-grounded answer returned by AnswerGenerator."""

    status: AnswerStatus
    answer: str
    supported_facts: list[CitedClaim] = Field(default_factory=list)
    inferences: list[CitedClaim] = Field(default_factory=list)
    conflicts_or_gaps: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)

    @field_validator("answer")
    @classmethod
    def _validate_answer(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("answer must not be empty or whitespace-only.")
        return cleaned

    @field_validator("citations")
    @classmethod
    def _validate_citations(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in values:
            if not isinstance(item, str):
                raise ValueError("citations entries must be strings.")
            stripped = item.strip()
            if not stripped:
                raise ValueError("citations entries must not be empty or whitespace-only.")
            if stripped not in seen:
                seen.add(stripped)
                cleaned.append(stripped)
        return cleaned
