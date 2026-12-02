from datetime import datetime, timezone
from typing import Any

from pydantic import AwareDatetime, BaseModel, Field, field_validator, model_validator

from app.schemas.evidence import SourceType

SUPPORTED_CHUNK_SOURCE_TYPES: frozenset[SourceType] = frozenset(
    {
        SourceType.DOCUMENT,
        SourceType.EMAIL,
        SourceType.EMAIL_ATTACHMENT,
        SourceType.SLACK,
    }
)


class EvidenceChunk(BaseModel):
    """Deterministic chunk derived from a semantic Evidence record."""

    chunk_id: str
    parent_evidence_id: str
    source_type: SourceType
    source_file: str
    source_record_id: str | None = None
    chunk_index: int = Field(ge=0)
    total_chunks: int = Field(ge=1)
    content: str
    citation: str
    timestamp_utc: AwareDatetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("chunk_id", "parent_evidence_id", "source_file", "source_record_id", "content", "citation")
    @classmethod
    def _validate_non_blank_strings(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only strings while allowing None on optional fields."""
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Field must not be empty or whitespace-only")
        return value

    @field_validator("source_type")
    @classmethod
    def _validate_semantic_source_type(cls, value: SourceType) -> SourceType:
        """Restrict chunks to semantic retrieval source types."""
        if value not in SUPPORTED_CHUNK_SOURCE_TYPES:
            raise ValueError(
                f"Source type '{value}' is not supported for semantic chunking"
            )
        return value

    @field_validator("timestamp_utc", mode="after")
    @classmethod
    def _normalize_aware_timestamp_to_utc(cls, value: datetime | None) -> datetime | None:
        """Normalize an already timezone-aware timestamp to UTC."""
        if value is None:
            return None
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _validate_chunk_bounds(self) -> "EvidenceChunk":
        """Ensure chunk_index falls strictly within [0, total_chunks)."""
        if self.chunk_index >= self.total_chunks:
            raise ValueError(
                f"chunk_index ({self.chunk_index}) must be less than total_chunks ({self.total_chunks})"
            )
        return self
