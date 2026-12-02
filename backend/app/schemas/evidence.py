from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import AwareDatetime, BaseModel, Field, field_validator


class SourceType(StrEnum):
    """Supported enterprise data modalities for normalized evidence."""

    DOCUMENT = "document"
    EMAIL = "email"
    EMAIL_ATTACHMENT = "email_attachment"
    SLACK = "slack"
    LOG = "log"
    CSV = "csv"
    SQL = "sql"


class Evidence(BaseModel):
    """Normalized common evidence representation shared across modalities."""

    evidence_id: str
    source_type: SourceType
    source_file: str
    source_record_id: str | None = None
    content: str
    timestamp_utc: AwareDatetime | None = None
    citation: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("evidence_id", "source_file", "source_record_id", "content", "citation")
    @classmethod
    def _validate_non_blank_strings(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only strings while allowing None on optional fields."""
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Field must not be empty or whitespace-only")
        return value

    @field_validator("timestamp_utc", mode="before")
    @classmethod
    def _reject_numeric_timestamps(cls, value: object) -> object:
        """Accept only timezone-aware datetime objects or ISO 8601 strings (or None)."""
        if value is None or isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError as exc:
                raise ValueError(
                    "timestamp_utc must be a timezone-aware datetime or ISO 8601 string"
                ) from exc
        raise ValueError(
            "timestamp_utc must be a timezone-aware datetime or ISO 8601 string"
        )

    @field_validator("timestamp_utc", mode="after")
    @classmethod
    def _normalize_aware_timestamp_to_utc(cls, value: datetime | None) -> datetime | None:
        """Normalize an already timezone-aware timestamp to UTC."""
        if value is None:
            return None
        return value.astimezone(timezone.utc)
