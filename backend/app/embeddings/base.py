from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Protocol, runtime_checkable

from app.schemas.chunk import EvidenceChunk

DEFAULT_EMBEDDING_DIMENSIONS = 1536


class EmbeddingError(Exception):
    """Raised when embedding configuration, inputs, or responses fail validation."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Contract implemented by semantic document and query embedding providers."""

    dimensions: int

    def embed_document(self, text: str) -> list[float]:
        """Generate an embedding vector for a single document text."""
        ...

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        """Generate embedding vectors for one or more document texts."""
        ...

    def embed_chunks(
        self, chunks: Sequence[EvidenceChunk] | Iterable[EvidenceChunk]
    ) -> list[list[float]]:
        """Generate document embedding vectors for semantic EvidenceChunk records."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a single retrieval query."""
        ...


def validate_provider_config(model: str, dimensions: int) -> tuple[str, int]:
    """Validate and normalize model name and embedding dimension."""
    if not isinstance(model, str) or not model.strip():
        raise EmbeddingError("Embedding model name must not be empty.")
    if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
        raise EmbeddingError("Embedding dimensions must be a positive integer.")
    return model.strip(), dimensions


def validate_non_blank_text(text: str, *, index: int | None = None) -> None:
    """Validate that input text is a non-empty, non-whitespace string."""
    if not isinstance(text, str) or not text.strip():
        if index is None:
            raise EmbeddingError("Input text must not be empty or whitespace-only.")
        raise EmbeddingError(
            f"Input text at index {index} must not be empty or whitespace-only."
        )


def validate_embedding_vectors(
    raw_vectors: object,
    *,
    expected_count: int,
    expected_dimensions: int,
) -> list[list[float]]:
    """Validate returned embedding vectors for count, dimensions, and finite float values."""
    if (
        not isinstance(raw_vectors, Sequence)
        or isinstance(raw_vectors, (str, bytes))
        or len(raw_vectors) != expected_count
    ):
        actual_count = (
            len(raw_vectors)
            if isinstance(raw_vectors, Sequence) and not isinstance(raw_vectors, (str, bytes))
            else 0
        )
        raise EmbeddingError(f"Expected {expected_count} embedding(s), got {actual_count}.")

    vectors: list[list[float]] = []
    for idx, values in enumerate(raw_vectors):
        is_seq = isinstance(values, Sequence) and not isinstance(values, (str, bytes))
        if not is_seq or len(values) != expected_dimensions:
            actual_dim = len(values) if is_seq else 0
            raise EmbeddingError(
                f"Embedding at index {idx} has dimension {actual_dim}; expected {expected_dimensions}."
            )

        vector: list[float] = []
        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise EmbeddingError(
                    f"Embedding at index {idx} contains non-finite or non-numeric values."
                )
            vector.append(float(value))
        vectors.append(vector)

    return vectors


def is_retryable_http_status(status_code: int | None) -> bool:
    """Return True for HTTP 429 and transient 5xx status codes."""
    return status_code == 429 or (status_code is not None and 500 <= status_code < 600)


def parse_http_retry_after_headers(headers: object) -> float | None:
    """Safely extract non-negative retry delay seconds from HTTP Retry-After headers."""
    if headers is None:
        return None

    raw_value: object = None
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == "retry-after":
                raw_value = value
                break
    elif callable(getattr(headers, "get", None)):
        raw_value = headers.get("retry-after") or headers.get("Retry-After")

    if not isinstance(raw_value, str) or not raw_value.strip():
        return None

    text = raw_value.strip()
    try:
        numeric = float(text)
    except ValueError:
        numeric = None

    if numeric is not None:
        if math.isfinite(numeric) and numeric >= 0:
            return numeric
        return None

    try:
        parsed_dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None

    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
    delta = (parsed_dt.astimezone(timezone.utc) - datetime.now(timezone.utc)).total_seconds()
    if math.isfinite(delta):
        return max(0.0, delta)
    return None
