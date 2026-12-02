from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from google import genai
from google.genai import errors, types

from app.core.config import Settings, get_settings
from app.schemas.chunk import EvidenceChunk

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIMENSIONS = 1536
TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_TYPE_QUERY = "RETRIEVAL_QUERY"

_RETRY_DELAY_DURATION_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(s|ms)?\s*$")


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


class GeminiEmbeddingProvider:
    """Generates document and query embeddings using Google Gemini."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str = DEFAULT_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        client: genai.Client | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise EmbeddingError("Embedding model name must not be empty.")
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
            raise EmbeddingError("Embedding dimensions must be a positive integer.")

        self.model = model.strip()
        self.dimensions = dimensions

        if client is not None:
            self._client = client
            return

        resolved_settings = settings if settings is not None else get_settings()
        if resolved_settings.google_api_key is None:
            raise EmbeddingError("GOOGLE_API_KEY is not configured.")

        api_key = resolved_settings.google_api_key.get_secret_value().strip()
        if not api_key:
            raise EmbeddingError("GOOGLE_API_KEY is empty.")

        self._client = genai.Client(api_key=api_key)

    def embed_document(self, text: str) -> list[float]:
        """Generate an embedding vector for a single document text."""
        _validate_non_blank_text(text)
        return self._embed_batch([text], task_type=TASK_TYPE_DOCUMENT)[0]

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        """Generate embedding vectors for one or more document texts."""
        text_list = list(texts)
        if not text_list:
            raise EmbeddingError("Document texts must not be empty.")
        for idx, text in enumerate(text_list):
            _validate_non_blank_text(text, index=idx)
        return self._embed_batch(text_list, task_type=TASK_TYPE_DOCUMENT)

    def embed_chunks(self, chunks: Sequence[EvidenceChunk] | Iterable[EvidenceChunk]) -> list[list[float]]:
        """Generate document embedding vectors for semantic EvidenceChunk records."""
        chunk_list = list(chunks)
        if not chunk_list:
            raise EmbeddingError("Evidence chunks must not be empty.")
        return self.embed_documents(chunk.content for chunk in chunk_list)

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a single retrieval query."""
        _validate_non_blank_text(query)
        return self._embed_batch([query], task_type=TASK_TYPE_QUERY)[0]

    def _embed_batch(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        try:
            response = self._client.models.embed_content(
                model=self.model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimensions,
                ),
            )
        except errors.APIError as exc:
            status_code = _extract_api_status_code(exc)
            is_retryable = _is_retryable_api_error(exc, status_code)
            retry_after_seconds = _extract_retry_after_seconds(exc) if is_retryable else None
            raise EmbeddingError(
                f"Gemini embedding request failed ({type(exc).__name__}, code={exc.code}).",
                status_code=status_code,
                retryable=is_retryable,
                retry_after_seconds=retry_after_seconds,
            ) from None
        except (TimeoutError, ConnectionError) as exc:
            raise EmbeddingError(
                f"Transient network error during Gemini embedding request ({type(exc).__name__}).",
                retryable=True,
            ) from None
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(
                f"Unexpected error during Gemini embedding request ({type(exc).__name__}).",
                retryable=False,
            ) from None

        embeddings = getattr(response, "embeddings", None)
        if not embeddings or len(embeddings) != len(texts):
            actual_count = 0 if not embeddings else len(embeddings)
            raise EmbeddingError(
                f"Expected {len(texts)} embedding(s), got {actual_count}."
            )

        vectors: list[list[float]] = []
        for idx, item in enumerate(embeddings):
            values = getattr(item, "values", None)
            if values is None or len(values) != self.dimensions:
                actual_dim = 0 if values is None else len(values)
                raise EmbeddingError(
                    f"Embedding at index {idx} has dimension {actual_dim}; expected {self.dimensions}."
                )

            vector: list[float] = []
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise EmbeddingError(
                        f"Embedding at index {idx} contains non-finite or non-numeric values."
                    )
                vector.append(float(value))
            vectors.append(vector)

        return vectors


def _extract_api_status_code(exc: errors.APIError) -> int | None:
    code = getattr(exc, "code", None)
    if isinstance(code, int) and not isinstance(code, bool) and code > 0:
        return code
    return None


def _is_retryable_api_error(exc: errors.APIError, status_code: int | None) -> bool:
    if status_code == 429:
        return True
    if status_code is not None and 500 <= status_code < 600:
        return True
    if isinstance(exc, errors.ServerError):
        return True
    if status_code is None and getattr(exc, "status", None) in {
        "RESOURCE_EXHAUSTED",
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
        "INTERNAL",
    }:
        return True
    return False


def _extract_retry_after_seconds(exc: errors.APIError) -> float | None:
    """Safely extract non-negative retry delay seconds from HTTP Retry-After or Google RetryInfo."""
    candidates: list[float] = []

    http_delay = _parse_http_retry_after(getattr(exc, "response", None))
    if http_delay is not None:
        candidates.append(http_delay)

    rpc_delay = _parse_retry_info_delay(getattr(exc, "details", None))
    if rpc_delay is not None:
        candidates.append(rpc_delay)

    return max(candidates) if candidates else None


def _parse_http_retry_after(response: object) -> float | None:
    headers = getattr(response, "headers", None)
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


def _parse_retry_info_delay(details: object) -> float | None:
    if not isinstance(details, Mapping):
        return None

    nested_error = details.get("error")
    detail_entries: object = None
    if isinstance(nested_error, Mapping):
        detail_entries = nested_error.get("details")
    if detail_entries is None:
        detail_entries = details.get("details")
    if not isinstance(detail_entries, Sequence) or isinstance(detail_entries, (str, bytes)):
        return None

    parsed_delays: list[float] = []
    for entry in detail_entries:
        if not isinstance(entry, Mapping):
            continue
        type_url = entry.get("@type")
        if not isinstance(type_url, str) or not type_url.endswith("RetryInfo"):
            continue
        seconds = _parse_duration_seconds(entry.get("retryDelay"))
        if seconds is not None:
            parsed_delays.append(seconds)

    return max(parsed_delays) if parsed_delays else None


def _parse_duration_seconds(raw_delay: object) -> float | None:
    if isinstance(raw_delay, bool):
        return None
    if isinstance(raw_delay, (int, float)):
        return float(raw_delay) if math.isfinite(raw_delay) and raw_delay >= 0 else None
    if not isinstance(raw_delay, str):
        return None

    match = _RETRY_DELAY_DURATION_RE.match(raw_delay)
    if match is None:
        return None

    amount = float(match.group(1))
    unit = match.group(2) or "s"
    if not math.isfinite(amount) or amount < 0:
        return None
    return amount / 1000.0 if unit == "ms" else amount


def _validate_non_blank_text(text: str, *, index: int | None = None) -> None:
    if not isinstance(text, str) or not text.strip():
        if index is None:
            raise EmbeddingError("Input text must not be empty or whitespace-only.")
        raise EmbeddingError(
            f"Input text at index {index} must not be empty or whitespace-only."
        )
