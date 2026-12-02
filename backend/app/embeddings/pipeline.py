from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from google.genai import errors

from app.embeddings.gemini import EmbeddingError, GeminiEmbeddingProvider
from app.schemas.chunk import EvidenceChunk

DEFAULT_EMBEDDING_BATCH_SIZE = 50
DEFAULT_MAX_RETRIES = 3
DEFAULT_INITIAL_BACKOFF_SECONDS = 1.0
DEFAULT_BACKOFF_MULTIPLIER = 2.0


class EmbeddingPipelineError(Exception):
    """Raised when embedding pipeline arguments or input chunks fail pre-flight validation."""


class _BatchValidationError(Exception):
    """Internal non-retryable error raised when returned batch vectors fail validation."""


@dataclass(frozen=True)
class ChunkEmbedding:
    """Validated mapping between an EvidenceChunk ID and its embedding vector."""

    chunk_id: str
    vector: list[float]


@dataclass(frozen=True)
class BatchFailure:
    """Safe diagnostic details for a batch whose embedding attempts failed."""

    batch_index: int
    chunk_ids: tuple[str, ...]
    error_type: str
    status_code: int | None
    retryable: bool
    attempts: int
    message: str


@dataclass(frozen=True)
class EmbeddingPipelineResult:
    """Structured outcome of batched EvidenceChunk embedding execution."""

    embeddings: list[ChunkEmbedding]
    embeddings_by_chunk_id: dict[str, list[float]]
    failed_chunk_ids: list[str]
    batch_failures: list[BatchFailure]
    total_chunks: int
    total_batches: int
    completed_batches: int
    successful_batches: int
    failed_batches: int


def embed_chunks_in_batches(
    chunks: Sequence[EvidenceChunk],
    provider: GeminiEmbeddingProvider,
    *,
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    max_retries: int = DEFAULT_MAX_RETRIES,
    initial_backoff_seconds: float = DEFAULT_INITIAL_BACKOFF_SECONDS,
    backoff_multiplier: float = DEFAULT_BACKOFF_MULTIPLIER,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_progress: Callable[[int, int], None] | None = None,
) -> EmbeddingPipelineResult:
    """Embed EvidenceChunk records in fixed batches with retry handling and explicit ID pairing."""
    _validate_pipeline_params(
        provider=provider,
        batch_size=batch_size,
        max_retries=max_retries,
        initial_backoff_seconds=initial_backoff_seconds,
        backoff_multiplier=backoff_multiplier,
        sleep_fn=sleep_fn,
        on_progress=on_progress,
    )
    validated_chunks = _validate_chunks(chunks)

    batches = [
        validated_chunks[start : start + batch_size]
        for start in range(0, len(validated_chunks), batch_size)
    ]
    total_batches = len(batches)
    expected_dimensions = provider.dimensions

    embeddings: list[ChunkEmbedding] = []
    embeddings_by_chunk_id: dict[str, list[float]] = {}
    failed_chunk_ids: list[str] = []
    batch_failures: list[BatchFailure] = []
    successful_batches = 0
    failed_batches = 0

    for batch_index, batch in enumerate(batches):
        batch_embeddings, failure = _process_single_batch(
            batch=batch,
            batch_index=batch_index,
            provider=provider,
            expected_dimensions=expected_dimensions,
            max_retries=max_retries,
            initial_backoff_seconds=initial_backoff_seconds,
            backoff_multiplier=backoff_multiplier,
            sleep_fn=sleep_fn,
        )

        if failure is None:
            for item in batch_embeddings:
                embeddings.append(item)
                embeddings_by_chunk_id[item.chunk_id] = item.vector
            successful_batches += 1
        else:
            failed_chunk_ids.extend(failure.chunk_ids)
            batch_failures.append(failure)
            failed_batches += 1

        if on_progress is not None:
            on_progress(batch_index + 1, total_batches)

    return EmbeddingPipelineResult(
        embeddings=embeddings,
        embeddings_by_chunk_id=embeddings_by_chunk_id,
        failed_chunk_ids=failed_chunk_ids,
        batch_failures=batch_failures,
        total_chunks=len(validated_chunks),
        total_batches=total_batches,
        completed_batches=total_batches,
        successful_batches=successful_batches,
        failed_batches=failed_batches,
    )


def _process_single_batch(
    *,
    batch: list[EvidenceChunk],
    batch_index: int,
    provider: GeminiEmbeddingProvider,
    expected_dimensions: int,
    max_retries: int,
    initial_backoff_seconds: float,
    backoff_multiplier: float,
    sleep_fn: Callable[[float], None],
) -> tuple[list[ChunkEmbedding], BatchFailure | None]:
    max_attempts = 1 + max_retries

    for attempt_idx in range(max_attempts):
        attempts_used = attempt_idx + 1
        try:
            vectors = provider.embed_chunks(batch)
            paired = _pair_and_validate_batch(
                batch=batch,
                vectors=vectors,
                expected_dimensions=expected_dimensions,
            )
            return paired, None
        except Exception as exc:  # noqa: BLE001
            error_type, status_code, retryable, safe_message = _classify_batch_exception(exc)
            if retryable and attempt_idx < max_retries:
                delay = initial_backoff_seconds * (backoff_multiplier ** attempt_idx)
                sleep_fn(delay)
                continue

            return [], BatchFailure(
                batch_index=batch_index,
                chunk_ids=tuple(chunk.chunk_id for chunk in batch),
                error_type=error_type,
                status_code=status_code,
                retryable=retryable,
                attempts=attempts_used,
                message=safe_message,
            )

    raise AssertionError("Unreachable batch retry termination.")  # pragma: no cover


def _pair_and_validate_batch(
    *,
    batch: list[EvidenceChunk],
    vectors: object,
    expected_dimensions: int,
) -> list[ChunkEmbedding]:
    if not isinstance(vectors, Sequence) or isinstance(vectors, (str, bytes)):
        raise _BatchValidationError(
            f"Provider returned invalid embeddings container of type {type(vectors).__name__}."
        )
    if len(vectors) != len(batch):
        raise _BatchValidationError(
            f"Expected {len(batch)} vector(s) for batch, got {len(vectors)}."
        )

    paired: list[ChunkEmbedding] = []
    for chunk, raw_vector in zip(batch, vectors, strict=True):
        if not isinstance(raw_vector, Sequence) or isinstance(raw_vector, (str, bytes)):
            raise _BatchValidationError(
                f"Vector for chunk '{chunk.chunk_id}' is not a valid sequence."
            )
        if len(raw_vector) != expected_dimensions:
            raise _BatchValidationError(
                f"Vector for chunk '{chunk.chunk_id}' has dimension {len(raw_vector)}; "
                f"expected {expected_dimensions}."
            )

        validated_vector: list[float] = []
        for value in raw_vector:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise _BatchValidationError(
                    f"Vector for chunk '{chunk.chunk_id}' contains non-finite or non-numeric values."
                )
            validated_vector.append(float(value))

        paired.append(ChunkEmbedding(chunk_id=chunk.chunk_id, vector=validated_vector))

    return paired


def _classify_batch_exception(exc: Exception) -> tuple[str, int | None, bool, str]:
    if isinstance(exc, _BatchValidationError):
        return type(exc).__name__, None, False, str(exc)

    if isinstance(exc, EmbeddingError):
        status_code = exc.status_code if isinstance(exc.status_code, int) else None
        if exc.retryable is not None:
            retryable = exc.retryable
        else:
            retryable = _is_retryable_status_code(status_code)
        return type(exc).__name__, status_code, retryable, str(exc)

    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        status_code = (
            code if isinstance(code, int) and not isinstance(code, bool) and code > 0 else None
        )
        retryable = (
            _is_retryable_status_code(status_code)
            or isinstance(exc, errors.ServerError)
            or (
                status_code is None
                and getattr(exc, "status", None)
                in {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "INTERNAL"}
            )
        )
        return (
            type(exc).__name__,
            status_code,
            retryable,
            f"Gemini API error ({type(exc).__name__}, code={code}).",
        )

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return (
            type(exc).__name__,
            None,
            True,
            f"Transient network error during batch embedding ({type(exc).__name__}).",
        )

    return (
        type(exc).__name__,
        None,
        False,
        f"Batch embedding failed ({type(exc).__name__}).",
    )


def _is_retryable_status_code(status_code: int | None) -> bool:
    return status_code == 429 or (status_code is not None and 500 <= status_code < 600)


def _validate_pipeline_params(
    *,
    provider: GeminiEmbeddingProvider,
    batch_size: int,
    max_retries: int,
    initial_backoff_seconds: float,
    backoff_multiplier: float,
    sleep_fn: Callable[[float], None],
    on_progress: Callable[[int, int], None] | None,
) -> None:
    if provider is None:
        raise EmbeddingPipelineError("provider must not be None.")

    dimensions = getattr(provider, "dimensions", None)
    if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
        raise EmbeddingPipelineError("provider.dimensions must be a positive integer.")

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise EmbeddingPipelineError(f"batch_size must be a positive integer, got {batch_size!r}.")

    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise EmbeddingPipelineError(f"max_retries must be a non-negative integer, got {max_retries!r}.")

    if (
        isinstance(initial_backoff_seconds, bool)
        or not isinstance(initial_backoff_seconds, (int, float))
        or not math.isfinite(initial_backoff_seconds)
        or initial_backoff_seconds < 0
    ):
        raise EmbeddingPipelineError(
            "initial_backoff_seconds must be a finite non-negative number."
        )

    if (
        isinstance(backoff_multiplier, bool)
        or not isinstance(backoff_multiplier, (int, float))
        or not math.isfinite(backoff_multiplier)
        or backoff_multiplier < 1.0
    ):
        raise EmbeddingPipelineError(
            "backoff_multiplier must be a finite number >= 1.0."
        )

    if not callable(sleep_fn):
        raise EmbeddingPipelineError("sleep_fn must be callable.")
    if on_progress is not None and not callable(on_progress):
        raise EmbeddingPipelineError("on_progress must be callable when provided.")


def _validate_chunks(chunks: Sequence[EvidenceChunk]) -> list[EvidenceChunk]:
    if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
        raise EmbeddingPipelineError("chunks must be a sequence of EvidenceChunk objects.")

    chunk_list = list(chunks)
    if not chunk_list:
        raise EmbeddingPipelineError("chunks must not be empty.")

    seen_chunk_ids: set[str] = set()
    for idx, chunk in enumerate(chunk_list):
        if not isinstance(chunk, EvidenceChunk):
            raise EmbeddingPipelineError(
                f"Expected EvidenceChunk at index {idx}, got {type(chunk).__name__}."
            )
        if chunk.chunk_id in seen_chunk_ids:
            raise EmbeddingPipelineError(
                f"Duplicate chunk_id '{chunk.chunk_id}' in embedding pipeline input."
            )
        seen_chunk_ids.add(chunk.chunk_id)

    return chunk_list
