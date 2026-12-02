from collections.abc import Iterable, Sequence
from types import SimpleNamespace

import pytest
from google.genai import errors

from app.embeddings.gemini import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    EmbeddingError,
    GeminiEmbeddingProvider,
)
from app.embeddings.pipeline import (
    DEFAULT_EMBEDDING_BATCH_SIZE,
    EmbeddingPipelineError,
    EmbeddingPipelineResult,
    embed_chunks_in_batches,
)
from app.schemas.chunk import EvidenceChunk
from app.schemas.evidence import SourceType


def _make_chunk(idx: int, *, chunk_id: str | None = None) -> EvidenceChunk:
    cid = chunk_id or f"doc:Policy.pdf:p1:c{idx}"
    return EvidenceChunk(
        chunk_id=cid,
        parent_evidence_id="doc:Policy.pdf:p1",
        source_type=SourceType.DOCUMENT,
        source_file="documents/Policy.pdf",
        source_record_id="p1",
        chunk_index=idx,
        total_chunks=10,
        content=f"Evidence chunk payload #{idx}",
        citation="[DOC: Policy.pdf#p1]",
    )


def _vector_for_text(text: str, dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS) -> list[float]:
    seed = float(sum(ord(ch) for ch in text))
    return [seed + (offset * 0.001) for offset in range(dimensions)]


class _ScriptedModels:
    def __init__(
        self,
        outcomes_by_call: Sequence[Exception | list[list[float]] | None],
        *,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
    ) -> None:
        self._outcomes = list(outcomes_by_call)
        self._dimensions = dimensions
        self.calls: list[list[str]] = []

    def embed_content(self, *, model: str, contents, config) -> SimpleNamespace:
        texts = list(contents)
        call_index = len(self.calls)
        self.calls.append(texts)

        outcome = self._outcomes[call_index] if call_index < len(self._outcomes) else None
        if isinstance(outcome, Exception):
            raise outcome

        vectors = outcome
        if vectors is None:
            vectors = [_vector_for_text(text, self._dimensions) for text in texts]
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=vec) for vec in vectors]
        )


class _ScriptedClient:
    def __init__(
        self,
        outcomes_by_call: Sequence[Exception | list[list[float]] | None],
        *,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
    ) -> None:
        self.models = _ScriptedModels(outcomes_by_call, dimensions=dimensions)


class _RawBatchProvider:
    """Custom provider double returning scripted raw outputs from embed_chunks()."""

    def __init__(
        self,
        outcomes_by_call: Sequence[Exception | list[list[float]]],
        *,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
    ) -> None:
        self.dimensions = dimensions
        self._outcomes = list(outcomes_by_call)
        self.calls: list[list[str]] = []

    def embed_chunks(self, chunks: Iterable[EvidenceChunk]) -> list[list[float]]:
        chunk_list = list(chunks)
        call_idx = len(self.calls)
        self.calls.append([chunk.chunk_id for chunk in chunk_list])
        outcome = self._outcomes[call_idx]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_default_batch_size_and_multi_batch_id_vector_mapping() -> None:
    assert DEFAULT_EMBEDDING_BATCH_SIZE == 50

    chunks = [_make_chunk(i) for i in range(5)]
    fake_client = _ScriptedClient([None, None, None])
    provider = GeminiEmbeddingProvider(client=fake_client)
    progress_events: list[tuple[int, int]] = []
    sleep_calls: list[float] = []

    result = embed_chunks_in_batches(
        chunks,
        provider,
        batch_size=2,
        sleep_fn=sleep_calls.append,
        on_progress=lambda completed, total: progress_events.append((completed, total)),
    )

    assert isinstance(result, EmbeddingPipelineResult)
    assert fake_client.models.calls == [
        ["Evidence chunk payload #0", "Evidence chunk payload #1"],
        ["Evidence chunk payload #2", "Evidence chunk payload #3"],
        ["Evidence chunk payload #4"],
    ]
    assert result.total_chunks == 5
    assert result.total_batches == 3
    assert result.completed_batches == 3
    assert result.successful_batches == 3
    assert result.failed_batches == 0
    assert result.failed_chunk_ids == []
    assert result.batch_failures == []
    assert sleep_calls == []
    assert progress_events == [(1, 3), (2, 3), (3, 3)]

    assert [item.chunk_id for item in result.embeddings] == [c.chunk_id for c in chunks]
    for chunk, item in zip(chunks, result.embeddings, strict=True):
        expected_vector = _vector_for_text(chunk.content)
        assert item.vector == expected_vector
        assert result.embeddings_by_chunk_id[chunk.chunk_id] == expected_vector


@pytest.mark.parametrize(
    "transient_exc",
    [
        errors.ClientError(429, {"error": {"message": "rate limit"}}),
        errors.ServerError(503, {"error": {"message": "service unavailable"}}),
        errors.APIError(500, {"error": {"message": "internal error"}}),
    ],
)
def test_retries_transient_api_failures_with_exponential_backoff(transient_exc: Exception) -> None:
    chunks = [_make_chunk(0), _make_chunk(1)]
    fake_client = _ScriptedClient([transient_exc, transient_exc, None])
    provider = GeminiEmbeddingProvider(client=fake_client)
    sleep_calls: list[float] = []

    result = embed_chunks_in_batches(
        chunks,
        provider,
        batch_size=2,
        max_retries=3,
        initial_backoff_seconds=0.5,
        backoff_multiplier=2.0,
        sleep_fn=sleep_calls.append,
    )

    assert len(fake_client.models.calls) == 3
    assert sleep_calls == [0.5, 1.0]
    assert result.successful_batches == 1
    assert result.failed_batches == 0
    assert result.failed_chunk_ids == []
    assert result.batch_failures == []
    assert [item.chunk_id for item in result.embeddings] == [c.chunk_id for c in chunks]


@pytest.mark.parametrize(
    ("permanent_exc", "expected_code"),
    [
        (errors.ClientError(401, {"error": {"message": "invalid token secret-xyz"}}), 401),
        (errors.ClientError(403, {"error": {"message": "permission denied secret-xyz"}}), 403),
        (errors.ClientError(400, {"error": {"message": "bad request"}}), 400),
    ],
)
def test_permanent_api_failures_do_not_retry_or_leak_secrets(
    permanent_exc: Exception,
    expected_code: int,
) -> None:
    chunks = [_make_chunk(0), _make_chunk(1)]
    fake_client = _ScriptedClient([permanent_exc])
    provider = GeminiEmbeddingProvider(client=fake_client)
    sleep_calls: list[float] = []

    result = embed_chunks_in_batches(
        chunks,
        provider,
        batch_size=2,
        max_retries=3,
        sleep_fn=sleep_calls.append,
    )

    assert len(fake_client.models.calls) == 1
    assert sleep_calls == []
    assert result.successful_batches == 0
    assert result.failed_batches == 1
    assert result.failed_chunk_ids == [c.chunk_id for c in chunks]
    assert len(result.batch_failures) == 1

    failure = result.batch_failures[0]
    assert failure.batch_index == 0
    assert failure.chunk_ids == tuple(c.chunk_id for c in chunks)
    assert failure.error_type == "EmbeddingError"
    assert failure.status_code == expected_code
    assert failure.retryable is False
    assert failure.attempts == 1
    assert "secret-xyz" not in failure.message


def test_continues_subsequent_batches_after_retry_exhaustion_and_permanent_failure() -> None:
    chunks = [_make_chunk(i) for i in range(6)]
    rate_limit = errors.ClientError(429, {"error": {"message": "quota hit"}})
    auth_error = errors.ClientError(403, {"error": {"message": "forbidden"}})

    # Batch 0: succeeds
    # Batch 1: exhausts 1 + 2 = 3 attempts on 429
    # Batch 2: succeeds despite Batch 1 failing
    fake_client_exhaust = _ScriptedClient([None, rate_limit, rate_limit, rate_limit, None])
    provider_exhaust = GeminiEmbeddingProvider(client=fake_client_exhaust)
    sleep_calls: list[float] = []
    progress_events: list[tuple[int, int]] = []

    exhaust_result = embed_chunks_in_batches(
        chunks,
        provider_exhaust,
        batch_size=2,
        max_retries=2,
        initial_backoff_seconds=1.0,
        backoff_multiplier=3.0,
        sleep_fn=sleep_calls.append,
        on_progress=lambda done, total: progress_events.append((done, total)),
    )

    assert sleep_calls == [1.0, 3.0]
    assert progress_events == [(1, 3), (2, 3), (3, 3)]
    assert exhaust_result.total_chunks == 6
    assert exhaust_result.total_batches == 3
    assert exhaust_result.completed_batches == 3
    assert exhaust_result.successful_batches == 2
    assert exhaust_result.failed_batches == 1
    assert exhaust_result.failed_chunk_ids == ["doc:Policy.pdf:p1:c2", "doc:Policy.pdf:p1:c3"]
    assert set(exhaust_result.embeddings_by_chunk_id) == {
        "doc:Policy.pdf:p1:c0",
        "doc:Policy.pdf:p1:c1",
        "doc:Policy.pdf:p1:c4",
        "doc:Policy.pdf:p1:c5",
    }
    assert exhaust_result.batch_failures[0].attempts == 3
    assert exhaust_result.batch_failures[0].status_code == 429
    assert exhaust_result.batch_failures[0].retryable is True

    # Batch 0 fails permanently (403); Batch 1 and Batch 2 still run and succeed.
    fake_client_perm = _ScriptedClient([auth_error, None, None])
    perm_result = embed_chunks_in_batches(
        chunks,
        GeminiEmbeddingProvider(client=fake_client_perm),
        batch_size=2,
        max_retries=2,
        sleep_fn=lambda _: pytest.fail("Permanent errors must not sleep"),
    )

    assert len(fake_client_perm.models.calls) == 3
    assert perm_result.successful_batches == 2
    assert perm_result.failed_batches == 1
    assert perm_result.failed_chunk_ids == ["doc:Policy.pdf:p1:c0", "doc:Policy.pdf:p1:c1"]
    assert [e.chunk_id for e in perm_result.embeddings] == [
        "doc:Policy.pdf:p1:c2",
        "doc:Policy.pdf:p1:c3",
        "doc:Policy.pdf:p1:c4",
        "doc:Policy.pdf:p1:c5",
    ]


def test_mismatched_vector_count_dimension_and_non_finite_recorded_without_retry() -> None:
    chunks = [_make_chunk(0), _make_chunk(1), _make_chunk(2), _make_chunk(3)]

    raw_provider = _RawBatchProvider(
        outcomes_by_call=[
            [[0.1] * DEFAULT_EMBEDDING_DIMENSIONS],  # count mismatch (1 instead of 2)
            [[0.2] * 768, [0.2] * DEFAULT_EMBEDDING_DIMENSIONS],  # dimension mismatch
        ]
    )
    sleep_calls: list[float] = []
    result = embed_chunks_in_batches(
        chunks,
        raw_provider,  # type: ignore[arg-type]
        batch_size=2,
        max_retries=3,
        sleep_fn=sleep_calls.append,
    )

    assert len(raw_provider.calls) == 2
    assert sleep_calls == []
    assert result.successful_batches == 0
    assert result.failed_batches == 2
    assert result.failed_chunk_ids == [c.chunk_id for c in chunks]
    assert result.batch_failures[0].attempts == 1
    assert result.batch_failures[0].retryable is False
    assert result.batch_failures[1].attempts == 1
    assert result.batch_failures[1].retryable is False

    # Provider-level dimension mismatch on batch 0 also does not retry and lets batch 1 succeed.
    fake_client = _ScriptedClient([[[0.5] * 512, [0.5] * 512], None])
    provider_result = embed_chunks_in_batches(
        chunks,
        GeminiEmbeddingProvider(client=fake_client),
        batch_size=2,
        max_retries=3,
        sleep_fn=lambda _: pytest.fail("Validation error must not retry"),
    )

    assert len(fake_client.models.calls) == 2
    assert provider_result.successful_batches == 1
    assert provider_result.failed_batches == 1
    assert provider_result.failed_chunk_ids == ["doc:Policy.pdf:p1:c0", "doc:Policy.pdf:p1:c1"]
    assert [e.chunk_id for e in provider_result.embeddings] == [
        "doc:Policy.pdf:p1:c2",
        "doc:Policy.pdf:p1:c3",
    ]


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"batch_size": 0},
        {"batch_size": -10},
        {"batch_size": True},
        {"max_retries": -1},
        {"max_retries": True},
        {"initial_backoff_seconds": -0.5},
        {"backoff_multiplier": 0.5},
    ],
)
def test_invalid_pipeline_arguments_make_no_api_calls(bad_kwargs: dict[str, object]) -> None:
    fake_client = _ScriptedClient([])
    provider = GeminiEmbeddingProvider(client=fake_client)

    with pytest.raises(EmbeddingPipelineError):
        embed_chunks_in_batches([_make_chunk(0)], provider, **bad_kwargs)  # type: ignore[arg-type]

    assert fake_client.models.calls == []


def test_empty_input_and_duplicate_chunk_ids_make_no_api_calls() -> None:
    fake_client = _ScriptedClient([])
    provider = GeminiEmbeddingProvider(client=fake_client)

    with pytest.raises(EmbeddingPipelineError, match="empty"):
        embed_chunks_in_batches([], provider)

    duplicate_chunks = [
        _make_chunk(0, chunk_id="doc:Policy.pdf:p1:c0"),
        _make_chunk(1, chunk_id="doc:Policy.pdf:p1:c0"),
    ]
    with pytest.raises(EmbeddingPipelineError, match="Duplicate chunk_id 'doc:Policy.pdf:p1:c0'"):
        embed_chunks_in_batches(duplicate_chunks, provider)

    assert fake_client.models.calls == []
