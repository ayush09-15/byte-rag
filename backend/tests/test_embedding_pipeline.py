from collections.abc import Iterable, Sequence
from types import SimpleNamespace

import pytest
from google.genai import errors

from app.embeddings.cohere import CohereEmbeddingProvider
from app.embeddings.gemini import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    EmbeddingError,
    GeminiEmbeddingProvider,
)
from app.embeddings.pipeline import (
    DEFAULT_BACKOFF_MULTIPLIER,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_INITIAL_BACKOFF_SECONDS,
    DEFAULT_INTER_BATCH_DELAY_SECONDS,
    DEFAULT_MAX_BACKOFF_SECONDS,
    DEFAULT_MAX_RETRY_AFTER_SECONDS,
    DEFAULT_MAX_RETRIES,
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
    assert DEFAULT_EMBEDDING_BATCH_SIZE == 25
    assert DEFAULT_MAX_RETRIES == 6
    assert DEFAULT_INITIAL_BACKOFF_SECONDS == 2.0
    assert DEFAULT_BACKOFF_MULTIPLIER == 2.0
    assert DEFAULT_MAX_BACKOFF_SECONDS == 60.0
    assert DEFAULT_MAX_RETRY_AFTER_SECONDS == 300.0
    assert DEFAULT_INTER_BATCH_DELAY_SECONDS == 2.0

    chunks = [_make_chunk(i) for i in range(5)]
    fake_client = _ScriptedClient([None, None, None])
    provider = GeminiEmbeddingProvider(client=fake_client)
    progress_events: list[tuple[int, int]] = []
    sleep_calls: list[float] = []

    result = embed_chunks_in_batches(
        chunks,
        provider,
        batch_size=2,
        inter_batch_delay_seconds=0.0,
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
        jitter_ratio=0.0,
        inter_batch_delay_seconds=0.0,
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
        jitter_ratio=0.0,
        inter_batch_delay_seconds=0.0,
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
        inter_batch_delay_seconds=0.0,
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
        inter_batch_delay_seconds=0.0,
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
        inter_batch_delay_seconds=0.0,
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


def test_exponential_backoff_cap_and_bounded_jitter() -> None:
    chunks = [_make_chunk(0), _make_chunk(1)]
    transient = errors.ServerError(503, {"error": {"message": "unavailable"}})

    # Exponential growth capped at max_backoff_seconds with deterministic injected jitter.
    fake_client = _ScriptedClient([transient, transient, transient, transient, None])
    sleeps: list[float] = []
    result = embed_chunks_in_batches(
        chunks,
        GeminiEmbeddingProvider(client=fake_client),
        batch_size=2,
        max_retries=4,
        initial_backoff_seconds=2.0,
        backoff_multiplier=2.0,
        max_backoff_seconds=5.0,
        jitter_ratio=0.25,
        jitter_fn=lambda base: base * 0.1,
        inter_batch_delay_seconds=0.0,
        sleep_fn=sleeps.append,
    )

    assert result.successful_batches == 1
    assert sleeps == [2.2, 4.4, 5.0, 5.0]
    assert all(delay <= 5.0 for delay in sleeps)

    # Even when jitter_fn requests maximum jitter, total local delay never exceeds max_backoff_seconds.
    max_jitter_client = _ScriptedClient([transient, transient, transient, None])
    max_jitter_sleeps: list[float] = []
    max_jitter_result = embed_chunks_in_batches(
        chunks,
        GeminiEmbeddingProvider(client=max_jitter_client),
        batch_size=2,
        max_retries=4,
        initial_backoff_seconds=2.0,
        backoff_multiplier=2.0,
        max_backoff_seconds=5.0,
        jitter_ratio=0.25,
        jitter_fn=lambda base: base * 10.0,
        inter_batch_delay_seconds=0.0,
        sleep_fn=max_jitter_sleeps.append,
    )
    assert max_jitter_result.successful_batches == 1
    assert max_jitter_sleeps == [2.5, 5.0, 5.0]
    assert all(delay <= 5.0 for delay in max_jitter_sleeps)

    # Default random jitter remains bounded within [base, min(base * (1 + jitter_ratio), max_backoff_seconds)].
    rand_client = _ScriptedClient([transient, transient, transient, None])
    rand_sleeps: list[float] = []
    embed_chunks_in_batches(
        chunks,
        GeminiEmbeddingProvider(client=rand_client),
        batch_size=2,
        max_retries=4,
        initial_backoff_seconds=2.0,
        backoff_multiplier=2.0,
        max_backoff_seconds=5.0,
        jitter_ratio=0.25,
        inter_batch_delay_seconds=0.0,
        sleep_fn=rand_sleeps.append,
    )
    assert 2.0 <= rand_sleeps[0] <= 2.5
    assert 4.0 <= rand_sleeps[1] <= 5.0
    assert rand_sleeps[2] == 5.0


def test_server_retry_delay_takes_precedence_over_shorter_backoff() -> None:
    chunks = [_make_chunk(0), _make_chunk(1)]

    # Attempt 0: server Retry-After=12s > exp_delay=2s -> sleeps 12s.
    # Attempt 1: server RetryInfo=1s < exp_delay=4s -> sleeps 4s.
    err_retry_after = errors.ClientError(
        429,
        {"error": {"message": "quota"}},
        response=SimpleNamespace(headers={"Retry-After": "12"}),
    )
    err_retry_info = errors.ClientError(
        429,
        {
            "error": {
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "1s"}
                ]
            }
        },
    )

    fake_client = _ScriptedClient([err_retry_after, err_retry_info, None])
    sleeps: list[float] = []
    result = embed_chunks_in_batches(
        chunks,
        GeminiEmbeddingProvider(client=fake_client),
        batch_size=2,
        max_retries=3,
        initial_backoff_seconds=2.0,
        backoff_multiplier=2.0,
        max_backoff_seconds=60.0,
        jitter_ratio=0.0,
        inter_batch_delay_seconds=0.0,
        sleep_fn=sleeps.append,
    )

    assert result.successful_batches == 1
    assert sleeps == [12.0, 4.0]

    # Permanent 403 error never retries even if a Retry-After header is present.
    perm_with_header = errors.ClientError(
        403,
        {"error": {"message": "forbidden"}},
        response=SimpleNamespace(headers={"Retry-After": "30"}),
    )
    perm_client = _ScriptedClient([perm_with_header])
    perm_sleeps: list[float] = []
    perm_result = embed_chunks_in_batches(
        chunks,
        GeminiEmbeddingProvider(client=perm_client),
        batch_size=2,
        max_retries=6,
        inter_batch_delay_seconds=0.0,
        sleep_fn=perm_sleeps.append,
    )
    assert perm_sleeps == []
    assert perm_result.batch_failures[0].attempts == 1
    assert perm_result.batch_failures[0].retryable is False

    # Server-directed wait larger than max_backoff_seconds (5s) yet <= max_retry_after_seconds (300s)
    # is respected separately and never clamped down to max_backoff_seconds.
    err_above_local_cap = errors.ClientError(
        429,
        {"error": {"message": "quota"}},
        response=SimpleNamespace(headers={"Retry-After": "120"}),
    )
    sep_client = _ScriptedClient([err_above_local_cap, None])
    sep_sleeps: list[float] = []
    sep_res = embed_chunks_in_batches(
        chunks,
        GeminiEmbeddingProvider(client=sep_client),
        batch_size=2,
        max_retries=2,
        initial_backoff_seconds=2.0,
        max_backoff_seconds=5.0,
        max_retry_after_seconds=300.0,
        jitter_ratio=0.25,
        jitter_fn=lambda base: base,
        inter_batch_delay_seconds=0.0,
        sleep_fn=sep_sleeps.append,
    )
    assert sep_res.successful_batches == 1
    assert sep_sleeps == [120.0]


@pytest.mark.parametrize(
    "oversized_exc",
    [
        errors.ClientError(
            429,
            {"error": {"message": "quota raw-secret-header"}},
            response=SimpleNamespace(headers={"Retry-After": "86400", "Authorization": "Bearer secret"}),
        ),
        errors.ClientError(
            429,
            {"error": {"message": "quota huge-float"}},
            response=SimpleNamespace(headers={"Retry-After": "1e308"}),
        ),
        errors.ClientError(
            429,
            {"error": {"message": "quota far-future"}},
            response=SimpleNamespace(headers={"Retry-After": "Wed, 31 Dec 2099 23:59:59 GMT"}),
        ),
        errors.ClientError(
            429,
            {
                "error": {
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "999999999s",
                        }
                    ]
                }
            },
        ),
    ],
)
def test_excessive_server_retry_delay_defers_batch_cleanly_without_early_retry(
    oversized_exc: Exception,
) -> None:
    chunks = [_make_chunk(0), _make_chunk(1)]
    fake_client = _ScriptedClient([oversized_exc, None])
    sleeps: list[float] = []

    result = embed_chunks_in_batches(
        chunks,
        GeminiEmbeddingProvider(client=fake_client),
        batch_size=2,
        max_retries=6,
        max_backoff_seconds=60.0,
        max_retry_after_seconds=300.0,
        inter_batch_delay_seconds=0.0,
        sleep_fn=sleeps.append,
    )

    assert len(fake_client.models.calls) == 1
    assert sleeps == []
    assert result.successful_batches == 0
    assert result.failed_batches == 1
    assert result.failed_chunk_ids == [c.chunk_id for c in chunks]

    failure = result.batch_failures[0]
    assert failure.status_code == 429
    assert failure.retryable is True
    assert failure.attempts == 1
    assert "deferred" in failure.message.lower()
    assert "300.00s" in failure.message
    assert "raw-secret-header" not in failure.message
    assert "Bearer secret" not in failure.message


def test_inter_batch_pacing_sleeps_between_batches_and_skips_after_final_batch() -> None:
    chunks = [_make_chunk(i) for i in range(5)]

    # 3 batches (2, 2, 1): sleeps 2.0s after batch 0 and batch 1, never after final batch 2.
    multi_client = _ScriptedClient([None, None, None])
    sleeps_multi: list[float] = []
    result = embed_chunks_in_batches(
        chunks,
        GeminiEmbeddingProvider(client=multi_client),
        batch_size=2,
        inter_batch_delay_seconds=2.0,
        sleep_fn=sleeps_multi.append,
    )
    assert result.total_batches == 3
    assert result.successful_batches == 3
    assert sleeps_multi == [2.0, 2.0]

    # Single batch (1 total): zero pacing sleep calls.
    single_client = _ScriptedClient([None])
    sleeps_single: list[float] = []
    single_res = embed_chunks_in_batches(
        chunks[:2],
        GeminiEmbeddingProvider(client=single_client),
        batch_size=25,
        inter_batch_delay_seconds=2.0,
        sleep_fn=sleeps_single.append,
    )
    assert single_res.total_batches == 1
    assert sleeps_single == []


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"max_backoff_seconds": 0},
        {"max_backoff_seconds": -5.0},
        {"max_retry_after_seconds": 0},
        {"max_retry_after_seconds": -1.0},
        {"max_retry_after_seconds": float("inf")},
        {"max_retry_after_seconds": float("nan")},
        {"max_retry_after_seconds": True},
        {"inter_batch_delay_seconds": -0.1},
        {"inter_batch_delay_seconds": True},
        {"jitter_ratio": -0.1},
        {"jitter_ratio": 1.5},
        {"jitter_fn": "not-callable"},
    ],
)
def test_invalid_rate_limit_parameters_make_no_api_calls(bad_kwargs: dict[str, object]) -> None:
    fake_client = _ScriptedClient([])
    provider = GeminiEmbeddingProvider(client=fake_client)

    with pytest.raises(EmbeddingPipelineError):
        embed_chunks_in_batches([_make_chunk(0)], provider, **bad_kwargs)  # type: ignore[arg-type]

    assert fake_client.models.calls == []


def test_shared_batch_pipeline_works_with_cohere_provider_and_retry_after() -> None:
    from cohere.errors import TooManyRequestsError
    from cohere.types import EmbedByTypeResponseEmbeddings

    class _ScriptedCohereClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def embed(self, *, model, texts, input_type, output_dimension, embedding_types):
            call_idx = len(self.calls)
            self.calls.append(
                {
                    "model": model,
                    "texts": list(texts),
                    "input_type": input_type,
                    "output_dimension": output_dimension,
                    "embedding_types": list(embedding_types),
                }
            )
            if call_idx == 0:
                raise TooManyRequestsError(
                    body={"message": "cohere rate limit secret-body"},
                    headers={"Retry-After": "4", "Authorization": "Bearer secret"},
                )
            vectors = [_vector_for_text(t, output_dimension) for t in texts]
            return SimpleNamespace(
                embeddings=EmbedByTypeResponseEmbeddings(float_=vectors)
            )

    chunks = [_make_chunk(i) for i in range(3)]
    cohere_client = _ScriptedCohereClient()
    provider = CohereEmbeddingProvider(client=cohere_client)
    sleeps: list[float] = []

    result = embed_chunks_in_batches(
        chunks,
        provider,
        batch_size=2,
        max_retries=2,
        initial_backoff_seconds=1.0,
        jitter_ratio=0.0,
        inter_batch_delay_seconds=1.5,
        sleep_fn=sleeps.append,
    )

    assert result.total_batches == 2
    assert result.successful_batches == 2
    assert result.failed_batches == 0
    # Retry wait 4.0s (server Retry-After), inter-batch delay 1.5s, no sleep after batch 1.
    assert sleeps == [4.0, 1.5]
    assert len(cohere_client.calls) == 3
    assert all(call["input_type"] == "search_document" for call in cohere_client.calls)
    assert all(call["output_dimension"] == 1536 for call in cohere_client.calls)
    assert [e.chunk_id for e in result.embeddings] == [c.chunk_id for c in chunks]
    for chunk, item in zip(chunks, result.embeddings, strict=True):
        assert item.vector == _vector_for_text(chunk.content)
