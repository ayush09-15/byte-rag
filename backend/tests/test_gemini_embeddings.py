from types import SimpleNamespace

import pytest
from google.genai import errors
from pydantic import SecretStr

from app.core.config import Settings
from app.embeddings.gemini import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    TASK_TYPE_DOCUMENT,
    TASK_TYPE_QUERY,
    EmbeddingError,
    GeminiEmbeddingProvider,
)
from app.schemas.chunk import EvidenceChunk
from app.schemas.evidence import SourceType


class _FakeModels:
    def __init__(self, responses: list[list[float]] | None = None, exc: Exception | None = None) -> None:
        self._responses = responses
        self._exc = exc
        self.calls: list[dict[str, object]] = []

    def embed_content(self, *, model: str, contents, config) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._exc is not None:
            raise self._exc
        vectors = self._responses
        if vectors is None:
            count = len(contents) if isinstance(contents, list) else 1
            vectors = [[0.25] * DEFAULT_EMBEDDING_DIMENSIONS for _ in range(count)]
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=vec) for vec in vectors]
        )


class _FakeClient:
    def __init__(self, responses: list[list[float]] | None = None, exc: Exception | None = None) -> None:
        self.models = _FakeModels(responses=responses, exc=exc)


def _make_settings(api_key: str | None) -> Settings:
    return Settings(
        _env_file=None,
        google_api_key=SecretStr(api_key) if api_key is not None else None,
    )


def test_embed_document_and_documents_use_retrieval_document_task_type() -> None:
    fake_client = _FakeClient()
    provider = GeminiEmbeddingProvider(client=fake_client)

    single = provider.embed_document("Creator payout escalation memo.")
    assert len(single) == DEFAULT_EMBEDDING_DIMENSIONS
    assert single[0] == 0.25

    first_call = fake_client.models.calls[0]
    assert first_call["model"] == DEFAULT_EMBEDDING_MODEL
    assert first_call["contents"] == ["Creator payout escalation memo."]
    assert first_call["config"].task_type == TASK_TYPE_DOCUMENT
    assert first_call["config"].output_dimensionality == DEFAULT_EMBEDDING_DIMENSIONS

    batch = provider.embed_documents(["Chunk one", "Chunk two"])
    assert len(batch) == 2
    assert all(len(vec) == DEFAULT_EMBEDDING_DIMENSIONS for vec in batch)
    assert fake_client.models.calls[1]["contents"] == ["Chunk one", "Chunk two"]
    assert fake_client.models.calls[1]["config"].task_type == TASK_TYPE_DOCUMENT


def test_embed_chunks_embeds_evidence_chunk_content() -> None:
    fake_client = _FakeClient()
    provider = GeminiEmbeddingProvider(client=fake_client)
    chunks = [
        EvidenceChunk(
            chunk_id="doc:Policy.pdf:p1:c0",
            parent_evidence_id="doc:Policy.pdf:p1",
            source_type=SourceType.DOCUMENT,
            source_file="documents/Policy.pdf",
            source_record_id="p1",
            chunk_index=0,
            total_chunks=1,
            content="Approval policy for escalated payouts.",
            citation="[DOC: Policy.pdf#p1]",
        )
    ]

    vectors = provider.embed_chunks(chunks)

    assert len(vectors) == 1
    assert len(vectors[0]) == DEFAULT_EMBEDDING_DIMENSIONS
    assert fake_client.models.calls[0]["contents"] == ["Approval policy for escalated payouts."]
    assert fake_client.models.calls[0]["config"].task_type == TASK_TYPE_DOCUMENT


def test_embed_query_uses_retrieval_query_task_type() -> None:
    fake_client = _FakeClient()
    provider = GeminiEmbeddingProvider(client=fake_client)

    vector = provider.embed_query("Why were creator payouts delayed?")

    assert len(vector) == DEFAULT_EMBEDDING_DIMENSIONS
    call = fake_client.models.calls[0]
    assert call["model"] == DEFAULT_EMBEDDING_MODEL
    assert call["contents"] == ["Why were creator payouts delayed?"]
    assert call["config"].task_type == TASK_TYPE_QUERY
    assert call["config"].output_dimensionality == DEFAULT_EMBEDDING_DIMENSIONS


def test_provider_reads_api_key_from_settings_without_exposing_secret(monkeypatch) -> None:
    captured_keys: list[str | None] = []
    fake_client = _FakeClient()

    def _fake_genai_client(*, api_key: str | None = None):
        captured_keys.append(api_key)
        return fake_client

    monkeypatch.setattr("app.embeddings.gemini.genai.Client", _fake_genai_client)
    provider = GeminiEmbeddingProvider(settings=_make_settings("synthetic-secret-key"))

    vector = provider.embed_query("check key wiring")

    assert captured_keys == ["synthetic-secret-key"]
    assert len(vector) == DEFAULT_EMBEDDING_DIMENSIONS


@pytest.mark.parametrize("api_key", [None, "", "   "])
def test_missing_or_blank_api_key_raises_embedding_error(api_key: str | None) -> None:
    with pytest.raises(EmbeddingError, match="GOOGLE_API_KEY"):
        GeminiEmbeddingProvider(settings=_make_settings(api_key))


@pytest.mark.parametrize("blank_text", ["", "   ", "\n\t"])
def test_empty_single_inputs_raise_embedding_error(blank_text: str) -> None:
    fake_client = _FakeClient()
    provider = GeminiEmbeddingProvider(client=fake_client)

    with pytest.raises(EmbeddingError, match="empty"):
        provider.embed_document(blank_text)

    with pytest.raises(EmbeddingError, match="empty"):
        provider.embed_query(blank_text)

    assert fake_client.models.calls == []


def test_empty_batches_and_blank_batch_items_raise_embedding_error() -> None:
    fake_client = _FakeClient()
    provider = GeminiEmbeddingProvider(client=fake_client)

    with pytest.raises(EmbeddingError, match="empty"):
        provider.embed_documents([])

    with pytest.raises(EmbeddingError, match="empty"):
        provider.embed_documents(["valid text", "   "])

    with pytest.raises(EmbeddingError, match="empty"):
        provider.embed_chunks([])

    assert fake_client.models.calls == []


def test_invalid_returned_dimensions_and_counts_raise_embedding_error() -> None:
    wrong_dim_provider = GeminiEmbeddingProvider(client=_FakeClient(responses=[[0.1] * 768]))
    with pytest.raises(EmbeddingError, match="expected 1536"):
        wrong_dim_provider.embed_query("test query")

    empty_resp_provider = GeminiEmbeddingProvider(client=_FakeClient(responses=[]))
    with pytest.raises(EmbeddingError, match="Expected 1 embedding"):
        empty_resp_provider.embed_document("test doc")

    non_finite_provider = GeminiEmbeddingProvider(
        client=_FakeClient(responses=[[float("nan")] + [0.1] * (DEFAULT_EMBEDDING_DIMENSIONS - 1)])
    )
    with pytest.raises(EmbeddingError, match="non-finite"):
        non_finite_provider.embed_query("test query")


def test_sdk_error_wrapped_without_exposing_raw_credentials() -> None:
    api_err = errors.APIError(
        code=403,
        response_json={"error": {"message": "forbidden raw-secret-token"}},
    )
    provider = GeminiEmbeddingProvider(client=_FakeClient(exc=api_err))

    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed_query("test query")

    message = str(exc_info.value)
    assert "APIError" in message
    assert "403" in message
    assert "raw-secret-token" not in message
    assert exc_info.value.retry_after_seconds is None


def test_extracts_numeric_http_retry_after_without_exposing_headers() -> None:
    resp = SimpleNamespace(headers={"Retry-After": "12.5", "Authorization": "Bearer secret-hdr"})
    api_err = errors.ClientError(
        429,
        {"error": {"message": "rate limited raw-payload-secret"}},
        response=resp,
    )
    provider = GeminiEmbeddingProvider(client=_FakeClient(exc=api_err))

    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed_query("test query")

    err = exc_info.value
    assert err.status_code == 429
    assert err.retryable is True
    assert err.retry_after_seconds == 12.5
    assert "secret-hdr" not in str(err)
    assert "raw-payload-secret" not in str(err)


def test_extracts_google_retry_info_delay_from_error_details() -> None:
    api_err = errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Quota exceeded sensitive-detail",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.Help", "links": []},
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "35s"},
                ],
            }
        },
    )
    provider = GeminiEmbeddingProvider(client=_FakeClient(exc=api_err))

    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed_query("test query")

    err = exc_info.value
    assert err.status_code == 429
    assert err.retryable is True
    assert err.retry_after_seconds == 35.0
    assert "sensitive-detail" not in str(err)

    ms_err = errors.ClientError(
        429,
        {
            "error": {
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "1500ms"},
                ]
            }
        },
    )
    with pytest.raises(EmbeddingError) as ms_exc:
        GeminiEmbeddingProvider(client=_FakeClient(exc=ms_err)).embed_query("q")
    assert ms_exc.value.retry_after_seconds == 1.5


@pytest.mark.parametrize(
    ("header_val", "details_payload"),
    [
        ("not-a-number", {}),
        ("-10", {}),
        ("nan", {}),
        ("inf", {}),
        (None, {"error": {"details": "malformed-not-list"}}),
        (None, {"error": {"details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "-4s"}]}}),
        (None, {"error": {"details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "abc"}]}}),
    ],
)
def test_malformed_retry_hints_safely_ignored(
    header_val: str | None,
    details_payload: dict[str, object],
) -> None:
    resp = SimpleNamespace(headers={"Retry-After": header_val}) if header_val is not None else None
    api_err = errors.ClientError(429, details_payload, response=resp)
    provider = GeminiEmbeddingProvider(client=_FakeClient(exc=api_err))

    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed_query("test query")

    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True
    assert exc_info.value.retry_after_seconds is None


def test_permanent_error_ignores_retry_after_header() -> None:
    resp = SimpleNamespace(headers={"Retry-After": "60"})
    api_err = errors.ClientError(403, {"error": {"message": "forbidden"}}, response=resp)
    provider = GeminiEmbeddingProvider(client=_FakeClient(exc=api_err))

    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed_query("test query")

    assert exc_info.value.status_code == 403
    assert exc_info.value.retryable is False
    assert exc_info.value.retry_after_seconds is None


def test_extracts_large_finite_and_far_future_retry_hints_and_rejects_overflow() -> None:
    # Extremely large finite numeric Retry-After is preserved without crashing or leaking headers.
    large_resp = SimpleNamespace(headers={"Retry-After": "999999999", "Authorization": "secret"})
    large_err = errors.ClientError(429, {"error": {"message": "quota"}}, response=large_resp)
    with pytest.raises(EmbeddingError) as large_exc:
        GeminiEmbeddingProvider(client=_FakeClient(exc=large_err)).embed_query("q")
    assert large_exc.value.retryable is True
    assert large_exc.value.retry_after_seconds == 999999999.0
    assert "secret" not in str(large_exc.value)

    # Numeric string overflowing IEEE float resolves to inf and is safely rejected.
    overflow_resp = SimpleNamespace(headers={"Retry-After": "1e400"})
    overflow_err = errors.ClientError(429, {"error": {}}, response=overflow_resp)
    with pytest.raises(EmbeddingError) as overflow_exc:
        GeminiEmbeddingProvider(client=_FakeClient(exc=overflow_err)).embed_query("q")
    assert overflow_exc.value.retryable is True
    assert overflow_exc.value.retry_after_seconds is None

    # Far-future HTTP-date yields a finite large positive wait; past HTTP-date clamps to 0.0.
    future_resp = SimpleNamespace(headers={"Retry-After": "Wed, 31 Dec 2099 23:59:59 GMT"})
    future_err = errors.ClientError(429, {"error": {}}, response=future_resp)
    with pytest.raises(EmbeddingError) as future_exc:
        GeminiEmbeddingProvider(client=_FakeClient(exc=future_err)).embed_query("q")
    assert future_exc.value.retryable is True
    assert future_exc.value.retry_after_seconds is not None
    assert future_exc.value.retry_after_seconds > 1_000_000_000.0

    past_resp = SimpleNamespace(headers={"Retry-After": "Wed, 01 Jan 2020 00:00:00 GMT"})
    past_err = errors.ClientError(429, {"error": {}}, response=past_resp)
    with pytest.raises(EmbeddingError) as past_exc:
        GeminiEmbeddingProvider(client=_FakeClient(exc=past_err)).embed_query("q")
    assert past_exc.value.retry_after_seconds == 0.0

    # Extremely large finite RetryInfo duration preserved; overflowing RetryInfo safely rejected.
    huge_rpc_err = errors.ClientError(
        429,
        {
            "error": {
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "999999999s"}
                ]
            }
        },
    )
    with pytest.raises(EmbeddingError) as huge_rpc_exc:
        GeminiEmbeddingProvider(client=_FakeClient(exc=huge_rpc_err)).embed_query("q")
    assert huge_rpc_exc.value.retry_after_seconds == 999999999.0

    overflow_rpc_err = errors.ClientError(
        429,
        {
            "error": {
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": ("9" * 400) + "s"}
                ]
            }
        },
    )
    with pytest.raises(EmbeddingError) as overflow_rpc_exc:
        GeminiEmbeddingProvider(client=_FakeClient(exc=overflow_rpc_err)).embed_query("q")
    assert overflow_rpc_exc.value.retry_after_seconds is None
