from types import SimpleNamespace

import httpx
import pytest
from cohere.core.api_error import ApiError
from cohere.errors import InternalServerError, ServiceUnavailableError, TooManyRequestsError
from cohere.types import EmbedByTypeResponseEmbeddings
from pydantic import SecretStr

from app.core.config import Settings
from app.embeddings import (
    COHERE_EMBEDDING_TYPE_FLOAT,
    COHERE_INPUT_TYPE_DOCUMENT,
    COHERE_INPUT_TYPE_QUERY,
    DEFAULT_COHERE_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_DIMENSIONS,
    CohereEmbeddingProvider,
    EmbeddingError,
    EmbeddingProvider,
    GeminiEmbeddingProvider,
)
from app.embeddings.gemini import EmbeddingError as GeminiImportedEmbeddingError
from app.schemas.chunk import EvidenceChunk
from app.schemas.evidence import SourceType


class _FakeCohereClient:
    def __init__(
        self,
        responses: list[list[float]] | None = None,
        exc: Exception | None = None,
        *,
        use_sdk_embeddings_model: bool = True,
        omit_float_attr: bool = False,
    ) -> None:
        self._responses = responses
        self._exc = exc
        self._use_sdk_embeddings_model = use_sdk_embeddings_model
        self._omit_float_attr = omit_float_attr
        self.calls: list[dict[str, object]] = []

    def embed(
        self,
        *,
        model: str,
        texts: list[str],
        input_type: str,
        output_dimension: int,
        embedding_types: list[str],
    ) -> SimpleNamespace:
        self.calls.append(
            {
                "model": model,
                "texts": list(texts),
                "input_type": input_type,
                "output_dimension": output_dimension,
                "embedding_types": list(embedding_types),
            }
        )
        if self._exc is not None:
            raise self._exc

        vectors = self._responses
        if vectors is None:
            vectors = [[0.25] * output_dimension for _ in texts]

        if self._omit_float_attr:
            return SimpleNamespace(embeddings=SimpleNamespace())
        if self._use_sdk_embeddings_model:
            return SimpleNamespace(
                embeddings=EmbedByTypeResponseEmbeddings(float_=vectors)
            )
        return SimpleNamespace(embeddings=SimpleNamespace(float_=vectors))


def _make_settings(api_key: str | None) -> Settings:
    return Settings(
        _env_file=None,
        cohere_api_key=SecretStr(api_key) if api_key is not None else None,
    )


def test_shared_interface_and_backward_compatible_imports() -> None:
    assert EmbeddingError is GeminiImportedEmbeddingError
    assert isinstance(CohereEmbeddingProvider(client=_FakeCohereClient()), EmbeddingProvider)
    assert isinstance(
        GeminiEmbeddingProvider(client=SimpleNamespace()),  # type: ignore[arg-type]
        EmbeddingProvider,
    )


def test_client_initialization_reads_secret_api_key_without_exposing(monkeypatch) -> None:
    captured_keys: list[str | None] = []
    fake_client = _FakeCohereClient()

    def _fake_client_v2(*, api_key: str | None = None):
        captured_keys.append(api_key)
        return fake_client

    monkeypatch.setattr("app.embeddings.cohere.cohere.ClientV2", _fake_client_v2)
    settings = _make_settings("synthetic-cohere-secret")
    assert "synthetic-cohere-secret" not in repr(settings)

    provider = CohereEmbeddingProvider(settings=settings)
    vector = provider.embed_query("check cohere key wiring")

    assert captured_keys == ["synthetic-cohere-secret"]
    assert provider.model == DEFAULT_COHERE_EMBEDDING_MODEL == "embed-v4.0"
    assert provider.dimensions == DEFAULT_EMBEDDING_DIMENSIONS == 1536
    assert len(vector) == 1536


@pytest.mark.parametrize("api_key", [None, "", "   "])
def test_missing_or_blank_api_key_raises_embedding_error(api_key: str | None) -> None:
    with pytest.raises(EmbeddingError, match="COHERE_API_KEY"):
        CohereEmbeddingProvider(settings=_make_settings(api_key))


@pytest.mark.parametrize("bad_kwargs", [{"model": ""}, {"model": "   "}, {"dimensions": 0}, {"dimensions": -5}, {"dimensions": True}])
def test_invalid_provider_config_raises_embedding_error(bad_kwargs: dict[str, object]) -> None:
    with pytest.raises(EmbeddingError):
        CohereEmbeddingProvider(client=_FakeCohereClient(), **bad_kwargs)  # type: ignore[arg-type]


def test_document_batch_chunks_and_query_use_expected_input_types_and_dimensions() -> None:
    fake_client = _FakeCohereClient()
    provider = CohereEmbeddingProvider(client=fake_client)

    single = provider.embed_document("Creator payout escalation memo.")
    assert len(single) == 1536
    assert single[0] == 0.25

    batch = provider.embed_documents(["Chunk one", "Chunk two"])
    assert len(batch) == 2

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
    chunk_vectors = provider.embed_chunks(chunks)
    assert len(chunk_vectors) == 1

    query_vec = provider.embed_query("Why were creator payouts delayed?")
    assert len(query_vec) == 1536

    assert [call["input_type"] for call in fake_client.calls] == [
        COHERE_INPUT_TYPE_DOCUMENT,
        COHERE_INPUT_TYPE_DOCUMENT,
        COHERE_INPUT_TYPE_DOCUMENT,
        COHERE_INPUT_TYPE_QUERY,
    ]
    assert COHERE_INPUT_TYPE_DOCUMENT == "search_document"
    assert COHERE_INPUT_TYPE_QUERY == "search_query"
    for call in fake_client.calls:
        assert call["model"] == "embed-v4.0"
        assert call["output_dimension"] == 1536
        assert call["embedding_types"] == [COHERE_EMBEDDING_TYPE_FLOAT]


def test_extracts_float_vectors_and_rejects_blank_inputs() -> None:
    expected = [[float(i) for i in range(DEFAULT_EMBEDDING_DIMENSIONS)]]
    provider = CohereEmbeddingProvider(
        client=_FakeCohereClient(responses=expected, use_sdk_embeddings_model=True)
    )
    vec = provider.embed_document("Valid evidence text.")
    assert vec == expected[0]
    assert all(isinstance(v, float) for v in vec)

    with pytest.raises(EmbeddingError, match="empty"):
        provider.embed_document("   ")
    with pytest.raises(EmbeddingError, match="empty"):
        provider.embed_query("")
    with pytest.raises(EmbeddingError, match="empty"):
        provider.embed_documents([])
    with pytest.raises(EmbeddingError, match="empty"):
        provider.embed_documents(["ok", "  "])
    with pytest.raises(EmbeddingError, match="empty"):
        provider.embed_chunks([])


def test_invalid_vector_counts_dimensions_and_non_finite_values() -> None:
    empty_provider = CohereEmbeddingProvider(client=_FakeCohereClient(responses=[]))
    with pytest.raises(EmbeddingError, match="Expected 1 embedding"):
        empty_provider.embed_document("doc")

    missing_float_provider = CohereEmbeddingProvider(
        client=_FakeCohereClient(omit_float_attr=True)
    )
    with pytest.raises(EmbeddingError, match="Expected 1 embedding"):
        missing_float_provider.embed_query("q")

    wrong_dim_provider = CohereEmbeddingProvider(
        client=_FakeCohereClient(responses=[[0.1] * 1024], use_sdk_embeddings_model=False)
    )
    with pytest.raises(EmbeddingError, match="expected 1536"):
        wrong_dim_provider.embed_query("q")

    nan_provider = CohereEmbeddingProvider(
        client=_FakeCohereClient(
            responses=[[float("nan")] + [0.1] * (DEFAULT_EMBEDDING_DIMENSIONS - 1)],
            use_sdk_embeddings_model=False,
        )
    )
    with pytest.raises(EmbeddingError, match="non-finite"):
        nan_provider.embed_query("q")

    inf_provider = CohereEmbeddingProvider(
        client=_FakeCohereClient(
            responses=[[float("inf")] + [0.1] * (DEFAULT_EMBEDDING_DIMENSIONS - 1)],
            use_sdk_embeddings_model=False,
        )
    )
    with pytest.raises(EmbeddingError, match="non-finite"):
        inf_provider.embed_query("q")

    bool_provider = CohereEmbeddingProvider(
        client=_FakeCohereClient(
            responses=[[True] + [0.1] * (DEFAULT_EMBEDDING_DIMENSIONS - 1)],  # type: ignore[list-item]
            use_sdk_embeddings_model=False,
        )
    )
    with pytest.raises(EmbeddingError, match="non-finite"):
        bool_provider.embed_query("q")


@pytest.mark.parametrize(
    ("sdk_exc", "expected_status", "expected_retry_after"),
    [
        (
            TooManyRequestsError(
                body={"message": "secret-payload-token"},
                headers={"Retry-After": "12.5", "Authorization": "Bearer top-secret"},
            ),
            429,
            12.5,
        ),
        (
            InternalServerError(
                body={"message": "secret-internal-trace"},
                headers={"retry-after": "5"},
            ),
            500,
            5.0,
        ),
        (
            ServiceUnavailableError(
                body={"message": "secret-unavailable"},
                headers={"Retry-After": "invalid-hint"},
            ),
            503,
            None,
        ),
        (
            ApiError(
                status_code=502,
                body={"detail": "secret-gateway"},
                headers={"Retry-After": "-3"},
            ),
            502,
            None,
        ),
    ],
)
def test_429_5xx_and_retry_after_handling_without_leaking_secrets(
    sdk_exc: Exception,
    expected_status: int,
    expected_retry_after: float | None,
) -> None:
    provider = CohereEmbeddingProvider(client=_FakeCohereClient(exc=sdk_exc))

    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed_query("test query")

    err = exc_info.value
    assert err.status_code == expected_status
    assert err.retryable is True
    assert err.retry_after_seconds == expected_retry_after
    assert "secret" not in str(err).lower()
    assert "bearer" not in str(err).lower()


def test_permanent_cohere_error_not_retryable_and_network_error_retryable() -> None:
    perm_exc = ApiError(
        status_code=401,
        body={"message": "invalid api key secret-token"},
        headers={"Retry-After": "60", "X-Api-Key": "secret-header"},
    )
    perm_provider = CohereEmbeddingProvider(client=_FakeCohereClient(exc=perm_exc))

    with pytest.raises(EmbeddingError) as perm_info:
        perm_provider.embed_query("q")

    assert perm_info.value.status_code == 401
    assert perm_info.value.retryable is False
    assert perm_info.value.retry_after_seconds is None
    assert "secret-token" not in str(perm_info.value)
    assert "secret-header" not in str(perm_info.value)

    net_provider = CohereEmbeddingProvider(
        client=_FakeCohereClient(exc=httpx.ReadTimeout("timed out raw-url?key=secret"))
    )
    with pytest.raises(EmbeddingError) as net_info:
        net_provider.embed_query("q")

    assert net_info.value.retryable is True
    assert net_info.value.status_code is None
    assert "raw-url" not in str(net_info.value)
