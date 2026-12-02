from __future__ import annotations

from collections.abc import Iterable, Sequence

import cohere
import httpx
from cohere.core.api_error import ApiError
from cohere.errors import (
    GatewayTimeoutError,
    InternalServerError,
    ServiceUnavailableError,
    TooManyRequestsError,
)

from app.core.config import Settings, get_settings
from app.embeddings.base import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    EmbeddingError,
    is_retryable_http_status,
    parse_http_retry_after_headers,
    validate_embedding_vectors,
    validate_non_blank_text,
    validate_provider_config,
)
from app.schemas.chunk import EvidenceChunk

DEFAULT_COHERE_EMBEDDING_MODEL = "embed-v4.0"
COHERE_INPUT_TYPE_DOCUMENT = "search_document"
COHERE_INPUT_TYPE_QUERY = "search_query"
COHERE_EMBEDDING_TYPE_FLOAT = "float"


class CohereEmbeddingProvider:
    """Generates document and query embeddings using Cohere SDK v2."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str = DEFAULT_COHERE_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        client: cohere.ClientV2 | None = None,
    ) -> None:
        self.model, self.dimensions = validate_provider_config(model, dimensions)

        if client is not None:
            self._client = client
            return

        resolved_settings = settings if settings is not None else get_settings()
        if resolved_settings.cohere_api_key is None:
            raise EmbeddingError("COHERE_API_KEY is not configured.")

        api_key = resolved_settings.cohere_api_key.get_secret_value().strip()
        if not api_key:
            raise EmbeddingError("COHERE_API_KEY is empty.")

        self._client = cohere.ClientV2(api_key=api_key)

    def embed_document(self, text: str) -> list[float]:
        """Generate an embedding vector for a single document text."""
        validate_non_blank_text(text)
        return self._embed_batch([text], input_type=COHERE_INPUT_TYPE_DOCUMENT)[0]

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        """Generate embedding vectors for one or more document texts."""
        text_list = list(texts)
        if not text_list:
            raise EmbeddingError("Document texts must not be empty.")
        for idx, text in enumerate(text_list):
            validate_non_blank_text(text, index=idx)
        return self._embed_batch(text_list, input_type=COHERE_INPUT_TYPE_DOCUMENT)

    def embed_chunks(
        self, chunks: Sequence[EvidenceChunk] | Iterable[EvidenceChunk]
    ) -> list[list[float]]:
        """Generate document embedding vectors for semantic EvidenceChunk records."""
        chunk_list = list(chunks)
        if not chunk_list:
            raise EmbeddingError("Evidence chunks must not be empty.")
        return self.embed_documents(chunk.content for chunk in chunk_list)

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a single retrieval query."""
        validate_non_blank_text(query)
        return self._embed_batch([query], input_type=COHERE_INPUT_TYPE_QUERY)[0]

    def _embed_batch(self, texts: list[str], *, input_type: str) -> list[list[float]]:
        try:
            response = self._client.embed(
                model=self.model,
                texts=texts,
                input_type=input_type,
                output_dimension=self.dimensions,
                embedding_types=[COHERE_EMBEDDING_TYPE_FLOAT],
            )
        except ApiError as exc:
            status_code = _extract_cohere_status_code(exc)
            is_retryable = _is_retryable_cohere_error(exc, status_code)
            headers = getattr(exc, "headers", None)
            if headers is None:
                headers = getattr(getattr(exc, "response", None), "headers", None)
            retry_after_seconds = (
                parse_http_retry_after_headers(headers) if is_retryable else None
            )
            raise EmbeddingError(
                f"Cohere embedding request failed ({type(exc).__name__}, status={status_code}).",
                status_code=status_code,
                retryable=is_retryable,
                retry_after_seconds=retry_after_seconds,
            ) from None
        except (TimeoutError, ConnectionError, httpx.TransportError) as exc:
            raise EmbeddingError(
                f"Transient network error during Cohere embedding request ({type(exc).__name__}).",
                retryable=True,
            ) from None
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(
                f"Unexpected error during Cohere embedding request ({type(exc).__name__}).",
                retryable=False,
            ) from None

        embeddings_obj = getattr(response, "embeddings", None)
        raw_vectors = getattr(embeddings_obj, "float_", None)
        if raw_vectors is None and embeddings_obj is not None:
            raw_vectors = getattr(embeddings_obj, "float", None)

        return validate_embedding_vectors(
            raw_vectors,
            expected_count=len(texts),
            expected_dimensions=self.dimensions,
        )


def _extract_cohere_status_code(exc: ApiError) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int) and not isinstance(code, bool) and code > 0:
        return code
    return None


def _is_retryable_cohere_error(exc: ApiError, status_code: int | None) -> bool:
    if is_retryable_http_status(status_code):
        return True
    if isinstance(
        exc,
        (
            TooManyRequestsError,
            InternalServerError,
            ServiceUnavailableError,
            GatewayTimeoutError,
        ),
    ):
        return True
    return False
