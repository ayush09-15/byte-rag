from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.embeddings.base import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    EmbeddingError,
    EmbeddingProvider,
)
from app.embeddings.cohere import CohereEmbeddingProvider
from app.schemas.chunk import SUPPORTED_CHUNK_SOURCE_TYPES
from app.schemas.evidence import Evidence, SourceType
from app.vectorstore.pinecone_store import (
    DEFAULT_VECTOR_DIMENSION,
    PineconeQueryMatch,
    PineconeStoreError,
    PineconeVectorStore,
)

DEFAULT_SEMANTIC_TOP_K = 8
MAX_SEMANTIC_TOP_K = 50


class SemanticSearchError(Exception):
    """Raised when semantic search validation, embedding, querying, or match conversion fails."""


@dataclass(frozen=True)
class SemanticSearchHit:
    """Single ranked Pinecone chunk match paired with normalized Evidence provenance."""

    chunk_id: str
    evidence: Evidence
    score: float
    citation: str
    source_type: SourceType
    chunk_index: int | None
    total_chunks: int | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SemanticSearchResult:
    """Structured result returned by SemanticRetriever.search()."""

    query: str
    index_name: str
    namespace: str
    top_k: int
    source_types: tuple[SourceType, ...]
    hits: tuple[SemanticSearchHit, ...]
    evidences: tuple[Evidence, ...]


class SemanticRetriever:
    """Retrieves ranked semantic evidence chunks via Cohere query embeddings and Pinecone."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: PineconeVectorStore | None = None,
        default_top_k: int = DEFAULT_SEMANTIC_TOP_K,
    ) -> None:
        self.default_top_k = _validate_top_k(default_top_k, param_name="default_top_k")
        resolved_settings = settings if settings is not None else get_settings()

        if embedding_provider is not None:
            provider: EmbeddingProvider = embedding_provider
        else:
            try:
                provider = CohereEmbeddingProvider(settings=resolved_settings)
            except EmbeddingError as exc:
                raise SemanticSearchError(f"Failed to initialize embedding provider: {exc}") from None
            except Exception as exc:  # noqa: BLE001
                raise SemanticSearchError(
                    f"Unexpected error initializing embedding provider ({type(exc).__name__})."
                ) from None

        if vector_store is not None:
            store = vector_store
        else:
            try:
                store = PineconeVectorStore(settings=resolved_settings)
            except PineconeStoreError as exc:
                raise SemanticSearchError(f"Failed to initialize vector store: {exc}") from None
            except Exception as exc:  # noqa: BLE001
                raise SemanticSearchError(
                    f"Unexpected error initializing vector store ({type(exc).__name__})."
                ) from None

        provider_dim = getattr(provider, "dimensions", None)
        if (
            isinstance(provider_dim, bool)
            or not isinstance(provider_dim, int)
            or provider_dim != DEFAULT_EMBEDDING_DIMENSIONS
        ):
            raise SemanticSearchError(
                f"Embedding provider dimension mismatch: got {provider_dim}, "
                f"expected {DEFAULT_EMBEDDING_DIMENSIONS}."
            )

        store_dim = getattr(store, "dimension", None)
        if (
            isinstance(store_dim, bool)
            or not isinstance(store_dim, int)
            or store_dim != DEFAULT_VECTOR_DIMENSION
            or store_dim != provider_dim
        ):
            raise SemanticSearchError(
                f"Vector store dimension mismatch: store={store_dim}, provider={provider_dim}, "
                f"expected {DEFAULT_VECTOR_DIMENSION}."
            )

        self.embedding_provider = provider
        self.vector_store = store

    def embed_query(self, query: str) -> list[float]:
        """Embed and validate a non-empty retrieval query vector."""
        normalized_query = _validate_query_text(query)

        try:
            raw_vector = self.embedding_provider.embed_query(normalized_query)
        except EmbeddingError as exc:
            raise SemanticSearchError(f"Semantic query embedding failed: {exc}") from None
        except Exception as exc:  # noqa: BLE001
            raise SemanticSearchError(
                f"Unexpected error during semantic query embedding ({type(exc).__name__})."
            ) from None

        return _validate_query_vector(raw_vector)

    def search_with_vector(
        self,
        query: str,
        query_vector: Sequence[float],
        *,
        top_k: int | None = None,
        source_types: Sequence[SourceType | str] | None = None,
        namespace: str | None = None,
    ) -> SemanticSearchResult:
        """Query Pinecone using a caller-supplied precomputed query embedding vector."""
        normalized_query = _validate_query_text(query)
        effective_top_k = (
            _validate_top_k(top_k, param_name="top_k")
            if top_k is not None
            else self.default_top_k
        )
        normalized_source_types = _normalize_source_types(source_types)
        target_namespace = _resolve_namespace(namespace, default_namespace=self.vector_store.namespace)
        validated_vector = _validate_query_vector(query_vector)

        return self._query_with_validated_vector(
            normalized_query=normalized_query,
            query_vector=validated_vector,
            top_k=effective_top_k,
            normalized_source_types=normalized_source_types,
            target_namespace=target_namespace,
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
        source_types: Sequence[SourceType | str] | None = None,
        namespace: str | None = None,
    ) -> SemanticSearchResult:
        """Embed a natural-language query, search Pinecone, and return normalized Evidence hits."""
        normalized_query = _validate_query_text(query)
        effective_top_k = (
            _validate_top_k(top_k, param_name="top_k")
            if top_k is not None
            else self.default_top_k
        )
        normalized_source_types = _normalize_source_types(source_types)
        target_namespace = _resolve_namespace(namespace, default_namespace=self.vector_store.namespace)

        query_vector = self.embed_query(normalized_query)
        return self._query_with_validated_vector(
            normalized_query=normalized_query,
            query_vector=query_vector,
            top_k=effective_top_k,
            normalized_source_types=normalized_source_types,
            target_namespace=target_namespace,
        )

    def _query_with_validated_vector(
        self,
        *,
        normalized_query: str,
        query_vector: list[float],
        top_k: int,
        normalized_source_types: tuple[SourceType, ...],
        target_namespace: str,
    ) -> SemanticSearchResult:
        metadata_filter = _build_source_type_filter(normalized_source_types)

        try:
            raw_matches = self.vector_store.query(
                query_vector,
                top_k=top_k,
                metadata_filter=metadata_filter,
                namespace=target_namespace,
                include_values=False,
            )
        except PineconeStoreError as exc:
            raise SemanticSearchError(f"Pinecone semantic query failed: {exc}") from None
        except Exception as exc:  # noqa: BLE001
            raise SemanticSearchError(
                f"Unexpected error during Pinecone semantic query ({type(exc).__name__})."
            ) from None

        hits: list[SemanticSearchHit] = []
        evidences: list[Evidence] = []
        seen_chunk_ids: set[str] = set()

        for match in raw_matches:
            hit = _match_to_hit(match)
            if hit.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(hit.chunk_id)
            hits.append(hit)
            evidences.append(hit.evidence)

        return SemanticSearchResult(
            query=normalized_query,
            index_name=self.vector_store.index_name,
            namespace=target_namespace,
            top_k=top_k,
            source_types=normalized_source_types,
            hits=tuple(hits),
            evidences=tuple(evidences),
        )


def _validate_query_text(query: object) -> str:
    if not isinstance(query, str) or not query.strip():
        raise SemanticSearchError("query must be a non-empty string.")
    return query.strip()


def _resolve_namespace(namespace: object, *, default_namespace: str) -> str:
    if namespace is None:
        return default_namespace
    if not isinstance(namespace, str) or not namespace.strip():
        raise SemanticSearchError("namespace must be a non-empty string.")
    return namespace.strip()


def _validate_query_vector(query_vector: object) -> list[float]:
    if isinstance(query_vector, (str, bytes)) or not isinstance(query_vector, Sequence):
        raise SemanticSearchError(
            f"Query embedding dimension mismatch: got 0, expected {DEFAULT_EMBEDDING_DIMENSIONS}."
        )
    if len(query_vector) != DEFAULT_EMBEDDING_DIMENSIONS:
        raise SemanticSearchError(
            f"Query embedding dimension mismatch: got {len(query_vector)}, "
            f"expected {DEFAULT_EMBEDDING_DIMENSIONS}."
        )
    validated: list[float] = []
    for idx, value in enumerate(query_vector):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise SemanticSearchError(
                f"Query embedding vector contains non-finite value at index {idx}."
            )
        validated.append(float(value))
    return validated


def _validate_top_k(value: object, *, param_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SemanticSearchError(f"{param_name} must be an integer between 1 and {MAX_SEMANTIC_TOP_K}.")
    if not (1 <= value <= MAX_SEMANTIC_TOP_K):
        raise SemanticSearchError(
            f"{param_name} must be between 1 and {MAX_SEMANTIC_TOP_K}, got {value}."
        )
    return value


def _normalize_source_types(
    source_types: Sequence[SourceType | str] | None,
) -> tuple[SourceType, ...]:
    if source_types is None:
        return ()
    if isinstance(source_types, (str, bytes)) or not isinstance(source_types, Sequence):
        raise SemanticSearchError("source_types must be a sequence of semantic SourceType values.")
    if not source_types:
        raise SemanticSearchError("source_types must not be empty when provided.")

    normalized: list[SourceType] = []
    seen: set[SourceType] = set()
    for item in source_types:
        if isinstance(item, SourceType):
            candidate = item
        elif isinstance(item, str) and item.strip():
            try:
                candidate = SourceType(item.strip().lower())
            except ValueError:
                raise SemanticSearchError(
                    f"Unsupported source_type '{item}' for semantic search."
                ) from None
        else:
            raise SemanticSearchError(
                f"Invalid source_type entry {item!r} for semantic search."
            )

        if candidate not in SUPPORTED_CHUNK_SOURCE_TYPES:
            raise SemanticSearchError(
                f"Source type '{candidate.value}' is not embedded in Pinecone; "
                "use structured retrieval paths for SQL, CSV, and LOG data."
            )
        if candidate not in seen:
            seen.add(candidate)
            normalized.append(candidate)

    return tuple(normalized)


def _build_source_type_filter(
    source_types: tuple[SourceType, ...],
) -> dict[str, Any] | None:
    if not source_types:
        return None
    if len(source_types) == 1:
        return {"source_type": {"$eq": source_types[0].value}}
    return {"source_type": {"$in": [st.value for st in source_types]}}


def _match_to_hit(match: PineconeQueryMatch) -> SemanticSearchHit:
    if not isinstance(match, PineconeQueryMatch):
        raise SemanticSearchError(
            f"Expected PineconeQueryMatch from vector store, got {type(match).__name__}."
        )

    chunk_id = _require_non_blank(match.chunk_id, field="chunk_id")
    citation = _require_non_blank(match.citation, field=f"citation for chunk '{chunk_id}'")
    source_file = _require_non_blank(match.source_file, field=f"source_file for chunk '{chunk_id}'")
    content = _require_non_blank(match.content, field=f"content for chunk '{chunk_id}'")
    raw_source_type = _require_non_blank(
        match.source_type,
        field=f"source_type for chunk '{chunk_id}'",
    )

    try:
        source_type = SourceType(raw_source_type)
    except ValueError:
        raise SemanticSearchError(
            f"Unsupported source_type '{raw_source_type}' returned for chunk '{chunk_id}'."
        ) from None

    if source_type not in SUPPORTED_CHUNK_SOURCE_TYPES:
        raise SemanticSearchError(
            f"Non-semantic source_type '{source_type.value}' returned for chunk '{chunk_id}'."
        )

    if (
        isinstance(match.score, bool)
        or not isinstance(match.score, (int, float))
        or not math.isfinite(match.score)
    ):
        raise SemanticSearchError(f"Invalid similarity score returned for chunk '{chunk_id}'.")
    score = float(match.score)

    raw_meta = match.metadata
    if not isinstance(raw_meta, Mapping):
        raise SemanticSearchError(f"Malformed metadata returned for chunk '{chunk_id}'.")
    metadata = copy.deepcopy(dict(raw_meta))

    if match.parent_evidence_id and isinstance(match.parent_evidence_id, str):
        parent_id = match.parent_evidence_id.strip()
        if parent_id and "parent_evidence_id" not in metadata:
            metadata["parent_evidence_id"] = parent_id

    raw_record_id = metadata.get("source_record_id")
    if raw_record_id is not None and not isinstance(raw_record_id, str):
        raise SemanticSearchError(
            f"Malformed source_record_id in metadata for chunk '{chunk_id}'."
        )
    source_record_id = _optional_non_blank(raw_record_id)

    raw_timestamp = metadata.get("timestamp_utc")
    if isinstance(raw_timestamp, str) and not raw_timestamp.strip():
        timestamp_utc: Any = None
    else:
        timestamp_utc = raw_timestamp

    try:
        evidence = Evidence(
            evidence_id=chunk_id,
            source_type=source_type,
            source_file=source_file,
            source_record_id=source_record_id,
            content=content,
            timestamp_utc=timestamp_utc,
            citation=citation,
            metadata=copy.deepcopy(metadata),
        )
    except ValidationError:
        raise SemanticSearchError(
            f"Pinecone match '{chunk_id}' failed Evidence provenance validation."
        ) from None

    chunk_index = (
        match.chunk_index
        if isinstance(match.chunk_index, int) and not isinstance(match.chunk_index, bool)
        else None
    )
    total_chunks = (
        match.total_chunks
        if isinstance(match.total_chunks, int) and not isinstance(match.total_chunks, bool)
        else None
    )

    return SemanticSearchHit(
        chunk_id=chunk_id,
        evidence=evidence,
        score=score,
        citation=citation,
        source_type=source_type,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        metadata=metadata,
    )


def _require_non_blank(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SemanticSearchError(f"Pinecone match is missing valid non-empty {field}.")
    return value


def _optional_non_blank(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None
