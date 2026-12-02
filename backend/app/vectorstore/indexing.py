from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings, get_settings
from app.embeddings.base import DEFAULT_EMBEDDING_DIMENSIONS, EmbeddingProvider
from app.embeddings.cohere import CohereEmbeddingProvider
from app.embeddings.gemini import GeminiEmbeddingProvider
from app.embeddings.pipeline import (
    DEFAULT_BACKOFF_MULTIPLIER,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_INITIAL_BACKOFF_SECONDS,
    DEFAULT_INTER_BATCH_DELAY_SECONDS,
    DEFAULT_JITTER_RATIO,
    DEFAULT_MAX_BACKOFF_SECONDS,
    DEFAULT_MAX_RETRY_AFTER_SECONDS,
    DEFAULT_MAX_RETRIES,
    EmbeddingPipelineResult,
    embed_chunks_in_batches,
)
from app.ingestion.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_evidences
from app.ingestion.semantic import load_semantic_evidences
from app.schemas.chunk import EvidenceChunk, SUPPORTED_CHUNK_SOURCE_TYPES
from app.schemas.evidence import Evidence
from app.vectorstore.pinecone_store import (
    DEFAULT_SIMILARITY_METRIC,
    DEFAULT_UPSERT_BATCH_SIZE,
    DEFAULT_VECTOR_DIMENSION,
    MAX_UPSERT_BATCH_SIZE,
    PineconeStoreError,
    PineconeUpsertResult,
    PineconeVectorStore,
)

REQUIRED_VECTOR_DIMENSION = DEFAULT_VECTOR_DIMENSION
REQUIRED_SIMILARITY_METRIC = DEFAULT_SIMILARITY_METRIC
DEFAULT_EMBEDDING_PROVIDER = "gemini"
SUPPORTED_EMBEDDING_PROVIDERS: tuple[str, ...] = ("gemini", "cohere")


class SemanticIndexingError(Exception):
    """Raised when semantic corpus indexing validation, pre-checks, or execution fail."""

    def __init__(
        self,
        message: str,
        *,
        embedding_result: EmbeddingPipelineResult | None = None,
    ) -> None:
        super().__init__(message)
        self.embedding_result = embedding_result


@dataclass(frozen=True)
class SemanticIndexResult:
    """Structured report returned by a dry-run or live semantic indexing run."""

    dataset_dir: Path
    index_name: str
    namespace: str
    dry_run: bool
    evidence_count: int
    evidence_counts_by_source: dict[str, int]
    chunk_count: int
    chunk_counts_by_source: dict[str, int]
    embedding_result: EmbeddingPipelineResult | None = None
    upsert_result: PineconeUpsertResult | None = None
    provider_name: str = DEFAULT_EMBEDDING_PROVIDER


def index_semantic_corpus(
    dataset_dir: Path | str | None = None,
    *,
    settings: Settings | None = None,
    provider_name: str = DEFAULT_EMBEDDING_PROVIDER,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: PineconeVectorStore | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    max_retries: int = DEFAULT_MAX_RETRIES,
    initial_backoff_seconds: float = DEFAULT_INITIAL_BACKOFF_SECONDS,
    backoff_multiplier: float = DEFAULT_BACKOFF_MULTIPLIER,
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
    max_retry_after_seconds: float = DEFAULT_MAX_RETRY_AFTER_SECONDS,
    inter_batch_delay_seconds: float = DEFAULT_INTER_BATCH_DELAY_SECONDS,
    jitter_ratio: float = DEFAULT_JITTER_RATIO,
    jitter_fn: Callable[[float], float] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    skip_failed: bool = False,
    dry_run: bool = False,
    on_embedding_progress: Callable[[int, int], None] | None = None,
) -> SemanticIndexResult:
    """Load, chunk, embed, and upsert semantic MWI Evidence records into Pinecone."""
    if not isinstance(dry_run, bool):
        raise SemanticIndexingError("dry_run must be a boolean.")
    if not isinstance(skip_failed, bool):
        raise SemanticIndexingError("skip_failed must be a boolean.")
    if (
        isinstance(embedding_batch_size, bool)
        or not isinstance(embedding_batch_size, int)
        or embedding_batch_size <= 0
    ):
        raise SemanticIndexingError(
            f"embedding_batch_size must be a positive integer, got {embedding_batch_size!r}."
        )
    if (
        isinstance(upsert_batch_size, bool)
        or not isinstance(upsert_batch_size, int)
        or not (1 <= upsert_batch_size <= MAX_UPSERT_BATCH_SIZE)
    ):
        raise SemanticIndexingError(
            f"upsert_batch_size must be between 1 and {MAX_UPSERT_BATCH_SIZE}, got {upsert_batch_size!r}."
        )

    normalized_provider = _normalize_provider_name(provider_name)

    resolved_settings = settings if settings is not None else get_settings()
    resolved_dataset_dir = _resolve_dataset_dir(dataset_dir, resolved_settings)

    evidences = load_semantic_evidences(dataset_dir=resolved_dataset_dir)
    if not evidences:
        raise SemanticIndexingError(
            f"No semantic Evidence records were loaded from: {resolved_dataset_dir}"
        )
    evidence_counts = _count_by_source_type(evidences, label="Evidence")

    chunks = chunk_evidences(
        evidences,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise SemanticIndexingError(
            f"No EvidenceChunk records were generated from: {resolved_dataset_dir}"
        )
    chunk_counts = _count_by_source_type(chunks, label="EvidenceChunk")

    if dry_run:
        return SemanticIndexResult(
            dataset_dir=resolved_dataset_dir,
            index_name=resolved_settings.pinecone_index_name,
            namespace=resolved_settings.pinecone_namespace,
            dry_run=True,
            evidence_count=len(evidences),
            evidence_counts_by_source=evidence_counts,
            chunk_count=len(chunks),
            chunk_counts_by_source=chunk_counts,
            embedding_result=None,
            upsert_result=None,
            provider_name=normalized_provider,
        )

    provider = _resolve_embedding_provider(
        resolved_settings,
        embedding_provider,
        provider_name=normalized_provider,
    )
    store = _resolve_and_verify_vector_store(resolved_settings, vector_store)

    embedding_result = embed_chunks_in_batches(
        chunks,
        provider,
        batch_size=embedding_batch_size,
        max_retries=max_retries,
        initial_backoff_seconds=initial_backoff_seconds,
        backoff_multiplier=backoff_multiplier,
        max_backoff_seconds=max_backoff_seconds,
        max_retry_after_seconds=max_retry_after_seconds,
        inter_batch_delay_seconds=inter_batch_delay_seconds,
        jitter_ratio=jitter_ratio,
        jitter_fn=jitter_fn,
        sleep_fn=sleep_fn,
        on_progress=on_embedding_progress,
    )

    if embedding_result.failed_chunk_ids and not skip_failed:
        raise SemanticIndexingError(
            f"Embedding failed for {len(embedding_result.failed_chunk_ids)} chunk(s) across "
            f"{embedding_result.failed_batches} batch(es); aborting Pinecone upsert under strict mode.",
            embedding_result=embedding_result,
        )

    upsert_result = store.upsert_chunks(
        chunks,
        embedding_result,
        batch_size=upsert_batch_size,
        skip_failed=skip_failed,
    )

    return SemanticIndexResult(
        dataset_dir=resolved_dataset_dir,
        index_name=store.index_name,
        namespace=store.namespace,
        dry_run=False,
        evidence_count=len(evidences),
        evidence_counts_by_source=evidence_counts,
        chunk_count=len(chunks),
        chunk_counts_by_source=chunk_counts,
        embedding_result=embedding_result,
        upsert_result=upsert_result,
        provider_name=normalized_provider,
    )


def _normalize_provider_name(provider_name: object) -> str:
    if not isinstance(provider_name, str) or not provider_name.strip():
        raise SemanticIndexingError(
            f"Unsupported embedding provider {provider_name!r}. "
            f"Supported providers: {', '.join(SUPPORTED_EMBEDDING_PROVIDERS)}."
        )
    normalized = provider_name.strip().lower()
    if normalized not in SUPPORTED_EMBEDDING_PROVIDERS:
        raise SemanticIndexingError(
            f"Unsupported embedding provider '{provider_name}'. "
            f"Supported providers: {', '.join(SUPPORTED_EMBEDDING_PROVIDERS)}."
        )
    return normalized


def _resolve_dataset_dir(dataset_dir: Path | str | None, settings: Settings) -> Path:
    if dataset_dir is None:
        return settings.resolved_dataset_dir
    if isinstance(dataset_dir, str) and not dataset_dir.strip():
        raise SemanticIndexingError("dataset_dir must not be empty or whitespace-only.")
    return Path(dataset_dir).resolve()


def _resolve_embedding_provider(
    settings: Settings,
    embedding_provider: EmbeddingProvider | None,
    *,
    provider_name: str = DEFAULT_EMBEDDING_PROVIDER,
) -> EmbeddingProvider:
    if embedding_provider is not None:
        provider: EmbeddingProvider = embedding_provider
    elif provider_name == "gemini":
        if settings.google_api_key is None or not settings.google_api_key.get_secret_value().strip():
            raise SemanticIndexingError("GOOGLE_API_KEY is not configured or is empty.")
        provider = GeminiEmbeddingProvider(settings=settings)
    elif provider_name == "cohere":
        if settings.cohere_api_key is None or not settings.cohere_api_key.get_secret_value().strip():
            raise SemanticIndexingError("COHERE_API_KEY is not configured or is empty.")
        provider = CohereEmbeddingProvider(settings=settings)
    else:
        raise SemanticIndexingError(
            f"Unsupported embedding provider '{provider_name}'. "
            f"Supported providers: {', '.join(SUPPORTED_EMBEDDING_PROVIDERS)}."
        )

    if getattr(provider, "dimensions", None) != DEFAULT_EMBEDDING_DIMENSIONS:
        raise SemanticIndexingError(
            f"Embedding provider dimension mismatch: got {getattr(provider, 'dimensions', None)}, "
            f"expected {DEFAULT_EMBEDDING_DIMENSIONS}."
        )
    return provider


def _resolve_and_verify_vector_store(
    settings: Settings,
    vector_store: PineconeVectorStore | None,
) -> PineconeVectorStore:
    if vector_store is None:
        if settings.pinecone_api_key is None or not settings.pinecone_api_key.get_secret_value().strip():
            raise SemanticIndexingError("PINECONE_API_KEY is not configured or is empty.")
        store = PineconeVectorStore(settings=settings)
    else:
        store = vector_store

    if getattr(store, "dimension", None) != REQUIRED_VECTOR_DIMENSION:
        raise SemanticIndexingError(
            f"Vector store dimension mismatch: got {getattr(store, 'dimension', None)}, "
            f"expected {REQUIRED_VECTOR_DIMENSION}."
        )
    if getattr(store, "metric", None) != REQUIRED_SIMILARITY_METRIC:
        raise SemanticIndexingError(
            f"Vector store metric mismatch: got {getattr(store, 'metric', None)!r}, "
            f"expected {REQUIRED_SIMILARITY_METRIC!r}."
        )

    try:
        if not store.index_exists():
            raise SemanticIndexingError(
                f"Pinecone index '{store.index_name}' does not exist. "
                "Create and verify it before running semantic indexing."
            )
        # Index already exists: ensure_index() validates readiness, dimension=1536, and metric=cosine
        # without silently creating or modifying an index.
        store.ensure_index()
    except PineconeStoreError as exc:
        raise SemanticIndexingError(
            f"Pinecone index pre-check failed for '{store.index_name}': {exc}"
        ) from None

    return store


def _count_by_source_type(
    records: Sequence[Evidence] | Sequence[EvidenceChunk],
    *,
    label: str,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for record in records:
        if record.source_type not in SUPPORTED_CHUNK_SOURCE_TYPES:
            raise SemanticIndexingError(
                f"Unsupported non-semantic source_type '{record.source_type}' in {label} stream."
            )
        counts[record.source_type.value] += 1
    return dict(counts)
