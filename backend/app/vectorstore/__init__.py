"""Vector-store adapters for semantic evidence storage and retrieval."""

from app.vectorstore.pinecone_store import (
    DEFAULT_INDEX_CLOUD,
    DEFAULT_INDEX_REGION,
    DEFAULT_MAX_UPSERT_PAYLOAD_BYTES,
    DEFAULT_QUERY_TOP_K,
    DEFAULT_SIMILARITY_METRIC,
    DEFAULT_UPSERT_BATCH_SIZE,
    DEFAULT_VECTOR_DIMENSION,
    MAX_UPSERT_BATCH_SIZE,
    PineconeQueryMatch,
    PineconeStoreError,
    PineconeUpsertResult,
    PineconeVectorStore,
    build_chunk_metadata,
)

__all__ = [
    "DEFAULT_INDEX_CLOUD",
    "DEFAULT_INDEX_REGION",
    "DEFAULT_MAX_UPSERT_PAYLOAD_BYTES",
    "DEFAULT_QUERY_TOP_K",
    "DEFAULT_SIMILARITY_METRIC",
    "DEFAULT_UPSERT_BATCH_SIZE",
    "DEFAULT_VECTOR_DIMENSION",
    "MAX_UPSERT_BATCH_SIZE",
    "PineconeQueryMatch",
    "PineconeStoreError",
    "PineconeUpsertResult",
    "PineconeVectorStore",
    "build_chunk_metadata",
]
