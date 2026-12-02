"""Embedding providers for semantic retrieval."""

from app.embeddings.gemini import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    TASK_TYPE_DOCUMENT,
    TASK_TYPE_QUERY,
    EmbeddingError,
    GeminiEmbeddingProvider,
)

__all__ = [
    "DEFAULT_EMBEDDING_DIMENSIONS",
    "DEFAULT_EMBEDDING_MODEL",
    "EmbeddingError",
    "GeminiEmbeddingProvider",
    "TASK_TYPE_DOCUMENT",
    "TASK_TYPE_QUERY",
]
