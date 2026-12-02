"""Embedding providers for semantic retrieval."""

from app.embeddings.base import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    EmbeddingError,
    EmbeddingProvider,
)
from app.embeddings.cohere import (
    COHERE_EMBEDDING_TYPE_FLOAT,
    COHERE_INPUT_TYPE_DOCUMENT,
    COHERE_INPUT_TYPE_QUERY,
    DEFAULT_COHERE_EMBEDDING_MODEL,
    CohereEmbeddingProvider,
)
from app.embeddings.gemini import (
    DEFAULT_EMBEDDING_MODEL,
    TASK_TYPE_DOCUMENT,
    TASK_TYPE_QUERY,
    GeminiEmbeddingProvider,
)

__all__ = [
    "COHERE_EMBEDDING_TYPE_FLOAT",
    "COHERE_INPUT_TYPE_DOCUMENT",
    "COHERE_INPUT_TYPE_QUERY",
    "CohereEmbeddingProvider",
    "DEFAULT_COHERE_EMBEDDING_MODEL",
    "DEFAULT_EMBEDDING_DIMENSIONS",
    "DEFAULT_EMBEDDING_MODEL",
    "EmbeddingError",
    "EmbeddingProvider",
    "GeminiEmbeddingProvider",
    "TASK_TYPE_DOCUMENT",
    "TASK_TYPE_QUERY",
]
