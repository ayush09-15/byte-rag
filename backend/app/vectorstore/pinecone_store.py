from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timezone
from typing import Any

from pinecone import ConflictError, Pinecone, PineconeError, ServerlessSpec

from app.core.config import Settings, get_settings
from app.embeddings.pipeline import EmbeddingPipelineResult
from app.schemas.chunk import EvidenceChunk, SUPPORTED_CHUNK_SOURCE_TYPES

DEFAULT_VECTOR_DIMENSION = 1536
DEFAULT_SIMILARITY_METRIC = "cosine"
DEFAULT_INDEX_CLOUD = "aws"
DEFAULT_INDEX_REGION = "us-east-1"
DEFAULT_UPSERT_BATCH_SIZE = 100
MAX_UPSERT_BATCH_SIZE = 1000
DEFAULT_MAX_UPSERT_PAYLOAD_BYTES = 2_000_000
MAX_METADATA_BYTES = 40 * 1024
DEFAULT_READINESS_TIMEOUT_SECONDS = 60.0
DEFAULT_READINESS_POLL_INTERVAL_SECONDS = 1.0
DEFAULT_READINESS_MAX_INTERVAL_SECONDS = 10.0
DEFAULT_READINESS_BACKOFF_MULTIPLIER = 2.0
DEFAULT_QUERY_TOP_K = 10

_TERMINAL_UNREADY_STATES: frozenset[str] = frozenset(
    {"InitializationFailed", "Terminating", "Disabled"}
)

_SLACK_AUTHOR_ALLOWLIST: tuple[str, ...] = (
    "name",
    "display_name",
    "role",
    "department",
    "email",
)
_SLACK_AUTHOR_META_KEYS: frozenset[str] = frozenset(
    f"author_{field}" for field in _SLACK_AUTHOR_ALLOWLIST
)

_CORE_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "chunk_id",
        "parent_evidence_id",
        "source_type",
        "source_file",
        "source_record_id",
        "chunk_index",
        "total_chunks",
        "content",
        "citation",
        "timestamp_utc",
        "timestamp_epoch",
    }
)


class PineconeStoreError(Exception):
    """Raised when Pinecone configuration, validation, or SDK calls fail."""

    def __init__(
        self,
        message: str,
        *,
        upserted_chunk_ids: tuple[str, ...] = (),
        failed_chunk_ids: tuple[str, ...] = (),
        upserted_count: int = 0,
        completed_batches: int = 0,
    ) -> None:
        super().__init__(message)
        self.upserted_chunk_ids = upserted_chunk_ids
        self.failed_chunk_ids = failed_chunk_ids
        self.upserted_count = upserted_count
        self.completed_batches = completed_batches


class _IndexNotReadyError(Exception):
    """Internal signal raised when an index reports a non-ready status."""

    def __init__(self, state: Any) -> None:
        super().__init__(f"Index not ready (state={state!r})")
        self.state = state


@dataclass(frozen=True)
class PineconeUpsertResult:
    """Summary returned after batched Pinecone vector upserts."""

    index_name: str
    namespace: str
    total_chunks: int
    upserted_count: int
    batch_count: int
    upserted_chunk_ids: tuple[str, ...]
    skipped_chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PineconeQueryMatch:
    """Normalized Pinecone semantic search hit preserving original citation provenance."""

    chunk_id: str
    score: float
    citation: str | None
    parent_evidence_id: str | None
    source_type: str | None
    source_file: str | None
    chunk_index: int | None
    total_chunks: int | None
    content: str | None
    metadata: dict[str, Any]
    values: list[float] | None = None


class PineconeVectorStore:
    """Adapter for managing BYTE semantic vectors in Pinecone."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Pinecone | None = None,
        index_name: str | None = None,
        namespace: str | None = None,
        dimension: int = DEFAULT_VECTOR_DIMENSION,
        metric: str = DEFAULT_SIMILARITY_METRIC,
        cloud: str = DEFAULT_INDEX_CLOUD,
        region: str = DEFAULT_INDEX_REGION,
        readiness_timeout_seconds: float = DEFAULT_READINESS_TIMEOUT_SECONDS,
        readiness_poll_interval_seconds: float = DEFAULT_READINESS_POLL_INTERVAL_SECONDS,
        readiness_max_interval_seconds: float = DEFAULT_READINESS_MAX_INTERVAL_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        resolved_settings = settings if settings is not None else get_settings()

        raw_index_name = index_name if index_name is not None else resolved_settings.pinecone_index_name
        raw_namespace = namespace if namespace is not None else resolved_settings.pinecone_namespace

        self.index_name = _require_non_blank_str(raw_index_name, "pinecone_index_name")
        self.namespace = _require_non_blank_str(raw_namespace, "pinecone_namespace")
        self.dimension = _require_positive_int(dimension, "dimension")
        self.metric = _require_non_blank_str(metric, "metric").lower()
        self.cloud = _require_non_blank_str(cloud, "cloud").lower()
        self.region = _require_non_blank_str(region, "region")
        self.readiness_timeout_seconds = _require_non_negative_number(
            readiness_timeout_seconds,
            "readiness_timeout_seconds",
        )
        self.readiness_poll_interval_seconds = _require_positive_number(
            readiness_poll_interval_seconds,
            "readiness_poll_interval_seconds",
        )
        self.readiness_max_interval_seconds = _require_positive_number(
            readiness_max_interval_seconds,
            "readiness_max_interval_seconds",
        )
        if not callable(sleep_fn):
            raise PineconeStoreError("sleep_fn must be callable.")
        if not callable(monotonic_fn):
            raise PineconeStoreError("monotonic_fn must be callable.")
        self._sleep_fn = sleep_fn
        self._monotonic_fn = monotonic_fn

        self._index_verified = False
        self._index_host: str | None = None
        self._index_handle: Any = None

        if client is not None:
            self._client = client
            return

        if resolved_settings.pinecone_api_key is None:
            raise PineconeStoreError("PINECONE_API_KEY is not configured.")

        api_key = resolved_settings.pinecone_api_key.get_secret_value().strip()
        if not api_key:
            raise PineconeStoreError("PINECONE_API_KEY is empty.")

        self._client = Pinecone(api_key=api_key)

    def index_exists(self) -> bool:
        """Return True if the configured Pinecone index already exists."""
        try:
            return bool(self._client.has_index(self.index_name))
        except PineconeError as exc:
            raise _wrap_pinecone_error("has_index", exc) from None
        except Exception as exc:  # noqa: BLE001
            raise _wrap_unexpected_error("has_index", exc) from None

    def ensure_index(
        self,
        *,
        cloud: str | None = None,
        region: str | None = None,
        readiness_timeout_seconds: float | None = None,
        readiness_poll_interval_seconds: float | None = None,
        readiness_max_interval_seconds: float | None = None,
    ) -> bool:
        """Create the index if absent, or verify dimension, metric, and readiness if it exists."""
        resolved_cloud = _require_non_blank_str(
            cloud if cloud is not None else self.cloud,
            "cloud",
        ).lower()
        resolved_region = _require_non_blank_str(
            region if region is not None else self.region,
            "region",
        )

        if self.index_exists():
            self._verify_existing_index(
                timeout_seconds=readiness_timeout_seconds,
                poll_interval_seconds=readiness_poll_interval_seconds,
                max_interval_seconds=readiness_max_interval_seconds,
            )
            return False

        try:
            created_model = self._client.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric=self.metric,
                spec=ServerlessSpec(cloud=resolved_cloud, region=resolved_region),
            )
        except ConflictError:
            self._verify_existing_index(
                timeout_seconds=readiness_timeout_seconds,
                poll_interval_seconds=readiness_poll_interval_seconds,
                max_interval_seconds=readiness_max_interval_seconds,
            )
            return False
        except PineconeError as exc:
            raise _wrap_pinecone_error("create_index", exc) from None
        except Exception as exc:  # noqa: BLE001
            raise _wrap_unexpected_error("create_index", exc) from None

        try:
            self._validate_and_cache_index_model(created_model)
        except _IndexNotReadyError as exc:
            if isinstance(exc.state, str) and exc.state in _TERMINAL_UNREADY_STATES:
                raise PineconeStoreError(
                    f"Index '{self.index_name}' entered non-ready state {exc.state!r}."
                ) from None
            self._verify_existing_index(
                timeout_seconds=readiness_timeout_seconds,
                poll_interval_seconds=readiness_poll_interval_seconds,
                max_interval_seconds=readiness_max_interval_seconds,
            )
        return True

    def upsert_chunks(
        self,
        chunks: Sequence[EvidenceChunk],
        embeddings_by_chunk_id: Mapping[str, Sequence[float]] | EmbeddingPipelineResult,
        *,
        batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
        max_payload_bytes: int = DEFAULT_MAX_UPSERT_PAYLOAD_BYTES,
        skip_failed: bool = False,
    ) -> PineconeUpsertResult:
        """Validate, flatten metadata, and upsert EvidenceChunk vectors in size-bounded batches."""
        validated_batch_size = _require_positive_int(batch_size, "batch_size")
        if validated_batch_size > MAX_UPSERT_BATCH_SIZE:
            raise PineconeStoreError(
                f"batch_size must not exceed {MAX_UPSERT_BATCH_SIZE}, got {validated_batch_size}."
            )
        validated_max_bytes = _require_positive_int(max_payload_bytes, "max_payload_bytes")

        vector_map, pipeline_failed_ids = _extract_vector_source(embeddings_by_chunk_id)
        allowed_skip_ids = pipeline_failed_ids if skip_failed else frozenset()
        payloads, skipped_chunk_ids = self._build_upsert_payloads(
            chunks,
            vector_map,
            allowed_skip_ids=allowed_skip_ids,
        )

        if not payloads:
            return PineconeUpsertResult(
                index_name=self.index_name,
                namespace=self.namespace,
                total_chunks=0,
                upserted_count=0,
                batch_count=0,
                upserted_chunk_ids=(),
                skipped_chunk_ids=skipped_chunk_ids,
            )

        batches = _partition_upsert_batches(
            payloads,
            max_vectors=validated_batch_size,
            max_payload_bytes=validated_max_bytes,
        )

        index = self._get_verified_index()
        upserted_total = 0
        batch_count = 0
        upserted_ids: list[str] = []
        processed_count = 0

        for batch in batches:
            batch_ids = [item["id"] for item in batch]
            try:
                response = index.upsert(vectors=batch, namespace=self.namespace)
            except PineconeError as exc:
                remaining_failed = tuple(item["id"] for item in payloads[processed_count:])
                raise _wrap_partial_upsert_error(
                    exc,
                    upserted_chunk_ids=tuple(upserted_ids),
                    failed_chunk_ids=remaining_failed,
                    upserted_count=upserted_total,
                    completed_batches=batch_count,
                ) from None
            except Exception as exc:  # noqa: BLE001
                remaining_failed = tuple(item["id"] for item in payloads[processed_count:])
                raise _wrap_partial_unexpected_upsert_error(
                    exc,
                    upserted_chunk_ids=tuple(upserted_ids),
                    failed_chunk_ids=remaining_failed,
                    upserted_count=upserted_total,
                    completed_batches=batch_count,
                ) from None

            batch_count += 1
            processed_count += len(batch)
            upserted_ids.extend(batch_ids)
            reported = getattr(response, "upserted_count", None)
            if isinstance(reported, int) and not isinstance(reported, bool) and reported >= 0:
                upserted_total += reported
            else:
                upserted_total += len(batch)

        return PineconeUpsertResult(
            index_name=self.index_name,
            namespace=self.namespace,
            total_chunks=len(payloads),
            upserted_count=upserted_total,
            batch_count=batch_count,
            upserted_chunk_ids=tuple(upserted_ids),
            skipped_chunk_ids=skipped_chunk_ids,
        )

    def query(
        self,
        vector: Sequence[float],
        *,
        top_k: int = DEFAULT_QUERY_TOP_K,
        metadata_filter: Mapping[str, Any] | None = None,
        namespace: str | None = None,
        include_values: bool = False,
    ) -> list[PineconeQueryMatch]:
        """Run a semantic vector query against Pinecone and normalize results with citations."""
        validated_top_k = _require_positive_int(top_k, "top_k")
        validated_vector = _validate_vector(vector, expected_dimension=self.dimension, label="query vector")
        target_namespace = (
            _require_non_blank_str(namespace, "namespace")
            if namespace is not None
            else self.namespace
        )

        filter_payload: dict[str, Any] | None = None
        if metadata_filter is not None:
            if not isinstance(metadata_filter, Mapping):
                raise PineconeStoreError("metadata_filter must be a mapping when provided.")
            filter_payload = dict(metadata_filter)

        index = self._get_verified_index()
        try:
            response = index.query(
                vector=validated_vector,
                top_k=validated_top_k,
                namespace=target_namespace,
                filter=filter_payload,
                include_metadata=True,
                include_values=include_values,
            )
        except PineconeError as exc:
            raise _wrap_pinecone_error("query", exc) from None
        except Exception as exc:  # noqa: BLE001
            raise _wrap_unexpected_error("query", exc) from None

        raw_matches = getattr(response, "matches", None)
        if raw_matches is None:
            return []
        if isinstance(raw_matches, (str, bytes, Mapping)) or not isinstance(raw_matches, Sequence):
            raise PineconeStoreError("Pinecone query response contained malformed matches.")
        return [_normalize_match(match, include_values=include_values) for match in raw_matches]

    def _describe_index(self) -> Any:
        try:
            return self._client.describe_index(self.index_name)
        except PineconeError as exc:
            raise _wrap_pinecone_error("describe_index", exc) from None
        except Exception as exc:  # noqa: BLE001
            raise _wrap_unexpected_error("describe_index", exc) from None

    def _verify_existing_index(
        self,
        *,
        timeout_seconds: float | None = None,
        poll_interval_seconds: float | None = None,
        max_interval_seconds: float | None = None,
    ) -> None:
        self._index_verified = False
        self._index_host = None
        self._index_handle = None

        timeout = (
            _require_non_negative_number(timeout_seconds, "readiness_timeout_seconds")
            if timeout_seconds is not None
            else self.readiness_timeout_seconds
        )
        interval = (
            _require_positive_number(poll_interval_seconds, "readiness_poll_interval_seconds")
            if poll_interval_seconds is not None
            else self.readiness_poll_interval_seconds
        )
        max_interval = (
            _require_positive_number(max_interval_seconds, "readiness_max_interval_seconds")
            if max_interval_seconds is not None
            else self.readiness_max_interval_seconds
        )

        start_time = self._monotonic_fn()
        slept_total = 0.0

        while True:
            model = self._describe_index()
            try:
                self._validate_and_cache_index_model(model)
                return
            except _IndexNotReadyError as exc:
                if isinstance(exc.state, str) and exc.state in _TERMINAL_UNREADY_STATES:
                    self._index_verified = False
                    raise PineconeStoreError(
                        f"Existing index '{self.index_name}' is not ready (state={exc.state!r})."
                    ) from None

                elapsed = max(self._monotonic_fn() - start_time, slept_total)
                remaining = timeout - elapsed
                if remaining <= 0:
                    self._index_verified = False
                    raise PineconeStoreError(
                        f"Timed out after {timeout:g}s waiting for index '{self.index_name}' "
                        f"to become ready (state={exc.state!r})."
                    ) from None

                sleep_duration = min(interval, max_interval, remaining)
                self._sleep_fn(sleep_duration)
                slept_total += sleep_duration
                interval = min(
                    interval * DEFAULT_READINESS_BACKOFF_MULTIPLIER,
                    max_interval,
                )

    def _validate_and_cache_index_model(self, model: Any) -> None:
        status = getattr(model, "status", None)
        if status is not None:
            ready = status.get("ready") if isinstance(status, Mapping) else getattr(status, "ready", None)
            state = status.get("state") if isinstance(status, Mapping) else getattr(status, "state", None)
            if ready is not True:
                self._index_verified = False
                raise _IndexNotReadyError(state)

        actual_dimension, actual_metric = _extract_index_dimension_and_metric(model, self.index_name)

        if actual_dimension != self.dimension:
            self._index_verified = False
            raise PineconeStoreError(
                f"Existing index '{self.index_name}' has dimension {actual_dimension}; "
                f"expected {self.dimension}."
            )

        normalized_metric = (
            actual_metric.strip().lower()
            if isinstance(actual_metric, str)
            else (str(actual_metric).strip().lower() if actual_metric is not None else None)
        )
        if normalized_metric != self.metric:
            self._index_verified = False
            raise PineconeStoreError(
                f"Existing index '{self.index_name}' uses metric '{actual_metric}'; "
                f"expected '{self.metric}'."
            )

        raw_host = getattr(model, "host", None)
        self._index_host = raw_host.strip() if isinstance(raw_host, str) and raw_host.strip() else None
        self._index_verified = True

    def _get_verified_index(self) -> Any:
        if not self._index_verified:
            self._verify_existing_index()

        if self._index_handle is None:
            try:
                index_fn = getattr(self._client, "index", None)
                if callable(index_fn):
                    if self._index_host is not None:
                        self._index_handle = index_fn(host=self._index_host)
                    else:
                        self._index_handle = index_fn(name=self.index_name)
                else:
                    self._index_handle = self._client.Index(self.index_name)
            except PineconeError as exc:
                raise _wrap_pinecone_error("index", exc) from None
            except Exception as exc:  # noqa: BLE001
                raise _wrap_unexpected_error("index", exc) from None
        return self._index_handle

    def _build_upsert_payloads(
        self,
        chunks: Sequence[EvidenceChunk],
        vector_map: Mapping[str, Sequence[float]],
        *,
        allowed_skip_ids: frozenset[str],
    ) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
        if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
            raise PineconeStoreError("chunks must be a sequence of EvidenceChunk objects.")

        chunk_list = list(chunks)
        if not chunk_list:
            raise PineconeStoreError("chunks must not be empty.")

        seen_ids: set[str] = set()
        payloads: list[dict[str, Any]] = []
        skipped_ids: list[str] = []

        for idx, chunk in enumerate(chunk_list):
            if not isinstance(chunk, EvidenceChunk):
                raise PineconeStoreError(
                    f"Expected EvidenceChunk at index {idx}, got {type(chunk).__name__}."
                )
            if chunk.source_type not in SUPPORTED_CHUNK_SOURCE_TYPES:
                raise PineconeStoreError(
                    f"Unsupported source_type '{chunk.source_type}' for vector storage "
                    f"(chunk_id='{chunk.chunk_id}')."
                )
            if chunk.chunk_id in seen_ids:
                raise PineconeStoreError(
                    f"Duplicate chunk_id '{chunk.chunk_id}' in upsert input."
                )
            seen_ids.add(chunk.chunk_id)

            raw_vector = vector_map.get(chunk.chunk_id)
            if raw_vector is None:
                if chunk.chunk_id in allowed_skip_ids:
                    skipped_ids.append(chunk.chunk_id)
                    continue
                raise PineconeStoreError(
                    f"Missing embedding vector for chunk_id '{chunk.chunk_id}'."
                )

            validated_vector = _validate_vector(
                raw_vector,
                expected_dimension=self.dimension,
                label=f"vector for chunk '{chunk.chunk_id}'",
            )

            metadata = build_chunk_metadata(chunk)
            metadata_bytes = len(
                json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            )
            if metadata_bytes > MAX_METADATA_BYTES:
                raise PineconeStoreError(
                    f"Serialized metadata for chunk_id '{chunk.chunk_id}' is {metadata_bytes} bytes, "
                    f"exceeding Pinecone's {MAX_METADATA_BYTES}-byte per-record limit."
                )

            payloads.append(
                {
                    "id": chunk.chunk_id,
                    "values": validated_vector,
                    "metadata": metadata,
                }
            )

        return payloads, tuple(skipped_ids)


def build_chunk_metadata(chunk: EvidenceChunk) -> dict[str, Any]:
    """Convert an EvidenceChunk into flat Pinecone-safe metadata preserving provenance."""
    metadata: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "parent_evidence_id": chunk.parent_evidence_id,
        "source_type": chunk.source_type.value,
        "source_file": chunk.source_file,
        "chunk_index": chunk.chunk_index,
        "total_chunks": chunk.total_chunks,
        "content": chunk.content,
        "citation": chunk.citation,
    }

    if chunk.source_record_id is not None:
        metadata["source_record_id"] = chunk.source_record_id

    if chunk.timestamp_utc is not None:
        utc_dt = chunk.timestamp_utc.astimezone(timezone.utc)
        metadata["timestamp_utc"] = utc_dt.isoformat().replace("+00:00", "Z")
        metadata["timestamp_epoch"] = int(utc_dt.timestamp())

    parent_meta = chunk.metadata
    if isinstance(parent_meta, Mapping):
        author = parent_meta.get("author")
        has_slack_author = isinstance(author, Mapping)
        blocked_keys = _CORE_METADATA_KEYS | {"author"} | (
            _SLACK_AUTHOR_META_KEYS if has_slack_author else frozenset()
        )

        for key, value in parent_meta.items():
            if not isinstance(key, str) or key in blocked_keys:
                continue
            safe_value = _sanitize_metadata_value(value)
            if safe_value is not None:
                metadata[key] = safe_value

        if has_slack_author:
            for field in _SLACK_AUTHOR_ALLOWLIST:
                value = author.get(field)
                safe_value = _sanitize_metadata_value(value)
                if safe_value is not None:
                    metadata[f"author_{field}"] = safe_value

    return metadata


def _extract_index_dimension_and_metric(model: Any, index_name: str) -> tuple[Any, Any]:
    schema = getattr(model, "schema", None)
    if schema is not None:
        fields = schema.get("fields") if isinstance(schema, Mapping) else getattr(schema, "fields", None)
        if isinstance(fields, Mapping):
            dense_configs: list[tuple[Any, Any]] = []
            for field_cfg in fields.values():
                if isinstance(field_cfg, Mapping):
                    field_type = field_cfg.get("type")
                    embed_cfg = field_cfg.get("embed")
                    if field_type == "dense_vector" or ("dimension" in field_cfg and "metric" in field_cfg):
                        dense_configs.append((field_cfg.get("dimension"), field_cfg.get("metric")))
                    elif isinstance(embed_cfg, Mapping):
                        dense_configs.append((embed_cfg.get("dimension"), embed_cfg.get("metric")))
                else:
                    field_type = getattr(field_cfg, "type", None)
                    embed_cfg = getattr(field_cfg, "embed", None)
                    if field_type == "dense_vector" or (
                        hasattr(field_cfg, "dimension") and hasattr(field_cfg, "metric")
                    ):
                        dense_configs.append((getattr(field_cfg, "dimension", None), getattr(field_cfg, "metric", None)))
                    elif embed_cfg is not None:
                        dense_configs.append((getattr(embed_cfg, "dimension", None), getattr(embed_cfg, "metric", None)))

            if len(dense_configs) > 1:
                raise PineconeStoreError(
                    f"Existing index '{index_name}' schema defines multiple dense vector fields; "
                    "cannot validate single dimension and metric."
                )
            if len(dense_configs) == 1:
                return dense_configs[0]
            raise PineconeStoreError(
                f"Existing index '{index_name}' schema does not define a dense vector field."
            )

    return getattr(model, "dimension", None), getattr(model, "metric", None)


def _partition_upsert_batches(
    payloads: list[dict[str, Any]],
    *,
    max_vectors: int,
    max_payload_bytes: int,
) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    current_batch: list[dict[str, Any]] = []
    current_bytes = 2  # JSON array wrapper bytes: "[]"

    for item in payloads:
        item_bytes = len(
            json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        # Account for {"vectors": [...], "namespace": "..."} envelope overhead (~64 bytes).
        if item_bytes + 64 > max_payload_bytes:
            raise PineconeStoreError(
                f"Serialized payload for chunk_id '{item['id']}' ({item_bytes} bytes) "
                f"exceeds max_payload_bytes ({max_payload_bytes})."
            )

        separator_bytes = 1 if current_batch else 0
        would_exceed_count = len(current_batch) >= max_vectors
        would_exceed_bytes = (
            bool(current_batch)
            and (current_bytes + separator_bytes + item_bytes + 64) > max_payload_bytes
        )

        if would_exceed_count or would_exceed_bytes:
            batches.append(current_batch)
            current_batch = []
            current_bytes = 2

        current_batch.append(item)
        current_bytes += (1 if len(current_batch) > 1 else 0) + item_bytes

    if current_batch:
        batches.append(current_batch)

    return batches


def _sanitize_metadata_value(value: Any) -> str | int | float | bool | list[str] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, str) for item in value):
            return list(value)
        return None
    return None


def _extract_vector_source(
    source: Mapping[str, Sequence[float]] | EmbeddingPipelineResult,
) -> tuple[Mapping[str, Sequence[float]], frozenset[str]]:
    if isinstance(source, EmbeddingPipelineResult):
        return source.embeddings_by_chunk_id, frozenset(source.failed_chunk_ids)
    if isinstance(source, Mapping):
        return source, frozenset()
    raise PineconeStoreError(
        "embeddings_by_chunk_id must be a mapping or EmbeddingPipelineResult."
    )


def _validate_vector(
    vector: Sequence[float],
    *,
    expected_dimension: int,
    label: str,
) -> list[float]:
    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
        raise PineconeStoreError(f"Expected sequence for {label}.")
    if len(vector) != expected_dimension:
        raise PineconeStoreError(
            f"Invalid dimension for {label}: got {len(vector)}, expected {expected_dimension}."
        )

    cleaned: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise PineconeStoreError(
                f"{label} contains non-finite or non-numeric values."
            )
        cleaned.append(float(value))
    return cleaned


def _normalize_match(match: Any, *, include_values: bool) -> PineconeQueryMatch:
    raw_id = getattr(match, "id", None)
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise PineconeStoreError("Pinecone query match is missing a valid string ID.")

    raw_score = getattr(match, "score", None)
    if (
        isinstance(raw_score, bool)
        or not isinstance(raw_score, (int, float))
        or not math.isfinite(raw_score)
    ):
        raise PineconeStoreError(
            f"Pinecone query match '{raw_id}' contains an invalid score."
        )
    score = float(raw_score)

    raw_metadata = getattr(match, "metadata", None)
    if raw_metadata is None:
        metadata: dict[str, Any] = {}
    elif isinstance(raw_metadata, Mapping):
        metadata = dict(raw_metadata)
    else:
        raise PineconeStoreError(
            f"Pinecone query match '{raw_id}' returned malformed metadata."
        )

    values: list[float] | None = None
    if include_values:
        raw_values = getattr(match, "values", None)
        if raw_values is not None:
            if isinstance(raw_values, (str, bytes)) or not isinstance(raw_values, Sequence):
                raise PineconeStoreError(
                    f"Pinecone query match '{raw_id}' returned malformed vector values."
                )
            parsed_values: list[float] = []
            for value in raw_values:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise PineconeStoreError(
                        f"Pinecone query match '{raw_id}' returned non-finite vector values."
                    )
                parsed_values.append(float(value))
            values = parsed_values

    chunk_index = metadata.get("chunk_index")
    total_chunks = metadata.get("total_chunks")

    return PineconeQueryMatch(
        chunk_id=raw_id,
        score=score,
        citation=_optional_non_blank_str(metadata.get("citation")),
        parent_evidence_id=_optional_non_blank_str(metadata.get("parent_evidence_id")),
        source_type=_optional_non_blank_str(metadata.get("source_type")),
        source_file=_optional_non_blank_str(metadata.get("source_file")),
        chunk_index=chunk_index if isinstance(chunk_index, int) and not isinstance(chunk_index, bool) else None,
        total_chunks=total_chunks if isinstance(total_chunks, int) and not isinstance(total_chunks, bool) else None,
        content=_optional_non_blank_str(metadata.get("content")),
        metadata=metadata,
        values=values,
    )


def _optional_non_blank_str(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value


def _require_non_blank_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PineconeStoreError(f"{name} must be a non-empty string.")
    return value.strip()


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PineconeStoreError(f"{name} must be a positive integer.")
    return value


def _require_positive_number(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise PineconeStoreError(f"{name} must be a finite positive number.")
    return float(value)


def _require_non_negative_number(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise PineconeStoreError(f"{name} must be a finite non-negative number.")
    return float(value)


def _format_pinecone_error_detail(operation: str, exc: PineconeError) -> str:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return f"Pinecone operation '{operation}' failed ({type(exc).__name__}, status={status})."
    return f"Pinecone operation '{operation}' failed ({type(exc).__name__})."


def _wrap_pinecone_error(operation: str, exc: PineconeError) -> PineconeStoreError:
    return PineconeStoreError(_format_pinecone_error_detail(operation, exc))


def _wrap_unexpected_error(operation: str, exc: Exception) -> PineconeStoreError:
    return PineconeStoreError(
        f"Unexpected failure during Pinecone operation '{operation}' ({type(exc).__name__})."
    )


def _wrap_partial_upsert_error(
    exc: PineconeError,
    *,
    upserted_chunk_ids: tuple[str, ...],
    failed_chunk_ids: tuple[str, ...],
    upserted_count: int,
    completed_batches: int,
) -> PineconeStoreError:
    return PineconeStoreError(
        f"{_format_pinecone_error_detail('upsert', exc)} "
        f"Upserted {upserted_count} vector(s) across {completed_batches} batch(es); "
        f"{len(failed_chunk_ids)} remaining.",
        upserted_chunk_ids=upserted_chunk_ids,
        failed_chunk_ids=failed_chunk_ids,
        upserted_count=upserted_count,
        completed_batches=completed_batches,
    )


def _wrap_partial_unexpected_upsert_error(
    exc: Exception,
    *,
    upserted_chunk_ids: tuple[str, ...],
    failed_chunk_ids: tuple[str, ...],
    upserted_count: int,
    completed_batches: int,
) -> PineconeStoreError:
    return PineconeStoreError(
        f"Unexpected failure during Pinecone operation 'upsert' ({type(exc).__name__}). "
        f"Upserted {upserted_count} vector(s) across {completed_batches} batch(es); "
        f"{len(failed_chunk_ids)} remaining.",
        upserted_chunk_ids=upserted_chunk_ids,
        failed_chunk_ids=failed_chunk_ids,
        upserted_count=upserted_count,
        completed_batches=completed_batches,
    )
