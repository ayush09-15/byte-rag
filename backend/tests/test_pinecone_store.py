import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from pinecone import ConflictError, PineconeError, ServerlessSpec, UnauthorizedError
from pydantic import SecretStr

from app.core.config import Settings
from app.embeddings.pipeline import EmbeddingPipelineResult
from app.schemas.chunk import EvidenceChunk
from app.schemas.evidence import SourceType
from app.vectorstore import (
    DEFAULT_INDEX_CLOUD,
    DEFAULT_INDEX_REGION,
    DEFAULT_SIMILARITY_METRIC,
    DEFAULT_VECTOR_DIMENSION,
    MAX_UPSERT_BATCH_SIZE,
    PineconeQueryMatch,
    PineconeStoreError,
    PineconeUpsertResult,
    PineconeVectorStore,
    build_chunk_metadata,
)
from app.vectorstore.pinecone_store import MAX_METADATA_BYTES


def _make_settings(
    api_key: str | None = "test-pinecone-secret",
    index_name: str = "byte-semantic-evidence",
    namespace: str = "mwi",
) -> Settings:
    return Settings(
        _env_file=None,
        pinecone_api_key=SecretStr(api_key) if api_key is not None else None,
        pinecone_index_name=index_name,
        pinecone_namespace=namespace,
    )


def _make_chunk(
    chunk_id: str,
    *,
    source_type: SourceType = SourceType.DOCUMENT,
    citation: str = "[DOC: Policy.pdf#p1]",
    parent_evidence_id: str = "doc:documents/Policy.pdf:p1",
    source_file: str = "documents/Policy.pdf",
    chunk_index: int = 0,
    total_chunks: int = 2,
    content: str = "Standard escrow rules.",
    timestamp_utc: datetime | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=chunk_id,
        parent_evidence_id=parent_evidence_id,
        source_type=source_type,
        source_file=source_file,
        source_record_id="p1",
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        content=content,
        citation=citation,
        timestamp_utc=timestamp_utc,
        metadata={} if metadata is None else metadata,
    )


class _FakePineconeIndex:
    def __init__(
        self,
        *,
        upsert_outcomes: list[Exception | int] | None = None,
        upsert_exc: Exception | None = None,
        query_exc: Exception | None = None,
        query_matches: Any = None,
    ) -> None:
        self.upsert_calls: list[dict[str, Any]] = []
        self.query_calls: list[dict[str, Any]] = []
        self._upsert_outcomes = list(upsert_outcomes) if upsert_outcomes is not None else None
        self._upsert_exc = upsert_exc
        self._query_exc = query_exc
        self._query_matches = [] if query_matches is None else query_matches

    def upsert(self, *, vectors, namespace: str = "") -> SimpleNamespace:
        call_idx = len(self.upsert_calls)
        batch = list(vectors)
        self.upsert_calls.append({"vectors": batch, "namespace": namespace})
        if self._upsert_outcomes is not None and call_idx < len(self._upsert_outcomes):
            outcome = self._upsert_outcomes[call_idx]
            if isinstance(outcome, Exception):
                raise outcome
            return SimpleNamespace(upserted_count=outcome)
        if self._upsert_exc is not None:
            raise self._upsert_exc
        return SimpleNamespace(upserted_count=len(batch))

    def query(
        self,
        *,
        vector,
        top_k: int,
        namespace: str = "",
        filter=None,
        include_values: bool = False,
        include_metadata: bool = False,
    ) -> SimpleNamespace:
        self.query_calls.append(
            {
                "vector": list(vector),
                "top_k": top_k,
                "namespace": namespace,
                "filter": filter,
                "include_values": include_values,
                "include_metadata": include_metadata,
            }
        )
        if self._query_exc is not None:
            raise self._query_exc
        return SimpleNamespace(matches=self._query_matches)


class _FakePineconeClient:
    """Fake SDK client supporting legacy Index() only."""

    def __init__(
        self,
        *,
        exists: bool = True,
        dimension: int = DEFAULT_VECTOR_DIMENSION,
        metric: str = DEFAULT_SIMILARITY_METRIC,
        ready: bool | None = True,
        state: str = "Ready",
        ready_sequence: list[tuple[bool, str]] | None = None,
        host: str | None = "https://byte-semantic-evidence.svc.pinecone.io",
        schema: Any = None,
        index: _FakePineconeIndex | None = None,
        has_index_exc: Exception | None = None,
        describe_exc: Exception | None = None,
        create_exc: Exception | None = None,
        create_ready: bool | None = True,
    ) -> None:
        self.exists = exists
        self.dimension = dimension
        self.metric = metric
        self.ready = ready
        self.state = state
        self.ready_sequence = list(ready_sequence) if ready_sequence is not None else None
        self.host = host
        self.schema = schema
        self.index_obj = index or _FakePineconeIndex()
        self.has_index_exc = has_index_exc
        self.describe_exc = describe_exc
        self.create_exc = create_exc
        self.create_ready = create_ready
        self.create_calls: list[dict[str, Any]] = []
        self.describe_calls: list[str] = []
        self.legacy_index_calls: list[str] = []

    def has_index(self, name: str) -> bool:
        if self.has_index_exc is not None:
            raise self.has_index_exc
        return self.exists

    def describe_index(self, name: str) -> SimpleNamespace:
        call_idx = len(self.describe_calls)
        self.describe_calls.append(name)
        if self.describe_exc is not None:
            raise self.describe_exc
        payload: dict[str, Any] = {"name": name, "host": self.host}
        if self.ready_sequence is not None:
            seq_idx = min(call_idx, len(self.ready_sequence) - 1)
            seq_ready, seq_state = self.ready_sequence[seq_idx]
            payload["status"] = SimpleNamespace(ready=seq_ready, state=seq_state)
        elif self.ready is not None:
            payload["status"] = SimpleNamespace(ready=self.ready, state=self.state)
        if self.schema is not None:
            payload["schema"] = self.schema
        else:
            payload["dimension"] = self.dimension
            payload["metric"] = self.metric
        return SimpleNamespace(**payload)

    def create_index(self, *, name: str, dimension: int, metric: str, spec: ServerlessSpec) -> SimpleNamespace:
        self.create_calls.append(
            {"name": name, "dimension": dimension, "metric": metric, "spec": spec}
        )
        if self.create_exc is not None:
            raise self.create_exc
        self.exists = True
        self.dimension = dimension
        self.metric = metric
        payload: dict[str, Any] = {
            "name": name,
            "dimension": dimension,
            "metric": metric,
            "host": self.host,
        }
        if self.create_ready is not None:
            payload["status"] = SimpleNamespace(
                ready=self.create_ready,
                state="Ready" if self.create_ready else "Initializing",
            )
        return SimpleNamespace(**payload)

    def Index(self, name: str) -> _FakePineconeIndex:
        self.legacy_index_calls.append(name)
        return self.index_obj


class _Sdk10Client(_FakePineconeClient):
    """Fake SDK 10.3.0 client supporting client.index(host=...)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.data_plane_calls: list[dict[str, str]] = []

    def index(self, name: str = "", *, host: str = "") -> _FakePineconeIndex:
        self.data_plane_calls.append({"name": name, "host": host})
        return self.index_obj


def test_store_reads_settings_and_masks_missing_or_present_api_key(monkeypatch) -> None:
    captured_keys: list[str | None] = []
    fake_client = _Sdk10Client()

    def _fake_pinecone_ctor(*, api_key: str | None = None):
        captured_keys.append(api_key)
        return fake_client

    monkeypatch.setattr("app.vectorstore.pinecone_store.Pinecone", _fake_pinecone_ctor)
    store = PineconeVectorStore(settings=_make_settings("synthetic-pc-key"))

    assert captured_keys == ["synthetic-pc-key"]
    assert store.index_name == "byte-semantic-evidence"
    assert store.namespace == "mwi"
    assert store.dimension == DEFAULT_VECTOR_DIMENSION
    assert store.metric == DEFAULT_SIMILARITY_METRIC

    for missing_key in (None, "", "   "):
        with pytest.raises(PineconeStoreError, match="PINECONE_API_KEY"):
            PineconeVectorStore(settings=_make_settings(missing_key))


def test_index_exists_and_ensure_index_creation_custom_cloud_region_and_validation() -> None:
    missing_client = _FakePineconeClient(exists=False)
    store = PineconeVectorStore(settings=_make_settings(), client=missing_client)

    assert store.index_exists() is False
    created = store.ensure_index(cloud="gcp", region="us-central1")
    assert created is True
    assert store.index_exists() is True
    assert len(missing_client.create_calls) == 1
    call = missing_client.create_calls[0]
    assert call["name"] == "byte-semantic-evidence"
    assert call["dimension"] == 1536
    assert call["metric"] == "cosine"
    assert isinstance(call["spec"], ServerlessSpec)
    assert call["spec"].cloud == "gcp"
    assert call["spec"].region == "us-central1"

    # Existing matching index skips create_index and verifies dimension/metric.
    existing_client = _FakePineconeClient(exists=True, dimension=1536, metric="cosine")
    existing_store = PineconeVectorStore(settings=_make_settings(), client=existing_client)
    assert existing_store.ensure_index() is False
    assert existing_client.create_calls == []
    assert existing_client.describe_calls == ["byte-semantic-evidence"]

    # Dimension mismatch fails clearly.
    wrong_dim_client = _FakePineconeClient(exists=True, dimension=768, metric="cosine")
    wrong_dim_store = PineconeVectorStore(settings=_make_settings(), client=wrong_dim_client)
    with pytest.raises(PineconeStoreError, match="dimension 768"):
        wrong_dim_store.ensure_index()

    # Metric mismatch fails clearly.
    wrong_metric_client = _FakePineconeClient(exists=True, dimension=1536, metric="dotproduct")
    wrong_metric_store = PineconeVectorStore(settings=_make_settings(), client=wrong_metric_client)
    with pytest.raises(PineconeStoreError, match="metric 'dotproduct'"):
        wrong_metric_store.ensure_index()


def test_ensure_index_conflict_and_readiness_checks() -> None:
    # Race condition: has_index returns False, create_index raises ConflictError, describe validates & returns False.
    race_client = _FakePineconeClient(
        exists=False,
        dimension=1536,
        metric="cosine",
        create_exc=ConflictError("already exists", status_code=409),
    )
    race_store = PineconeVectorStore(settings=_make_settings(), client=race_client)
    assert race_store.ensure_index() is False
    assert race_client.describe_calls == ["byte-semantic-evidence"]
    assert race_store._index_verified is True

    # Conflict followed by mismatched dimension must still fail cleanly.
    bad_race_client = _FakePineconeClient(
        exists=False,
        dimension=768,
        metric="cosine",
        create_exc=ConflictError("already exists", status_code=409),
    )
    bad_race_store = PineconeVectorStore(settings=_make_settings(), client=bad_race_client)
    with pytest.raises(PineconeStoreError, match="dimension 768"):
        bad_race_store.ensure_index()
    assert bad_race_store._index_verified is False

    # Terminal unready state fails immediately without sleeping and leaves index unverified.
    failed_sleep_calls: list[float] = []
    failed_client = _FakePineconeClient(exists=True, ready=False, state="InitializationFailed")
    failed_store = PineconeVectorStore(
        settings=_make_settings(),
        client=failed_client,
        readiness_timeout_seconds=10.0,
        readiness_poll_interval_seconds=1.0,
        sleep_fn=failed_sleep_calls.append,
    )
    with pytest.raises(PineconeStoreError, match="not ready"):
        failed_store.ensure_index()
    assert failed_sleep_calls == []
    assert failed_store._index_verified is False

    with pytest.raises(PineconeStoreError, match="not ready"):
        failed_store.query([0.1] * DEFAULT_VECTOR_DIMENSION)
    assert failed_store._index_verified is False
    assert failed_client.index_obj.query_calls == []

    # Newly created index that reports ready=False polls until ready when describe reports Ready.
    now = [0.0]
    create_sleeps: list[float] = []

    def _fake_sleep(seconds: float) -> None:
        create_sleeps.append(seconds)
        now[0] += seconds

    slow_create_client = _FakePineconeClient(
        exists=False,
        create_ready=False,
        ready_sequence=[(False, "Initializing"), (True, "Ready")],
    )
    slow_store = PineconeVectorStore(
        settings=_make_settings(),
        client=slow_create_client,
        readiness_timeout_seconds=5.0,
        readiness_poll_interval_seconds=1.0,
        readiness_max_interval_seconds=2.0,
        sleep_fn=_fake_sleep,
        monotonic_fn=lambda: now[0],
    )
    assert slow_store.ensure_index() is True
    assert create_sleeps == [1.0]
    assert slow_store._index_verified is True


def test_readiness_polling_backoff_eventual_ready_and_timeout() -> None:
    # Eventual readiness stops polling immediately when ready and proceeds with data-plane calls.
    clock_ready = [100.0]
    sleeps_ready: list[float] = []

    def _advance_ready(seconds: float) -> None:
        sleeps_ready.append(seconds)
        clock_ready[0] += seconds

    eventual_client = _FakePineconeClient(
        exists=True,
        ready_sequence=[
            (False, "Initializing"),
            (False, "Initializing"),
            (False, "Initializing"),
            (True, "Ready"),
        ],
    )
    eventual_store = PineconeVectorStore(
        settings=_make_settings(),
        client=eventual_client,
        readiness_timeout_seconds=10.0,
        readiness_poll_interval_seconds=1.0,
        readiness_max_interval_seconds=2.5,
        sleep_fn=_advance_ready,
        monotonic_fn=lambda: clock_ready[0],
    )

    assert eventual_store.ensure_index() is False
    assert sleeps_ready == [1.0, 2.0, 2.5]
    assert len(eventual_client.describe_calls) == 4
    assert eventual_store._index_verified is True

    # Timeout expiration raises sanitized PineconeStoreError and does NOT mark verified.
    clock_timeout = [0.0]
    sleeps_timeout: list[float] = []

    def _advance_timeout(seconds: float) -> None:
        sleeps_timeout.append(seconds)
        clock_timeout[0] += seconds

    never_ready_client = _FakePineconeClient(
        exists=True,
        ready=False,
        state="Initializing",
    )
    timeout_store = PineconeVectorStore(
        settings=_make_settings("secret-pc-token"),
        client=never_ready_client,
        readiness_timeout_seconds=5.0,
        readiness_poll_interval_seconds=1.0,
        readiness_max_interval_seconds=2.5,
        sleep_fn=_advance_timeout,
        monotonic_fn=lambda: clock_timeout[0],
    )

    with pytest.raises(PineconeStoreError, match="Timed out") as exc_info:
        timeout_store.ensure_index()
    assert sleeps_timeout == [1.0, 2.0, 2.0]
    assert len(never_ready_client.describe_calls) == 4
    assert timeout_store._index_verified is False
    assert "secret-pc-token" not in str(exc_info.value)

    # Data-plane operations also fail without marking verified when readiness times out.
    with pytest.raises(PineconeStoreError, match="Timed out"):
        timeout_store.query([0.1] * DEFAULT_VECTOR_DIMENSION)
    assert timeout_store._index_verified is False
    assert never_ready_client.index_obj.query_calls == []


def test_upsert_metadata_size_validation_below_at_and_above_40kb_limit() -> None:
    def _chunk_with_target_bytes(chunk_id: str, target_bytes: int) -> EvidenceChunk:
        probe = _make_chunk(chunk_id, metadata={"note": ""})
        base_bytes = len(
            json.dumps(
                build_chunk_metadata(probe),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        pad_len = target_bytes - base_bytes
        assert pad_len > 0
        chunk = _make_chunk(chunk_id, metadata={"note": "a" * pad_len})
        actual_bytes = len(
            json.dumps(
                build_chunk_metadata(chunk),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        assert actual_bytes == target_bytes
        return chunk

    below_chunk = _chunk_with_target_bytes("doc:Policy.pdf:p1:c_below", MAX_METADATA_BYTES - 1)
    exact_chunk = _chunk_with_target_bytes("doc:Policy.pdf:p1:c_exact", MAX_METADATA_BYTES)
    above_chunk = _chunk_with_target_bytes("doc:Policy.pdf:p1:c_above", MAX_METADATA_BYTES + 1)
    multibyte_above_chunk = _make_chunk(
        "doc:Policy.pdf:p1:c_utf8",
        metadata={"note": "é" * (MAX_METADATA_BYTES // 2 + 1)},
    )

    fake_index = _FakePineconeIndex()
    fake_client = _FakePineconeClient(index=fake_index)
    store = PineconeVectorStore(settings=_make_settings(), client=fake_client)

    ok_summary = store.upsert_chunks(
        [below_chunk, exact_chunk],
        {
            below_chunk.chunk_id: [0.1] * DEFAULT_VECTOR_DIMENSION,
            exact_chunk.chunk_id: [0.2] * DEFAULT_VECTOR_DIMENSION,
        },
    )
    assert ok_summary.upserted_count == 2
    assert len(fake_index.upsert_calls) == 1

    # Exceeding 40 KB (ASCII +1 byte or multibyte UTF-8) fails BEFORE describe_index/upsert calls.
    reject_index = _FakePineconeIndex()
    reject_client = _FakePineconeClient(index=reject_index)
    reject_store = PineconeVectorStore(settings=_make_settings(), client=reject_client)

    with pytest.raises(PineconeStoreError, match=above_chunk.chunk_id):
        reject_store.upsert_chunks(
            [exact_chunk, above_chunk],
            {
                exact_chunk.chunk_id: [0.2] * DEFAULT_VECTOR_DIMENSION,
                above_chunk.chunk_id: [0.3] * DEFAULT_VECTOR_DIMENSION,
            },
        )

    with pytest.raises(PineconeStoreError, match=multibyte_above_chunk.chunk_id):
        reject_store.upsert_chunks(
            [multibyte_above_chunk],
            {multibyte_above_chunk.chunk_id: [0.3] * DEFAULT_VECTOR_DIMENSION},
        )

    assert reject_client.describe_calls == []
    assert reject_index.upsert_calls == []


def test_sdk10_schema_fields_validation_and_host_routing() -> None:
    # Schema-only IndexModel (no deprecated top-level .dimension or .metric attributes)
    schema = SimpleNamespace(
        fields={
            "values": SimpleNamespace(type="dense_vector", dimension=1536, metric="cosine"),
        }
    )
    sdk10_client = _Sdk10Client(
        exists=True,
        schema=schema,
        host="https://byte-semantic-evidence-abc.svc.pinecone.io",
    )
    store = PineconeVectorStore(settings=_make_settings(), client=sdk10_client)

    matches = store.query([0.1] * DEFAULT_VECTOR_DIMENSION)
    assert matches == []
    assert sdk10_client.data_plane_calls == [
        {"name": "", "host": "https://byte-semantic-evidence-abc.svc.pinecone.io"}
    ]
    assert sdk10_client.legacy_index_calls == []

    # Wrong metric in schema fails validation.
    wrong_schema = SimpleNamespace(
        fields={"vec": {"type": "dense_vector", "dimension": 1536, "metric": "euclidean"}}
    )
    bad_store = PineconeVectorStore(
        settings=_make_settings(),
        client=_Sdk10Client(exists=True, schema=wrong_schema),
    )
    with pytest.raises(PineconeStoreError, match="metric 'euclidean'"):
        bad_store.ensure_index()

    # Hybrid/ambiguous schema with multiple dense fields fails cleanly.
    ambiguous_schema = SimpleNamespace(
        fields={
            "v1": SimpleNamespace(type="dense_vector", dimension=1536, metric="cosine"),
            "v2": SimpleNamespace(type="dense_vector", dimension=768, metric="cosine"),
        }
    )
    ambiguous_store = PineconeVectorStore(
        settings=_make_settings(),
        client=_Sdk10Client(exists=True, schema=ambiguous_schema),
    )
    with pytest.raises(PineconeStoreError, match="multiple dense vector fields"):
        ambiguous_store.ensure_index()


def test_build_chunk_metadata_preserves_provenance_and_blocks_author_overwrite() -> None:
    slack_chunk = _make_chunk(
        "slack:SL-0009:c0",
        source_type=SourceType.SLACK,
        parent_evidence_id="slack:SL-0009",
        source_file="slack/messages.json",
        citation="[SLACK: SL-0009]",
        chunk_index=0,
        total_chunks=1,
        content="Channel: #incidents\n\nEscrow hold confirmed.",
        timestamp_utc=datetime(2026, 7, 2, 10, 15, tzinfo=timezone.utc),
        metadata={
            "message_id": "SL-0009",
            "channel_id": "CH-02",
            "channel_name": "#incidents",
            "is_private": True,
            "thread_ts": None,
            "parent_message_id": None,
            "reply_count": 3,
            "nested_unknown": {"foo": "bar"},
            "mixed_list": ["ok", 123],
            # Attempted top-level collisions must never overwrite core or flattened Slack author fields
            "citation": "[FAKE: OVERWRITE]",
            "author_name": "Malicious Overwrite",
            "author_email": "spoof@evil.invalid",
            "author": {
                "name": "Asha Rao",
                "display_name": "asha.rao",
                "role": "Payments Lead",
                "department": "Finance",
                "email": "asha@mwi.in",
                "secret_extra": "ignored",
            },
        },
    )

    flat = build_chunk_metadata(slack_chunk)

    assert flat["chunk_id"] == "slack:SL-0009:c0"
    assert flat["parent_evidence_id"] == "slack:SL-0009"
    assert flat["source_type"] == "slack"
    assert flat["source_file"] == "slack/messages.json"
    assert flat["citation"] == "[SLACK: SL-0009]"
    assert flat["chunk_index"] == 0
    assert flat["total_chunks"] == 1
    assert flat["content"] == "Channel: #incidents\n\nEscrow hold confirmed."
    assert flat["timestamp_utc"] == "2026-07-02T10:15:00Z"
    assert isinstance(flat["timestamp_epoch"], int)

    assert flat["author_name"] == "Asha Rao"
    assert flat["author_display_name"] == "asha.rao"
    assert flat["author_role"] == "Payments Lead"
    assert flat["author_department"] == "Finance"
    assert flat["author_email"] == "asha@mwi.in"
    assert "author" not in flat
    assert "author_secret_extra" not in flat
    assert "thread_ts" not in flat
    assert "parent_message_id" not in flat
    assert "nested_unknown" not in flat
    assert "mixed_list" not in flat


def test_upsert_chunks_pairs_by_id_handles_partial_pipeline_results_and_payload_limits() -> None:
    chunks = [_make_chunk(f"doc:Policy.pdf:p1:c{i}", chunk_index=i, total_chunks=5) for i in range(5)]

    # Simulate chunk c2 failing during batch embedding while c0, c1, c3, c4 succeeded.
    reversed_success_map = {
        chunk.chunk_id: [float(idx + 1)] * DEFAULT_VECTOR_DIMENSION
        for idx, chunk in reversed(list(enumerate(chunks)))
        if chunk.chunk_id != "doc:Policy.pdf:p1:c2"
    }
    partial_pipeline = EmbeddingPipelineResult(
        embeddings=[],
        embeddings_by_chunk_id=reversed_success_map,
        failed_chunk_ids=["doc:Policy.pdf:p1:c2"],
        batch_failures=[],
        total_chunks=5,
        total_batches=2,
        completed_batches=2,
        successful_batches=1,
        failed_batches=1,
    )

    fake_index = _FakePineconeIndex()
    fake_client = _FakePineconeClient(index=fake_index)
    store = PineconeVectorStore(settings=_make_settings(), client=fake_client)

    # Strict default (skip_failed=False) still rejects missing vectors.
    with pytest.raises(PineconeStoreError, match="Missing embedding vector for chunk_id 'doc:Policy.pdf:p1:c2'"):
        store.upsert_chunks(chunks, partial_pipeline)

    # Plain Mapping must NEVER skip missing vectors even when skip_failed=True.
    with pytest.raises(PineconeStoreError, match="Missing embedding vector for chunk_id 'doc:Policy.pdf:p1:c2'"):
        store.upsert_chunks(chunks, reversed_success_map, skip_failed=True)

    # Unexpected missing chunk not listed in failed_chunk_ids still fails when skip_failed=True.
    unexpected_missing = EmbeddingPipelineResult(
        embeddings=[],
        embeddings_by_chunk_id={
            c.chunk_id: [1.0] * DEFAULT_VECTOR_DIMENSION
            for c in chunks
            if c.chunk_id not in {"doc:Policy.pdf:p1:c2", "doc:Policy.pdf:p1:c3"}
        },
        failed_chunk_ids=["doc:Policy.pdf:p1:c2"],
        batch_failures=[],
        total_chunks=5,
        total_batches=2,
        completed_batches=2,
        successful_batches=1,
        failed_batches=1,
    )
    with pytest.raises(PineconeStoreError, match="Missing embedding vector for chunk_id 'doc:Policy.pdf:p1:c3'"):
        store.upsert_chunks(chunks, unexpected_missing, skip_failed=True)

    # skip_failed=True with EmbeddingPipelineResult uploads succeeded chunks by ID and records skipped_chunk_ids.
    summary = store.upsert_chunks(chunks, partial_pipeline, batch_size=2, skip_failed=True)

    assert isinstance(summary, PineconeUpsertResult)
    assert summary.total_chunks == 4
    assert summary.upserted_count == 4
    assert summary.batch_count == 2
    assert summary.upserted_chunk_ids == (
        "doc:Policy.pdf:p1:c0",
        "doc:Policy.pdf:p1:c1",
        "doc:Policy.pdf:p1:c3",
        "doc:Policy.pdf:p1:c4",
    )
    assert summary.skipped_chunk_ids == ("doc:Policy.pdf:p1:c2",)
    assert [v["id"] for call in fake_index.upsert_calls for v in call["vectors"]] == list(
        summary.upserted_chunk_ids
    )
    assert fake_index.upsert_calls[1]["vectors"][0]["values"] == [4.0] * DEFAULT_VECTOR_DIMENSION

    # All-failed pipeline with skip_failed=True completes with zero upserts and no SDK calls.
    all_failed_client = _FakePineconeClient()
    all_failed_store = PineconeVectorStore(settings=_make_settings(), client=all_failed_client)
    all_failed = EmbeddingPipelineResult(
        embeddings=[],
        embeddings_by_chunk_id={},
        failed_chunk_ids=[c.chunk_id for c in chunks],
        batch_failures=[],
        total_chunks=5,
        total_batches=1,
        completed_batches=1,
        successful_batches=0,
        failed_batches=1,
    )
    empty_summary = all_failed_store.upsert_chunks(chunks, all_failed, skip_failed=True)
    assert empty_summary.upserted_count == 0
    assert empty_summary.batch_count == 0
    assert empty_summary.skipped_chunk_ids == tuple(c.chunk_id for c in chunks)
    assert all_failed_client.describe_calls == []


def test_upsert_respects_max_batch_size_payload_byte_budget_and_reports_partial_failures() -> None:
    chunks = [_make_chunk(f"doc:Policy.pdf:p1:c{i}", chunk_index=i, total_chunks=4) for i in range(4)]
    vectors = {c.chunk_id: [0.25] * DEFAULT_VECTOR_DIMENSION for c in chunks}

    # Reject batch_size > 1000 before SDK calls.
    store = PineconeVectorStore(settings=_make_settings(), client=_FakePineconeClient())
    with pytest.raises(PineconeStoreError, match=str(MAX_UPSERT_BATCH_SIZE)):
        store.upsert_chunks(chunks, vectors, batch_size=MAX_UPSERT_BATCH_SIZE + 1)

    # Byte budget splits a large batch_size cleanly into smaller requests.
    byte_index = _FakePineconeIndex()
    byte_store = PineconeVectorStore(
        settings=_make_settings(),
        client=_FakePineconeClient(index=byte_index),
    )
    byte_summary = byte_store.upsert_chunks(
        chunks,
        vectors,
        batch_size=100,
        max_payload_bytes=16_000,
    )
    assert byte_summary.batch_count >= 2
    assert byte_summary.upserted_count == 4

    # Single oversized payload rejected before SDK calls.
    with pytest.raises(PineconeStoreError, match="exceeds max_payload_bytes"):
        byte_store.upsert_chunks(chunks, vectors, max_payload_bytes=500)

    # Mid-stream upsert failure reports already-upserted vs remaining failed chunk IDs accurately.
    partial_index = _FakePineconeIndex(
        upsert_outcomes=[2, PineconeError("raw secret payload leak")]
    )
    partial_store = PineconeVectorStore(
        settings=_make_settings(),
        client=_FakePineconeClient(index=partial_index),
    )
    with pytest.raises(PineconeStoreError) as exc_info:
        partial_store.upsert_chunks(chunks, vectors, batch_size=2)

    err = exc_info.value
    assert err.upserted_count == 2
    assert err.completed_batches == 1
    assert err.upserted_chunk_ids == ("doc:Policy.pdf:p1:c0", "doc:Policy.pdf:p1:c1")
    assert err.failed_chunk_ids == ("doc:Policy.pdf:p1:c2", "doc:Policy.pdf:p1:c3")
    assert "raw secret payload leak" not in str(err)


def test_upsert_chunks_rejects_invalid_inputs_before_sdk_calls() -> None:
    fake_index = _FakePineconeIndex()
    fake_client = _FakePineconeClient(index=fake_index)
    store = PineconeVectorStore(settings=_make_settings(), client=fake_client)

    c0 = _make_chunk("doc:Policy.pdf:p1:c0")
    c1 = _make_chunk("doc:Policy.pdf:p1:c1", chunk_index=1)
    valid_vec = [0.5] * DEFAULT_VECTOR_DIMENSION

    with pytest.raises(PineconeStoreError, match="Missing embedding vector"):
        store.upsert_chunks([c0, c1], {c0.chunk_id: valid_vec})
    with pytest.raises(PineconeStoreError, match="Duplicate chunk_id"):
        store.upsert_chunks([c0, c0], {c0.chunk_id: valid_vec})
    with pytest.raises(PineconeStoreError, match="Invalid dimension"):
        store.upsert_chunks([c0], {c0.chunk_id: [0.5] * 768})
    with pytest.raises(PineconeStoreError, match="non-finite"):
        store.upsert_chunks([c0], {c0.chunk_id: [float("nan")] + [0.5] * (DEFAULT_VECTOR_DIMENSION - 1)})

    log_chunk = EvidenceChunk.model_construct(
        chunk_id="log:auth.log:1:c0",
        parent_evidence_id="log:auth.log:1",
        source_type=SourceType.LOG,
        source_file="logs/auth.log",
        source_record_id="L1",
        chunk_index=0,
        total_chunks=1,
        content="2026-07-02T10:00:00Z [AUTH] login",
        citation="[LOG: auth.log:1]",
        timestamp_utc=None,
        metadata={},
    )
    with pytest.raises(PineconeStoreError, match="Unsupported source_type"):
        store.upsert_chunks([log_chunk], {log_chunk.chunk_id: valid_vec})

    with pytest.raises(PineconeStoreError, match="must not be empty"):
        store.upsert_chunks([], {})
    with pytest.raises(PineconeStoreError, match="batch_size"):
        store.upsert_chunks([c0], {c0.chunk_id: valid_vec}, batch_size=0)

    assert fake_client.describe_calls == []
    assert fake_index.upsert_calls == []


def test_query_with_filters_include_values_empty_matches_and_param_validation() -> None:
    fake_matches = [
        SimpleNamespace(
            id="email:EM-0018:c0",
            score=0.91,
            metadata={
                "citation": "[EMAIL: EM-0018]",
                "parent_evidence_id": "email:EM-0018",
                "source_type": "email",
                "source_file": "emails/emails.json",
                "chunk_index": 0,
                "total_chunks": 1,
                "content": "Escalation notice attached.",
            },
            values=[0.2] * DEFAULT_VECTOR_DIMENSION,
        )
    ]
    fake_index = _FakePineconeIndex(query_matches=fake_matches)
    fake_client = _FakePineconeClient(index=fake_index)
    store = PineconeVectorStore(settings=_make_settings(), client=fake_client)

    results = store.query(
        [0.1] * DEFAULT_VECTOR_DIMENSION,
        top_k=5,
        metadata_filter={"source_type": {"$eq": "email"}},
        namespace="custom-ns",
        include_values=True,
    )

    assert len(fake_index.query_calls) == 1
    q_call = fake_index.query_calls[0]
    assert q_call["top_k"] == 5
    assert q_call["namespace"] == "custom-ns"
    assert q_call["filter"] == {"source_type": {"$eq": "email"}}
    assert q_call["include_metadata"] is True
    assert q_call["include_values"] is True

    assert len(results) == 1
    match = results[0]
    assert isinstance(match, PineconeQueryMatch)
    assert match.chunk_id == "email:EM-0018:c0"
    assert match.score == 0.91
    assert match.citation == "[EMAIL: EM-0018]"
    assert match.values == [0.2] * DEFAULT_VECTOR_DIMENSION

    # Empty matches handled cleanly.
    empty_store = PineconeVectorStore(
        settings=_make_settings(),
        client=_FakePineconeClient(index=_FakePineconeIndex(query_matches=[])),
    )
    assert empty_store.query([0.1] * DEFAULT_VECTOR_DIMENSION) == []

    # Invalid query arguments rejected before SDK calls.
    valid_vec = [0.1] * DEFAULT_VECTOR_DIMENSION
    with pytest.raises(PineconeStoreError, match="Invalid dimension"):
        empty_store.query([0.1] * 100)
    with pytest.raises(PineconeStoreError, match="top_k"):
        empty_store.query(valid_vec, top_k=0)
    with pytest.raises(PineconeStoreError, match="top_k"):
        empty_store.query(valid_vec, top_k=-2)
    with pytest.raises(PineconeStoreError, match="metadata_filter"):
        empty_store.query(valid_vec, metadata_filter="not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(PineconeStoreError, match="namespace"):
        empty_store.query(valid_vec, namespace="   ")


def test_query_normalizes_blank_provenance_and_rejects_malformed_matches() -> None:
    blank_provenance_match = SimpleNamespace(
        id="doc:Policy.pdf:p1:c0",
        score=0.55,
        metadata={
            "citation": "   ",
            "parent_evidence_id": "",
            "source_type": "document",
            "source_file": "   ",
            "content": "",
        },
        values=None,
    )
    blank_store = PineconeVectorStore(
        settings=_make_settings(),
        client=_FakePineconeClient(index=_FakePineconeIndex(query_matches=[blank_provenance_match])),
    )
    parsed = blank_store.query([0.1] * DEFAULT_VECTOR_DIMENSION)
    assert len(parsed) == 1
    assert parsed[0].citation is None
    assert parsed[0].parent_evidence_id is None
    assert parsed[0].source_file is None
    assert parsed[0].content is None
    assert parsed[0].source_type == "document"

    malformed_cases: list[tuple[dict[str, Any], bool]] = [
        ({"id": "c0", "score": True, "metadata": {}}, False),  # bool score
        ({"id": "c0", "score": float("nan"), "metadata": {}}, False),  # non-finite score
        ({"id": None, "score": 0.9, "metadata": {}}, False),  # missing ID
        ({"id": 123, "score": 0.9, "metadata": {}}, False),  # non-str ID
        ({"id": "c0", "score": 0.9, "metadata": {}, "values": "not-a-vector"}, True),  # str values
        ({"id": "c0", "score": 0.9, "metadata": {}, "values": b"bytes"}, True),  # bytes values
        ({"id": "c0", "score": 0.9, "metadata": {}, "values": [True, 0.2]}, True),  # bool element
        ({"id": "c0", "score": 0.9, "metadata": "not-a-mapping"}, False),  # bad metadata
    ]
    for match_fields, include_values in malformed_cases:
        bad_store = PineconeVectorStore(
            settings=_make_settings(),
            client=_FakePineconeClient(
                index=_FakePineconeIndex(query_matches=[SimpleNamespace(**match_fields)])
            ),
        )
        with pytest.raises(PineconeStoreError):
            bad_store.query([0.1] * DEFAULT_VECTOR_DIMENSION, include_values=include_values)


def test_sdk_errors_are_wrapped_without_exposing_secrets() -> None:
    secret_sdk_exc = UnauthorizedError(
        message="bad api key raw-pc-secret-token",
        status_code=401,
        body={"error": "bad api key raw-pc-secret-token"},
        headers={"Api-Key": "raw-pc-secret-token"},
    )
    failing_client = _FakePineconeClient(has_index_exc=secret_sdk_exc)
    store = PineconeVectorStore(settings=_make_settings("raw-pc-secret-token"), client=failing_client)

    with pytest.raises(PineconeStoreError) as exc_info:
        store.index_exists()

    msg = str(exc_info.value)
    assert "UnauthorizedError" in msg
    assert "401" in msg
    assert "raw-pc-secret-token" not in msg

    failing_index = _FakePineconeIndex(query_exc=PineconeError("secret leak xyz"))
    query_client = _FakePineconeClient(index=failing_index)
    query_store = PineconeVectorStore(settings=_make_settings(), client=query_client)

    with pytest.raises(PineconeStoreError) as q_exc:
        query_store.query([0.1] * DEFAULT_VECTOR_DIMENSION)

    assert "PineconeError" in str(q_exc.value)
    assert "secret leak xyz" not in str(q_exc.value)
