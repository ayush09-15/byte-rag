import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors
from pydantic import SecretStr

from app.core.config import Settings
from app.embeddings.gemini import DEFAULT_EMBEDDING_DIMENSIONS, GeminiEmbeddingProvider
from app.schemas.evidence import SourceType
from app.vectorstore import indexing
from app.vectorstore.indexing import (
    SemanticIndexingError,
    SemanticIndexResult,
    index_semantic_corpus,
)
from app.vectorstore.pinecone_store import PineconeVectorStore

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ingest_semantic_corpus  # noqa: E402


def _create_synthetic_dataset(root: Path) -> Path:
    docs_dir = root / "documents"
    docs_dir.mkdir(parents=True)
    (docs_dir / "a_policy.md").write_text(
        "# Payout Policy\nCreator payouts release after verification.\n\n"
        "## Escalation\nContact finance operations on settlement hold.\n",
        encoding="utf-8",
    )
    (docs_dir / "b_notes.txt").write_text(
        "1. SLA TARGETS\n--------------\nStandard gateway SLA is 24 hours.\n",
        encoding="utf-8",
    )

    emails_dir = root / "emails"
    att_dir = emails_dir / "attachments"
    att_dir.mkdir(parents=True)
    (att_dir / "gateway_alert.txt").write_text(
        "Gateway alert: settlement retries spiked on 2026-07-02.",
        encoding="utf-8",
    )
    (emails_dir / "emails.json").write_text(
        json.dumps(
            [
                {
                    "email_id": "EM-0001",
                    "thread_id": "THR-0001",
                    "timestamp_utc": "2026-07-02T09:00:00Z",
                    "sender": "finance@mwi.in",
                    "recipients": ["ops@mwi.in"],
                    "cc": [],
                    "subject": "Settlement Escalation",
                    "body": "Review attached alert for creator payout failures.",
                    "attachments": ["gateway_alert.txt"],
                }
            ]
        ),
        encoding="utf-8",
    )

    slack_dir = root / "slack"
    slack_dir.mkdir(parents=True)
    (slack_dir / "users.json").write_text(
        json.dumps(
            [
                {
                    "user_id": "U-001",
                    "emp_id": "EMP-001",
                    "name": "Asha Rao",
                    "display_name": "asha.rao",
                    "role": "Payments Lead",
                    "department": "Finance",
                    "email": "asha@mwi.in",
                    "is_admin": False,
                }
            ]
        ),
        encoding="utf-8",
    )
    (slack_dir / "channels.json").write_text(
        json.dumps(
            [
                {
                    "channel_id": "CH-01",
                    "name": "incidents",
                    "channel_name": "#incidents",
                    "is_private": False,
                    "created_at": "2026-06-01T00:00:00Z",
                    "topic": "Incidents",
                    "purpose": "Track incidents",
                    "member_user_ids": ["U-001"],
                    "message_count": 1,
                }
            ]
        ),
        encoding="utf-8",
    )
    (slack_dir / "messages.json").write_text(
        json.dumps(
            [
                {
                    "message_id": "SL-0001",
                    "channel_id": "CH-01",
                    "channel_name": "#incidents",
                    "thread_ts": None,
                    "is_thread_reply": False,
                    "user_id": "U-001",
                    "emp_id": "EMP-001",
                    "timestamp_utc": "2026-07-02T10:15:00Z",
                    "text": "Investigating payout hold queue.",
                }
            ]
        ),
        encoding="utf-8",
    )

    # Structured sources must never enter the semantic indexing pipeline.
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True)
    (logs_dir / "auth_access.log").write_text(
        "2026-07-02T10:00:00Z [AUTH] emp_id=EMP-001 action=LOGIN\n",
        encoding="utf-8",
    )
    (logs_dir / "gifting_events.csv").write_text(
        "timestamp_utc,amount_inr\n2026-07-02T10:00:00Z,500.00\n",
        encoding="utf-8",
    )
    sql_dir = root / "sql"
    sql_dir.mkdir(parents=True)
    (sql_dir / "mwi.db").write_bytes(b"SQLite format 3\x00")
    return root


def _make_settings(
    *,
    dataset_dir: Path,
    google_api_key: str | None = "test-google-secret",
    cohere_api_key: str | None = "test-cohere-secret",
    pinecone_api_key: str | None = "test-pinecone-secret",
) -> Settings:
    return Settings(
        _env_file=None,
        dataset_dir=dataset_dir,
        google_api_key=SecretStr(google_api_key) if google_api_key is not None else None,
        cohere_api_key=SecretStr(cohere_api_key) if cohere_api_key is not None else None,
        pinecone_api_key=SecretStr(pinecone_api_key) if pinecone_api_key is not None else None,
        pinecone_index_name="byte-semantic-evidence",
        pinecone_namespace="mwi",
    )


def _deterministic_vector(text: str, dim: int = DEFAULT_EMBEDDING_DIMENSIONS) -> list[float]:
    base = float((sum(ord(ch) for ch in text) % 97) + 1)
    return [base + (i * 0.0001) for i in range(dim)]


class _FakeGenAIModels:
    def __init__(self, fail_call_indexes: set[int] | None = None) -> None:
        self.calls: list[list[str]] = []
        self._fail_call_indexes = fail_call_indexes or set()

    def embed_content(self, *, model: str, contents, config) -> SimpleNamespace:
        call_idx = len(self.calls)
        texts = list(contents)
        self.calls.append(texts)
        if call_idx in self._fail_call_indexes:
            raise genai_errors.ClientError(
                403,
                {"error": {"message": "forbidden raw-google-secret"}},
            )
        vectors = [_deterministic_vector(t) for t in texts]
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=v) for v in vectors]
        )


class _FakeGenAIClient:
    def __init__(self, fail_call_indexes: set[int] | None = None) -> None:
        self.models = _FakeGenAIModels(fail_call_indexes=fail_call_indexes)


class _FakePineconeIndex:
    def __init__(self) -> None:
        self.upsert_calls: list[dict[str, Any]] = []

    def upsert(self, *, vectors, namespace: str = "") -> SimpleNamespace:
        batch = list(vectors)
        self.upsert_calls.append({"vectors": batch, "namespace": namespace})
        return SimpleNamespace(upserted_count=len(batch))


class _FakePineconeClient:
    def __init__(
        self,
        *,
        exists: bool = True,
        dimension: int = 1536,
        metric: str = "cosine",
        ready: bool = True,
        state: str = "Ready",
    ) -> None:
        self.exists = exists
        self.dimension = dimension
        self.metric = metric
        self.ready = ready
        self.state = state
        self.index_obj = _FakePineconeIndex()
        self.has_index_calls: list[str] = []
        self.describe_calls: list[str] = []
        self.create_calls: list[dict[str, Any]] = []
        self.data_plane_calls: list[dict[str, str]] = []

    def has_index(self, name: str) -> bool:
        self.has_index_calls.append(name)
        return self.exists

    def describe_index(self, name: str) -> SimpleNamespace:
        self.describe_calls.append(name)
        return SimpleNamespace(
            name=name,
            host="https://byte-semantic-evidence.svc.pinecone.io",
            status=SimpleNamespace(ready=self.ready, state=self.state),
            schema=SimpleNamespace(
                fields={
                    "values": SimpleNamespace(
                        type="dense_vector",
                        dimension=self.dimension,
                        metric=self.metric,
                    )
                }
            ),
        )

    def create_index(self, **kwargs: Any) -> SimpleNamespace:
        self.create_calls.append(kwargs)
        raise AssertionError("create_index must not be called by semantic indexing pre-checks")

    def index(self, name: str = "", *, host: str = "") -> _FakePineconeIndex:
        self.data_plane_calls.append({"name": name, "host": host})
        return self.index_obj


def test_dry_run_skips_providers_network_and_excludes_structured_sources(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mwi_dry_run")
    settings = _make_settings(
        dataset_dir=dataset_root,
        google_api_key=None,
        pinecone_api_key=None,
    )

    def _forbid_ctor(*args, **kwargs):
        raise AssertionError("Providers must not be instantiated during dry-run")

    monkeypatch.setattr(indexing, "GeminiEmbeddingProvider", _forbid_ctor)
    monkeypatch.setattr(indexing, "PineconeVectorStore", _forbid_ctor)

    result = index_semantic_corpus(settings=settings, dry_run=True)

    assert isinstance(result, SemanticIndexResult)
    assert result.dry_run is True
    assert result.dataset_dir == dataset_root.resolve()
    assert result.index_name == "byte-semantic-evidence"
    assert result.namespace == "mwi"
    assert result.embedding_result is None
    assert result.upsert_result is None

    assert result.evidence_count == 6
    assert result.evidence_counts_by_source == {
        SourceType.DOCUMENT.value: 3,
        SourceType.EMAIL.value: 1,
        SourceType.EMAIL_ATTACHMENT.value: 1,
        SourceType.SLACK.value: 1,
    }
    assert result.chunk_count == 6
    assert result.chunk_counts_by_source == {
        SourceType.DOCUMENT.value: 3,
        SourceType.EMAIL.value: 1,
        SourceType.EMAIL_ATTACHMENT.value: 1,
        SourceType.SLACK.value: 1,
    }


def test_successful_orchestration_preserves_ids_citations_and_counts(tmp_path: Path) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mwi_live_mocked")
    settings = _make_settings(dataset_dir=dataset_root)

    fake_genai = _FakeGenAIClient()
    fake_pc = _FakePineconeClient(exists=True, dimension=1536, metric="cosine", ready=True)
    provider = GeminiEmbeddingProvider(settings=settings, client=fake_genai)  # type: ignore[arg-type]
    store = PineconeVectorStore(settings=settings, client=fake_pc)  # type: ignore[arg-type]

    progress_events: list[tuple[int, int]] = []
    sleep_calls: list[float] = []
    result = index_semantic_corpus(
        settings=settings,
        embedding_provider=provider,
        vector_store=store,
        embedding_batch_size=2,
        upsert_batch_size=4,
        inter_batch_delay_seconds=1.5,
        sleep_fn=sleep_calls.append,
        on_embedding_progress=lambda done, total: progress_events.append((done, total)),
    )

    assert sleep_calls == [1.5, 1.5]

    assert result.dry_run is False
    assert fake_pc.has_index_calls == ["byte-semantic-evidence", "byte-semantic-evidence"]
    assert fake_pc.describe_calls == ["byte-semantic-evidence"]
    assert fake_pc.create_calls == []
    assert progress_events == [(1, 3), (2, 3), (3, 3)]

    assert result.embedding_result is not None
    assert result.embedding_result.total_chunks == 6
    assert result.embedding_result.failed_chunk_ids == []

    assert result.upsert_result is not None
    assert result.upsert_result.total_chunks == 6
    assert result.upsert_result.upserted_count == 6
    assert result.upsert_result.batch_count == 2
    assert result.upsert_result.skipped_chunk_ids == ()

    upserted_vectors = [
        vec for call in fake_pc.index_obj.upsert_calls for vec in call["vectors"]
    ]
    assert all(call["namespace"] == "mwi" for call in fake_pc.index_obj.upsert_calls)
    assert len(upserted_vectors) == 6
    for vec in upserted_vectors:
        assert vec["id"].endswith(":c0")
        assert vec["values"] == _deterministic_vector(vec["metadata"]["content"])
        assert vec["metadata"]["citation"]
        assert vec["metadata"]["source_type"] in {
            "document",
            "email",
            "email_attachment",
            "slack",
        }


def test_validation_ordering_fails_before_embedding_or_index_creation(tmp_path: Path) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mwi_validation")

    # 1. Missing GOOGLE_API_KEY fails before calling Pinecone store or Gemini.
    pc_never_called = _FakePineconeClient()
    store_never_called = PineconeVectorStore(
        settings=_make_settings(dataset_dir=dataset_root),
        client=pc_never_called,  # type: ignore[arg-type]
    )
    with pytest.raises(SemanticIndexingError, match="GOOGLE_API_KEY"):
        index_semantic_corpus(
            settings=_make_settings(dataset_dir=dataset_root, google_api_key=None),
            vector_store=store_never_called,
        )
    assert pc_never_called.has_index_calls == []

    # 2. Missing PINECONE_API_KEY fails before making any Gemini embedding calls.
    genai_never_called = _FakeGenAIClient()
    provider = GeminiEmbeddingProvider(
        settings=_make_settings(dataset_dir=dataset_root),
        client=genai_never_called,  # type: ignore[arg-type]
    )
    with pytest.raises(SemanticIndexingError, match="PINECONE_API_KEY"):
        index_semantic_corpus(
            settings=_make_settings(dataset_dir=dataset_root, pinecone_api_key=None),
            embedding_provider=provider,
        )
    assert genai_never_called.models.calls == []

    # 3. Missing Pinecone index fails cleanly without calling create_index or Gemini.
    missing_pc = _FakePineconeClient(exists=False)
    missing_store = PineconeVectorStore(
        settings=_make_settings(dataset_dir=dataset_root),
        client=missing_pc,  # type: ignore[arg-type]
    )
    with pytest.raises(SemanticIndexingError, match="does not exist"):
        index_semantic_corpus(
            settings=_make_settings(dataset_dir=dataset_root),
            embedding_provider=provider,
            vector_store=missing_store,
        )
    assert missing_pc.create_calls == []
    assert genai_never_called.models.calls == []

    # 4. Existing index with wrong dimension, wrong metric, or unready state fails BEFORE Gemini.
    for bad_client, match_text in [
        (_FakePineconeClient(exists=True, dimension=768, metric="cosine"), "dimension 768"),
        (_FakePineconeClient(exists=True, dimension=1536, metric="dotproduct"), "metric 'dotproduct'"),
        (_FakePineconeClient(exists=True, ready=False, state="InitializationFailed"), "not ready"),
    ]:
        bad_store = PineconeVectorStore(
            settings=_make_settings(dataset_dir=dataset_root),
            client=bad_client,  # type: ignore[arg-type]
            readiness_timeout_seconds=0.0,
        )
        with pytest.raises(SemanticIndexingError, match=match_text):
            index_semantic_corpus(
                settings=_make_settings(dataset_dir=dataset_root),
                embedding_provider=provider,
                vector_store=bad_store,
            )
    assert genai_never_called.models.calls == []


def test_strict_failure_vs_explicit_partial_failure(tmp_path: Path) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mwi_partial")
    settings = _make_settings(dataset_dir=dataset_root)

    # Batch 1 (chunk index 2, 3) fails with permanent 403; batches 0 and 2 succeed.
    strict_genai = _FakeGenAIClient(fail_call_indexes={1})
    strict_pc = _FakePineconeClient()
    with pytest.raises(SemanticIndexingError, match="strict mode") as exc_info:
        index_semantic_corpus(
            settings=settings,
            embedding_provider=GeminiEmbeddingProvider(settings=settings, client=strict_genai),  # type: ignore[arg-type]
            vector_store=PineconeVectorStore(settings=settings, client=strict_pc),  # type: ignore[arg-type]
            embedding_batch_size=2,
            upsert_batch_size=10,
            inter_batch_delay_seconds=0.0,
            skip_failed=False,
        )

    assert "raw-google-secret" not in str(exc_info.value)
    assert exc_info.value.embedding_result is not None
    assert len(exc_info.value.embedding_result.failed_chunk_ids) == 2
    assert strict_pc.index_obj.upsert_calls == []

    # Explicit partial mode skips failed chunk IDs and uploads the 4 succeeded chunks cleanly.
    partial_genai = _FakeGenAIClient(fail_call_indexes={1})
    partial_pc = _FakePineconeClient()
    partial_result = index_semantic_corpus(
        settings=settings,
        embedding_provider=GeminiEmbeddingProvider(settings=settings, client=partial_genai),  # type: ignore[arg-type]
        vector_store=PineconeVectorStore(settings=settings, client=partial_pc),  # type: ignore[arg-type]
        embedding_batch_size=2,
        upsert_batch_size=10,
        inter_batch_delay_seconds=0.0,
        skip_failed=True,
    )

    assert partial_result.embedding_result is not None
    assert len(partial_result.embedding_result.failed_chunk_ids) == 2
    assert partial_result.upsert_result is not None
    assert partial_result.upsert_result.upserted_count == 4
    assert partial_result.upsert_result.skipped_chunk_ids == tuple(
        partial_result.embedding_result.failed_chunk_ids
    )
    assert [
        v["id"] for call in partial_pc.index_obj.upsert_calls for v in call["vectors"]
    ] == list(partial_result.upsert_result.upserted_chunk_ids)


def test_cli_dry_run_mode_reports_counts_without_network(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mwi_cli_dry")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)

    exit_code = ingest_semantic_corpus.main(
        ["--dry-run", "--dataset-dir", str(dataset_root)]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Semantic indexing completed (dry-run)" in captured.out
    assert "Target Pinecone index: byte-semantic-evidence" in captured.out
    assert "Target Pinecone namespace: mwi" in captured.out
    assert "Semantic Evidence loaded: 6" in captured.out
    assert "Semantic EvidenceChunks generated: 6" in captured.out
    assert captured.err == ""


def test_cli_strict_failure_prints_truncated_failed_ids_without_secrets(
    capsys,
    monkeypatch,
) -> None:
    from app.embeddings.pipeline import BatchFailure, EmbeddingPipelineResult

    failed_ids = [f"doc:Policy.pdf:p1:c{i}" for i in range(25)]
    partial_result = EmbeddingPipelineResult(
        embeddings=[],
        embeddings_by_chunk_id={},
        failed_chunk_ids=failed_ids,
        batch_failures=[
            BatchFailure(
                batch_index=0,
                chunk_ids=tuple(failed_ids),
                error_type="EmbeddingError",
                status_code=403,
                retryable=False,
                attempts=1,
                message="Gemini embedding request failed (ClientError, code=403).",
            )
        ],
        total_chunks=25,
        total_batches=2,
        completed_batches=2,
        successful_batches=1,
        failed_batches=1,
    )

    def _fail_strict(**kwargs):
        raise SemanticIndexingError(
            "Embedding failed for 25 chunk(s) across 1 batch(es); aborting Pinecone upsert under strict mode.",
            embedding_result=partial_result,
        )

    monkeypatch.setattr(ingest_semantic_corpus, "index_semantic_corpus", _fail_strict)
    monkeypatch.setenv("GOOGLE_API_KEY", "live-google-secret-value")
    monkeypatch.setenv("PINECONE_API_KEY", "live-pinecone-secret-value")

    exit_code = ingest_semantic_corpus.main([])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Semantic indexing: FAILED" in captured.err
    assert "Failed chunks: 25 (failed batches: 1/2)" in captured.err
    assert "doc:Policy.pdf:p1:c0" in captured.err
    assert "doc:Policy.pdf:p1:c19" in captured.err
    assert "doc:Policy.pdf:p1:c20" not in captured.err
    assert "5 more omitted" in captured.err
    assert "Failed batch details:" in captured.err
    assert (
        "Batch 1: chunks=25, error_type=EmbeddingError, status=403, "
        "retryable=False, attempts=1, message=Gemini embedding request failed (ClientError, code=403)."
    ) in captured.err
    assert "live-google-secret-value" not in captured.err
    assert "live-pinecone-secret-value" not in captured.err


def test_cli_batch_failure_preview_limit_20_and_partial_report_display(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    from app.embeddings.pipeline import BatchFailure, EmbeddingPipelineResult
    from app.vectorstore.pinecone_store import PineconeUpsertResult

    batch_failures = [
        BatchFailure(
            batch_index=i,
            chunk_ids=(f"doc:Policy.pdf:p1:c{i}", f"doc:Policy.pdf:p1:c{i}_b"),
            error_type="EmbeddingError" if i < 20 else "TimeoutError",
            status_code=429 if i % 2 == 0 else None,
            retryable=True,
            attempts=4,
            message="Gemini embedding request failed (ClientError, code=429)."
            if i % 2 == 0
            else "Transient network error during batch embedding (TimeoutError).",
        )
        for i in range(23)
    ]
    failed_ids = [cid for bf in batch_failures for cid in bf.chunk_ids]
    partial_emb = EmbeddingPipelineResult(
        embeddings=[],
        embeddings_by_chunk_id={},
        failed_chunk_ids=failed_ids,
        batch_failures=batch_failures,
        total_chunks=50,
        total_batches=25,
        completed_batches=25,
        successful_batches=2,
        failed_batches=23,
    )
    partial_res = SemanticIndexResult(
        dataset_dir=tmp_path,
        index_name="byte-semantic-evidence",
        namespace="mwi",
        dry_run=False,
        evidence_count=10,
        evidence_counts_by_source={"document": 10},
        chunk_count=50,
        chunk_counts_by_source={"document": 50},
        embedding_result=partial_emb,
        upsert_result=PineconeUpsertResult(
            index_name="byte-semantic-evidence",
            namespace="mwi",
            total_chunks=4,
            upserted_count=4,
            batch_count=1,
            upserted_chunk_ids=("ok-1", "ok-2", "ok-3", "ok-4"),
            skipped_chunk_ids=tuple(failed_ids),
        ),
    )

    monkeypatch.setattr(ingest_semantic_corpus, "index_semantic_corpus", lambda **kwargs: partial_res)
    exit_code = ingest_semantic_corpus.main(["--allow-partial"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "Failed batch details:" in captured.out
    assert "Batch 1: chunks=2, error_type=EmbeddingError, status=429, retryable=True, attempts=4" in captured.out
    assert "Batch 2: chunks=2, error_type=EmbeddingError, retryable=True, attempts=4" in captured.out
    assert "Batch 20:" in captured.out
    assert "Batch 21:" not in captured.out
    assert "3 more failed batch(es) omitted" in captured.out


def test_cli_forwards_inter_batch_delay_and_rate_limit_defaults(monkeypatch) -> None:
    captured_kwargs: dict[str, Any] = {}

    def _capture_call(**kwargs):
        captured_kwargs.update(kwargs)
        return SemanticIndexResult(
            dataset_dir=Path("."),
            index_name="byte-semantic-evidence",
            namespace="mwi",
            dry_run=True,
            evidence_count=1,
            evidence_counts_by_source={"document": 1},
            chunk_count=1,
            chunk_counts_by_source={"document": 1},
        )

    monkeypatch.setattr(ingest_semantic_corpus, "index_semantic_corpus", _capture_call)

    exit_code = ingest_semantic_corpus.main(
        [
            "--dry-run",
            "--inter-batch-delay",
            "3.5",
            "--max-backoff",
            "45.0",
            "--max-retry-after",
            "180.0",
        ]
    )
    assert exit_code == 0
    assert captured_kwargs["embedding_batch_size"] == 25
    assert captured_kwargs["max_retries"] == 6
    assert captured_kwargs["inter_batch_delay_seconds"] == 3.5
    assert captured_kwargs["max_backoff_seconds"] == 45.0
    assert captured_kwargs["max_retry_after_seconds"] == 180.0


def test_strict_mode_blocks_pinecone_upsert_when_server_retry_delay_exceeds_max(
    tmp_path: Path,
) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mwi_deferred_strict")
    settings = _make_settings(dataset_dir=dataset_root)

    class _RateLimitModels:
        def __init__(self) -> None:
            self.calls = 0

        def embed_content(self, *, model: str, contents, config) -> SimpleNamespace:
            self.calls += 1
            if self.calls == 1:
                raise genai_errors.ClientError(
                    429,
                    {"error": {"message": "quota raw-google-secret"}},
                    response=SimpleNamespace(headers={"Retry-After": "86400"}),
                )
            vectors = [_deterministic_vector(t) for t in contents]
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=v) for v in vectors]
            )

    fake_genai = SimpleNamespace(models=_RateLimitModels())
    fake_pc = _FakePineconeClient()
    sleeps: list[float] = []

    with pytest.raises(SemanticIndexingError, match="strict mode") as exc_info:
        index_semantic_corpus(
            settings=settings,
            embedding_provider=GeminiEmbeddingProvider(settings=settings, client=fake_genai),  # type: ignore[arg-type]
            vector_store=PineconeVectorStore(settings=settings, client=fake_pc),  # type: ignore[arg-type]
            embedding_batch_size=3,
            max_retries=6,
            max_retry_after_seconds=300.0,
            inter_batch_delay_seconds=0.0,
            sleep_fn=sleeps.append,
            skip_failed=False,
        )

    assert sleeps == []
    assert fake_pc.index_obj.upsert_calls == []
    assert exc_info.value.embedding_result is not None
    failure = exc_info.value.embedding_result.batch_failures[0]
    assert failure.status_code == 429
    assert failure.retryable is True
    assert failure.attempts == 1
    assert "raw-google-secret" not in failure.message
    assert "deferred" in failure.message.lower()


def test_provider_selection_default_gemini_explicit_cohere_and_injection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mwi_provider_select")

    # 1. Default provider_name ("gemini") instantiates GeminiEmbeddingProvider and blocks Cohere.
    fake_genai = _FakeGenAIClient()
    gemini_pc = _FakePineconeClient()
    monkeypatch.setattr(
        indexing,
        "GeminiEmbeddingProvider",
        lambda *, settings: GeminiEmbeddingProvider(settings=settings, client=fake_genai),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        indexing,
        "CohereEmbeddingProvider",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Cohere must not be constructed")),
    )
    default_res = index_semantic_corpus(
        settings=_make_settings(dataset_dir=dataset_root, cohere_api_key=None),
        vector_store=PineconeVectorStore(
            settings=_make_settings(dataset_dir=dataset_root),
            client=gemini_pc,  # type: ignore[arg-type]
        ),
        inter_batch_delay_seconds=0.0,
    )
    assert default_res.provider_name == "gemini"
    assert default_res.upsert_result is not None
    assert default_res.upsert_result.upserted_count == 6

    # 2. Explicit provider_name="cohere" instantiates CohereEmbeddingProvider with 1536 dims.
    from cohere.types import EmbedByTypeResponseEmbeddings
    from app.embeddings.cohere import CohereEmbeddingProvider

    class _FakeCohereClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def embed(self, *, model, texts, input_type, output_dimension, embedding_types):
            self.calls.append(
                {
                    "model": model,
                    "texts": list(texts),
                    "input_type": input_type,
                    "output_dimension": output_dimension,
                }
            )
            vectors = [_deterministic_vector(t, output_dimension) for t in texts]
            return SimpleNamespace(embeddings=EmbedByTypeResponseEmbeddings(float_=vectors))

    fake_cohere = _FakeCohereClient()
    cohere_pc = _FakePineconeClient()
    monkeypatch.setattr(
        indexing,
        "CohereEmbeddingProvider",
        lambda *, settings: CohereEmbeddingProvider(settings=settings, client=fake_cohere),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        indexing,
        "GeminiEmbeddingProvider",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Gemini must not be constructed")),
    )
    cohere_res = index_semantic_corpus(
        settings=_make_settings(dataset_dir=dataset_root, google_api_key=None),
        provider_name="cohere",
        vector_store=PineconeVectorStore(
            settings=_make_settings(dataset_dir=dataset_root),
            client=cohere_pc,  # type: ignore[arg-type]
        ),
        inter_batch_delay_seconds=0.0,
    )
    assert cohere_res.provider_name == "cohere"
    assert cohere_res.upsert_result is not None
    assert cohere_res.upsert_result.upserted_count == 6
    assert len(fake_cohere.calls) == 1
    assert fake_cohere.calls[0]["model"] == "embed-v4.0"
    assert fake_cohere.calls[0]["output_dimension"] == 1536
    assert fake_cohere.calls[0]["input_type"] == "search_document"

    # 3. Explicitly injected embedding_provider bypasses built-in provider instantiation.
    injected_client = _FakeCohereClient()
    injected_provider = CohereEmbeddingProvider(client=injected_client)
    injected_pc = _FakePineconeClient()
    injected_res = index_semantic_corpus(
        settings=_make_settings(dataset_dir=dataset_root, google_api_key=None, cohere_api_key=None),
        provider_name="cohere",
        embedding_provider=injected_provider,
        vector_store=PineconeVectorStore(
            settings=_make_settings(dataset_dir=dataset_root),
            client=injected_pc,  # type: ignore[arg-type]
        ),
        inter_batch_delay_seconds=0.0,
    )
    assert injected_res.upsert_result is not None
    assert injected_res.upsert_result.upserted_count == 6
    assert len(injected_client.calls) == 1


def test_provider_selection_validation_errors_and_offline_cohere_dry_run(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mwi_provider_errors")
    never_pc = _FakePineconeClient()
    never_store = PineconeVectorStore(
        settings=_make_settings(dataset_dir=dataset_root),
        client=never_pc,  # type: ignore[arg-type]
    )

    # Unsupported provider raises SemanticIndexingError before Pinecone calls.
    for bad_provider in ("openai", "", "   "):
        with pytest.raises(SemanticIndexingError, match="Unsupported embedding provider"):
            index_semantic_corpus(
                settings=_make_settings(dataset_dir=dataset_root),
                provider_name=bad_provider,
                vector_store=never_store,
            )
    assert never_pc.has_index_calls == []

    # Missing/blank COHERE_API_KEY fails before Pinecone calls.
    for missing_key in (None, "", "   "):
        with pytest.raises(SemanticIndexingError, match="COHERE_API_KEY"):
            index_semantic_corpus(
                settings=_make_settings(dataset_dir=dataset_root, cohere_api_key=missing_key),
                provider_name="cohere",
                vector_store=never_store,
            )
    assert never_pc.has_index_calls == []

    # Dry-run with provider_name="cohere" avoids key checks, providers, and Pinecone.
    def _forbid(*args, **kwargs):
        raise AssertionError("No providers or stores allowed in dry-run")

    monkeypatch.setattr(indexing, "GeminiEmbeddingProvider", _forbid)
    monkeypatch.setattr(indexing, "CohereEmbeddingProvider", _forbid)
    monkeypatch.setattr(indexing, "PineconeVectorStore", _forbid)

    dry_res = index_semantic_corpus(
        settings=_make_settings(
            dataset_dir=dataset_root,
            google_api_key=None,
            cohere_api_key=None,
            pinecone_api_key=None,
        ),
        provider_name="cohere",
        dry_run=True,
    )
    assert dry_res.dry_run is True
    assert dry_res.provider_name == "cohere"
    assert dry_res.chunk_count == 6


def test_cli_provider_default_explicit_cohere_and_report_output(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mwi_cli_provider")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)

    # Default --provider is gemini.
    assert ingest_semantic_corpus.main(["--dry-run", "--dataset-dir", str(dataset_root)]) == 0
    default_out = capsys.readouterr().out
    assert "Embedding provider: gemini" in default_out

    # Explicit --provider cohere works offline in dry-run and appears in report.
    assert (
        ingest_semantic_corpus.main(
            ["--dry-run", "--dataset-dir", str(dataset_root), "--provider", "cohere"]
        )
        == 0
    )
    cohere_out = capsys.readouterr().out
    assert "Embedding provider: cohere" in cohere_out

    # Forwards provider_name properly via CLI parser.
    seen_kwargs: dict[str, Any] = {}

    def _capture(**kwargs):
        seen_kwargs.update(kwargs)
        return SemanticIndexResult(
            dataset_dir=dataset_root,
            index_name="byte-semantic-evidence",
            namespace="mwi",
            dry_run=True,
            evidence_count=1,
            evidence_counts_by_source={"document": 1},
            chunk_count=1,
            chunk_counts_by_source={"document": 1},
            provider_name=kwargs["provider_name"],
        )

    monkeypatch.setattr(ingest_semantic_corpus, "index_semantic_corpus", _capture)
    assert ingest_semantic_corpus.main(["--dry-run"]) == 0
    assert seen_kwargs["provider_name"] == "gemini"
    assert ingest_semantic_corpus.main(["--dry-run", "--provider", "cohere"]) == 0
    assert seen_kwargs["provider_name"] == "cohere"

    # Invalid --provider fails argparse cleanly.
    with pytest.raises(SystemExit) as sys_exc:
        ingest_semantic_corpus.main(["--provider", "unknown"])
    assert sys_exc.value.code != 0
