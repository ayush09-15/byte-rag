from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from cohere.core.api_error import ApiError
from pinecone import UnauthorizedError
from pydantic import SecretStr

from app.core.config import Settings
from app.embeddings import (
    COHERE_INPUT_TYPE_QUERY,
    DEFAULT_COHERE_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_DIMENSIONS,
    CohereEmbeddingProvider,
)
from app.retrieval import (
    DEFAULT_SEMANTIC_TOP_K,
    MAX_SEMANTIC_TOP_K,
    SemanticRetriever,
    SemanticSearchError,
    SemanticSearchHit,
    SemanticSearchResult,
)
from app.schemas.evidence import Evidence, SourceType
from app.vectorstore import (
    DEFAULT_VECTOR_DIMENSION,
    PineconeQueryMatch,
    PineconeVectorStore,
)


def _make_settings(
    *,
    cohere_key: str | None = "secret-cohere-key",
    pinecone_key: str | None = "secret-pinecone-key",
) -> Settings:
    return Settings(
        _env_file=None,
        cohere_api_key=SecretStr(cohere_key) if cohere_key is not None else None,
        pinecone_api_key=SecretStr(pinecone_key) if pinecone_key is not None else None,
        pinecone_index_name="byte-semantic-evidence",
        pinecone_namespace="mwi",
    )


def _query_vec(fill: float = 0.25, dim: int = DEFAULT_EMBEDDING_DIMENSIONS) -> list[float]:
    return [fill] * dim


class _FakeCohereClient:
    def __init__(self, *, vector: list[float] | None = None, exc: Exception | None = None) -> None:
        self._vector = vector if vector is not None else _query_vec()
        self._exc = exc
        self.calls: list[dict[str, Any]] = []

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
        return SimpleNamespace(embeddings=SimpleNamespace(float_=[self._vector]))


class _RecordingVectorStore:
    def __init__(
        self,
        *,
        matches: list[Any] | None = None,
        exc: Exception | None = None,
        dimension: int = DEFAULT_VECTOR_DIMENSION,
        index_name: str = "byte-semantic-evidence",
        namespace: str = "mwi",
    ) -> None:
        self.dimension = dimension
        self.index_name = index_name
        self.namespace = namespace
        self._matches = [] if matches is None else list(matches)
        self._exc = exc
        self.query_calls: list[dict[str, Any]] = []

    def query(
        self,
        vector: list[float],
        *,
        top_k: int,
        metadata_filter: dict[str, Any] | None = None,
        namespace: str | None = None,
        include_values: bool = False,
    ) -> list[Any]:
        self.query_calls.append(
            {
                "vector": list(vector),
                "top_k": top_k,
                "metadata_filter": metadata_filter,
                "namespace": namespace,
                "include_values": include_values,
            }
        )
        if self._exc is not None:
            raise self._exc
        return list(self._matches)


def _make_match(
    chunk_id: str,
    *,
    score: float = 0.9,
    source_type: str | None = "document",
    citation: str | None = "[DOC: Policy.pdf#p1]",
    source_file: str | None = "documents/Policy.pdf",
    content: str | None = "Escrow hold policy requires verified KYC.",
    parent_evidence_id: str | None = "doc:Policy.pdf:p1",
    chunk_index: int | None = 0,
    total_chunks: int | None = 2,
    extra_metadata: dict[str, Any] | None = None,
) -> PineconeQueryMatch:
    meta: dict[str, Any] = {
        "chunk_id": chunk_id,
        "parent_evidence_id": parent_evidence_id,
        "source_type": source_type,
        "source_file": source_file,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "content": content,
        "citation": citation,
    }
    if extra_metadata:
        meta.update(extra_metadata)
    return PineconeQueryMatch(
        chunk_id=chunk_id,
        score=score,
        citation=citation,
        parent_evidence_id=parent_evidence_id,
        source_type=source_type,
        source_file=source_file,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        content=content,
        metadata=meta,
    )


def test_default_initialization_wires_cohere_and_pinecone_with_dimension_guard(
    monkeypatch,
) -> None:
    cohere_client = _FakeCohereClient()
    monkeypatch.setattr(
        "app.embeddings.cohere.cohere.ClientV2",
        lambda *, api_key: cohere_client,
    )

    fake_pc_client = SimpleNamespace(
        has_index=lambda name: True,
        describe_index=lambda name: SimpleNamespace(
            name=name,
            host="https://byte-semantic-evidence.svc.pinecone.io",
            status=SimpleNamespace(ready=True, state="Ready"),
            schema=SimpleNamespace(
                fields={
                    "values": SimpleNamespace(
                        type="dense_vector",
                        dimension=1536,
                        metric="cosine",
                    )
                }
            ),
        ),
        index=lambda **kwargs: SimpleNamespace(
            query=lambda **q_kwargs: SimpleNamespace(matches=[])
        ),
    )
    monkeypatch.setattr(
        "app.vectorstore.pinecone_store.Pinecone",
        lambda *, api_key: fake_pc_client,
    )

    retriever = SemanticRetriever(settings=_make_settings())
    assert retriever.default_top_k == DEFAULT_SEMANTIC_TOP_K == 8
    assert isinstance(retriever.embedding_provider, CohereEmbeddingProvider)
    assert isinstance(retriever.vector_store, PineconeVectorStore)

    res = retriever.search("Why did CR-208 fail KYC?")
    assert isinstance(res, SemanticSearchResult)
    assert res.namespace == "mwi"
    assert res.top_k == 8
    assert len(cohere_client.calls) == 1
    assert cohere_client.calls[0]["model"] == DEFAULT_COHERE_EMBEDDING_MODEL
    assert cohere_client.calls[0]["input_type"] == COHERE_INPUT_TYPE_QUERY
    assert cohere_client.calls[0]["output_dimension"] == 1536

    # Mismatched provider/store dimensions fail cleanly before any search.
    bad_provider = SimpleNamespace(dimensions=768, embed_query=lambda q: [0.1] * 768)
    with pytest.raises(SemanticSearchError, match="dimension mismatch"):
        SemanticRetriever(
            settings=_make_settings(),
            embedding_provider=bad_provider,  # type: ignore[arg-type]
            vector_store=_RecordingVectorStore(),  # type: ignore[arg-type]
        )

    good_provider = CohereEmbeddingProvider(client=_FakeCohereClient())
    with pytest.raises(SemanticSearchError, match="dimension mismatch"):
        SemanticRetriever(
            settings=_make_settings(),
            embedding_provider=good_provider,
            vector_store=_RecordingVectorStore(dimension=1024),  # type: ignore[arg-type]
        )


def test_query_topk_namespace_and_source_type_validation() -> None:
    cohere_client = _FakeCohereClient()
    provider = CohereEmbeddingProvider(client=cohere_client)
    store = _RecordingVectorStore()

    for bad_default_top_k in (0, -1, MAX_SEMANTIC_TOP_K + 1, True, "5"):
        with pytest.raises(SemanticSearchError, match="default_top_k"):
            SemanticRetriever(
                settings=_make_settings(),
                embedding_provider=provider,
                vector_store=store,  # type: ignore[arg-type]
                default_top_k=bad_default_top_k,  # type: ignore[arg-type]
            )

    retriever = SemanticRetriever(
        settings=_make_settings(),
        embedding_provider=provider,
        vector_store=store,  # type: ignore[arg-type]
    )

    for bad_query in ("", "   ", "\n\t", None, 123):
        with pytest.raises(SemanticSearchError, match="query"):
            retriever.search(bad_query)  # type: ignore[arg-type]

    for bad_top_k in (0, -3, MAX_SEMANTIC_TOP_K + 1, True, "8"):
        with pytest.raises(SemanticSearchError, match="top_k"):
            retriever.search("valid query", top_k=bad_top_k)  # type: ignore[arg-type]

    with pytest.raises(SemanticSearchError, match="namespace"):
        retriever.search("valid query", namespace="   ")

    for non_semantic in (SourceType.SQL, SourceType.CSV, SourceType.LOG, "sql", "csv", "log"):
        with pytest.raises(SemanticSearchError, match="not embedded in Pinecone"):
            retriever.search("valid query", source_types=[non_semantic])

    for bad_source_types in ([], "document", ["unknown"], [123]):
        with pytest.raises(SemanticSearchError):
            retriever.search("valid query", source_types=bad_source_types)  # type: ignore[arg-type]

    assert cohere_client.calls == []
    assert store.query_calls == []


def test_source_type_filters_single_eq_and_multi_in_plus_topk_boundaries() -> None:
    cohere_client = _FakeCohereClient(vector=_query_vec(0.4))
    provider = CohereEmbeddingProvider(client=cohere_client)
    store = _RecordingVectorStore(matches=[])
    retriever = SemanticRetriever(
        settings=_make_settings(),
        embedding_provider=provider,
        vector_store=store,  # type: ignore[arg-type]
    )

    # Single source type uses $eq (and deduplicates repeated entries).
    res_single = retriever.search(
        "creator payout approval",
        top_k=1,
        source_types=[SourceType.EMAIL, "email"],
        namespace="custom-ns",
    )
    assert res_single.top_k == 1
    assert res_single.namespace == "custom-ns"
    assert res_single.source_types == (SourceType.EMAIL,)
    assert store.query_calls[0]["metadata_filter"] == {"source_type": {"$eq": "email"}}
    assert store.query_calls[0]["include_values"] is False
    assert store.query_calls[0]["namespace"] == "custom-ns"

    # Multiple source types use $in with max boundary top_k=50.
    res_multi = retriever.search(
        "kyc bypass alert",
        top_k=MAX_SEMANTIC_TOP_K,
        source_types=[SourceType.DOCUMENT, "slack", SourceType.EMAIL_ATTACHMENT],
    )
    assert res_multi.top_k == 50
    assert res_multi.source_types == (
        SourceType.DOCUMENT,
        SourceType.SLACK,
        SourceType.EMAIL_ATTACHMENT,
    )
    assert store.query_calls[1]["metadata_filter"] == {
        "source_type": {"$in": ["document", "slack", "email_attachment"]}
    }


def test_evidence_conversion_ranking_dedup_normalization_and_slack_metadata() -> None:
    # Matches share same parent_evidence_id across :c0 and :c1, include a duplicate chunk_id,
    # include blank optional metadata, and preserve Slack flattened author keys.
    matches = [
        _make_match(
            "slack:SL-0042:c0",
            score=0.95,
            source_type="slack",
            citation="[SLACK: SL-0042]",
            source_file="slack/messages.json",
            content="Please fast-track CR-208 payout approval before KYC closes.",
            parent_evidence_id="slack:SL-0042",
            chunk_index=0,
            total_chunks=1,
            extra_metadata={
                "source_record_id": "SL-0042",
                "timestamp_utc": "2026-10-04T18:10:00Z",
                "channel_name": "#finance-ops",
                "author_name": "Priya Sharma",
                "author_display_name": "priya.s",
                "author_role": "Finance Operations Lead",
                "author_department": "Finance",
                "author_email": "priya.sharma@mwi.in",
            },
        ),
        _make_match(
            "doc:Policy.pdf:p4:c0",
            score=0.88,
            source_type="document",
            citation="[DOC: Policy.pdf#p4]",
            source_file="documents/Policy.pdf",
            content="Payouts above INR 100,000 require VERIFIED KYC.",
            parent_evidence_id="doc:Policy.pdf:p4",
            chunk_index=0,
            total_chunks=2,
            extra_metadata={
                "source_record_id": "   ",
                "timestamp_utc": "  ",
            },
        ),
        _make_match(
            "doc:Policy.pdf:p4:c1",
            score=0.82,
            source_type="document",
            citation="[DOC: Policy.pdf#p4]",
            source_file="documents/Policy.pdf",
            content="Exceptions cannot override incomplete KYC verification.",
            parent_evidence_id="doc:Policy.pdf:p4",
            chunk_index=1,
            total_chunks=2,
        ),
        # Duplicate chunk_id with lower score must be ignored.
        _make_match(
            "doc:Policy.pdf:p4:c0",
            score=0.50,
            source_type="document",
            citation="[DOC: Policy.pdf#p4]",
            source_file="documents/Policy.pdf",
            content="Duplicate lower-ranked copy.",
            parent_evidence_id="doc:Policy.pdf:p4",
            chunk_index=0,
            total_chunks=2,
        ),
    ]

    retriever = SemanticRetriever(
        settings=_make_settings(),
        embedding_provider=CohereEmbeddingProvider(client=_FakeCohereClient()),
        vector_store=_RecordingVectorStore(matches=matches),  # type: ignore[arg-type]
    )

    result = retriever.search("Who bypassed KYC for CR-208?")
    assert [hit.chunk_id for hit in result.hits] == [
        "slack:SL-0042:c0",
        "doc:Policy.pdf:p4:c0",
        "doc:Policy.pdf:p4:c1",
    ]
    assert [hit.score for hit in result.hits] == [0.95, 0.88, 0.82]
    assert [ev.evidence_id for ev in result.evidences] == [
        "slack:SL-0042:c0",
        "doc:Policy.pdf:p4:c0",
        "doc:Policy.pdf:p4:c1",
    ]

    slack_hit = result.hits[0]
    assert isinstance(slack_hit, SemanticSearchHit)
    assert isinstance(slack_hit.evidence, Evidence)
    assert slack_hit.citation == "[SLACK: SL-0042]"
    assert slack_hit.evidence.citation == "[SLACK: SL-0042]"
    assert slack_hit.evidence.source_type == SourceType.SLACK
    assert slack_hit.evidence.source_record_id == "SL-0042"
    assert slack_hit.evidence.timestamp_utc == datetime(2026, 10, 4, 18, 10, tzinfo=timezone.utc)
    assert slack_hit.evidence.metadata["parent_evidence_id"] == "slack:SL-0042"
    assert slack_hit.evidence.metadata["author_name"] == "Priya Sharma"
    assert slack_hit.evidence.metadata["author_role"] == "Finance Operations Lead"
    assert "score" not in slack_hit.evidence.metadata

    # Multi-chunk document hits from the same parent_evidence_id stay distinct and normalize blanks.
    doc_ev_0 = result.evidences[1]
    doc_ev_1 = result.evidences[2]
    assert doc_ev_0.evidence_id == "doc:Policy.pdf:p4:c0"
    assert doc_ev_1.evidence_id == "doc:Policy.pdf:p4:c1"
    assert doc_ev_0.metadata["parent_evidence_id"] == "doc:Policy.pdf:p4"
    assert doc_ev_0.source_record_id is None
    assert doc_ev_0.timestamp_utc is None


@pytest.mark.parametrize(
    "bad_match",
    [
        _make_match("bad-1", citation=None),
        _make_match("bad-2", source_file="   "),
        _make_match("bad-3", content=None),
        _make_match("bad-4", source_type=None),
        _make_match("bad-5", source_type="sql"),
        _make_match("bad-6", score=float("nan")),
        _make_match("bad-7", extra_metadata={"timestamp_utc": "not-a-timestamp"}),
        _make_match("bad-8", extra_metadata={"source_record_id": 12345}),
    ],
)
def test_malformed_pinecone_matches_raise_semantic_search_error(bad_match: PineconeQueryMatch) -> None:
    retriever = SemanticRetriever(
        settings=_make_settings(),
        embedding_provider=CohereEmbeddingProvider(client=_FakeCohereClient()),
        vector_store=_RecordingVectorStore(matches=[bad_match]),  # type: ignore[arg-type]
    )

    with pytest.raises(SemanticSearchError):
        retriever.search("check malformed match")


def test_provider_and_vector_store_errors_are_sanitized(monkeypatch) -> None:
    # 1. Cohere error does not expose API keys, headers, or body.
    cohere_err = ApiError(
        status_code=401,
        body={"message": "raw-cohere-body-secret"},
        headers={"Authorization": "Bearer secret-cohere-token"},
    )
    bad_cohere_retriever = SemanticRetriever(
        settings=_make_settings(),
        embedding_provider=CohereEmbeddingProvider(client=_FakeCohereClient(exc=cohere_err)),
        vector_store=_RecordingVectorStore(),  # type: ignore[arg-type]
    )
    with pytest.raises(SemanticSearchError) as c_exc:
        bad_cohere_retriever.search("trigger auth error")
    assert "raw-cohere-body-secret" not in str(c_exc.value)
    assert "secret-cohere-token" not in str(c_exc.value)

    # 2. Pinecone error does not expose API keys or headers.
    pc_err = UnauthorizedError(
        message="bad pinecone key raw-pinecone-secret",
        status_code=401,
        body={"error": "raw-pinecone-secret"},
        headers={"Api-Key": "raw-pinecone-secret"},
    )
    fake_pc_client = SimpleNamespace(
        has_index=lambda name: True,
        describe_index=lambda name: SimpleNamespace(
            name=name,
            host="https://byte-semantic-evidence.svc.pinecone.io",
            status=SimpleNamespace(ready=True, state="Ready"),
            schema=SimpleNamespace(
                fields={
                    "values": SimpleNamespace(
                        type="dense_vector",
                        dimension=1536,
                        metric="cosine",
                    )
                }
            ),
        ),
        index=lambda **kwargs: SimpleNamespace(
            query=lambda **q_kwargs: (_ for _ in ()).throw(pc_err)
        ),
    )
    real_wrapped_store = PineconeVectorStore(
        settings=_make_settings(pinecone_key="raw-pinecone-secret"),
        client=fake_pc_client,  # type: ignore[arg-type]
    )
    bad_pc_retriever = SemanticRetriever(
        settings=_make_settings(),
        embedding_provider=CohereEmbeddingProvider(client=_FakeCohereClient()),
        vector_store=real_wrapped_store,
    )
    with pytest.raises(SemanticSearchError) as p_exc:
        bad_pc_retriever.search("trigger pinecone error")
    assert "UnauthorizedError" in str(p_exc.value)
    assert "raw-pinecone-secret" not in str(p_exc.value)

    # 3. Unexpected exception does not leak arbitrary message details.
    broken_retriever = SemanticRetriever(
        settings=_make_settings(),
        embedding_provider=CohereEmbeddingProvider(client=_FakeCohereClient()),
        vector_store=_RecordingVectorStore(
            exc=RuntimeError("https://api.example.invalid?api_key=leak-xyz")
        ),  # type: ignore[arg-type]
    )
    with pytest.raises(SemanticSearchError) as u_exc:
        broken_retriever.search("trigger runtime error")
    assert "RuntimeError" in str(u_exc.value)
    assert "leak-xyz" not in str(u_exc.value)


def test_embed_query_and_search_with_vector_validation_and_source_type_restrictions() -> None:
    cohere_client = _FakeCohereClient(vector=_query_vec(0.6))
    provider = CohereEmbeddingProvider(client=cohere_client)
    store = _RecordingVectorStore(
        matches=[
            _make_match(
                "doc:Monetization_Policy.pdf:p2:c0",
                score=0.91,
                source_type="document",
                citation="[DOC: Monetization_Policy.pdf#p2]",
                content="Payouts require verified KYC.",
            )
        ]
    )
    retriever = SemanticRetriever(
        settings=_make_settings(),
        embedding_provider=provider,
        vector_store=store,  # type: ignore[arg-type]
    )

    # embed_query returns validated 1536 floats with 1 Cohere API call.
    vec = retriever.embed_query("  Why did CR-208 get paid?  ")
    assert len(vec) == DEFAULT_EMBEDDING_DIMENSIONS
    assert all(isinstance(v, float) for v in vec)
    assert len(cohere_client.calls) == 1
    assert cohere_client.calls[0]["texts"] == ["Why did CR-208 get paid?"]

    # search_with_vector queries Pinecone directly without additional Cohere embed calls.
    res = retriever.search_with_vector(
        "Why did CR-208 get paid?",
        vec,
        top_k=3,
        source_types=[SourceType.DOCUMENT],
        namespace="mwi",
    )
    assert len(cohere_client.calls) == 1
    assert len(store.query_calls) == 1
    assert store.query_calls[0]["top_k"] == 3
    assert store.query_calls[0]["metadata_filter"] == {"source_type": {"$eq": "document"}}
    assert [ev.citation for ev in res.evidences] == ["[DOC: Monetization_Policy.pdf#p2]"]

    # Validates non-semantic source types, blank query, top_k, namespace, and vector dim/finiteness.
    for bad_source_type in (SourceType.SQL, SourceType.CSV, SourceType.LOG, "sql", "csv", "log"):
        with pytest.raises(SemanticSearchError, match="not embedded in Pinecone"):
            retriever.search_with_vector("valid query", vec, source_types=[bad_source_type])

    for bad_query in ("", "   ", None, 123):
        with pytest.raises(SemanticSearchError, match="query"):
            retriever.search_with_vector(bad_query, vec)  # type: ignore[arg-type]
        with pytest.raises(SemanticSearchError, match="query"):
            retriever.embed_query(bad_query)  # type: ignore[arg-type]

    for bad_top_k in (0, -1, MAX_SEMANTIC_TOP_K + 1, True):
        with pytest.raises(SemanticSearchError, match="top_k"):
            retriever.search_with_vector("valid query", vec, top_k=bad_top_k)

    with pytest.raises(SemanticSearchError, match="namespace"):
        retriever.search_with_vector("valid query", vec, namespace="   ")

    for bad_vec in (
        "not-a-vector",
        [0.1] * 10,
        [0.1] * (DEFAULT_EMBEDDING_DIMENSIONS + 1),
        [float("nan")] + [0.1] * (DEFAULT_EMBEDDING_DIMENSIONS - 1),
        [float("inf")] + [0.1] * (DEFAULT_EMBEDDING_DIMENSIONS - 1),
        [True] + [0.1] * (DEFAULT_EMBEDDING_DIMENSIONS - 1),
    ):
        with pytest.raises(SemanticSearchError):
            retriever.search_with_vector("valid query", bad_vec)  # type: ignore[arg-type]

    # Invalid vectors never reached Pinecone.
    assert len(store.query_calls) == 1
