from __future__ import annotations

import importlib
from typing import Any

import cohere
from fastapi.testclient import TestClient
import pytest

from app.api.routes.investigate import get_investigation_service
from app.generation import (
    AnswerGenerationError,
    AnswerStatus,
    ChatProviderError,
    CitedClaim,
    GeneratedAnswer,
)
from app.main import app
from app.retrieval import InvestigationError, InvestigationResult, SourceOutcome
from app.services import InvestigationService, InvestigationServiceResult
from app.vectorstore import pinecone_store


def _build_service_result(
    *,
    question: str = "Which creator received PAY-8801 despite PENDING KYC?",
    status: AnswerStatus = AnswerStatus.ANSWERED,
    answer: str = "Creator CR-208 received PAY-8801 while KYC remained PENDING [SQL: creators:CR-208].",
    supported_facts: list[CitedClaim] | None = None,
    inferences: list[CitedClaim] | None = None,
    conflicts_or_gaps: list[str] | None = None,
    citations: list[str] | None = None,
    route: str = "payout_kyc",
    selected_sources: tuple[str, ...] = ("sql", "semantic"),
    source_outcomes: tuple[SourceOutcome, ...] | None = None,
    source_errors: dict[str, str] | None = None,
) -> InvestigationServiceResult:
    facts = (
        supported_facts
        if supported_facts is not None
        else [
            CitedClaim(
                statement="Creator CR-208 had PENDING KYC when PAY-8801 was paid.",
                citations=["[SQL: creators:CR-208]", "[SQL: payouts:PAY-8801]"],
            )
        ]
    )
    infs = (
        inferences
        if inferences is not None
        else [
            CitedClaim(
                statement="The payout bypassed standard onboarding controls.",
                citations=["[DOC: Monetization_Policy.pdf#p2]"],
            )
        ]
    )
    used_citations = (
        citations
        if citations is not None
        else [
            "[SQL: creators:CR-208]",
            "[SQL: payouts:PAY-8801]",
            "[DOC: Monetization_Policy.pdf#p2]",
        ]
    )
    outcomes = (
        source_outcomes
        if source_outcomes is not None
        else (
            SourceOutcome(
                source="sql",
                operation="unverified_paid_payouts",
                ok=True,
                evidence_count=2,
            ),
            SourceOutcome(
                source="semantic",
                operation="semantic_search",
                ok=True,
                evidence_count=1,
            ),
        )
    )
    errors = dict(source_errors or {})

    return InvestigationServiceResult(
        question=question,
        answer=GeneratedAnswer(
            status=status,
            answer=answer,
            supported_facts=facts,
            inferences=infs,
            conflicts_or_gaps=list(conflicts_or_gaps or []),
            citations=used_citations,
        ),
        investigation=InvestigationResult(
            question=question,
            route=route,
            selected_sources=selected_sources,
            evidences=(),
            citations=tuple(used_citations),
            sql_results=(),
            semantic_results=(),
            log_results=(),
            source_outcomes=outcomes,
            source_errors=errors,
        ),
    )


class _FakeInvestigationService:
    def __init__(
        self,
        *,
        result: InvestigationServiceResult | None = None,
        exc: Exception | None = None,
    ) -> None:
        self._result = result
        self._exc = exc
        self.calls: list[dict[str, Any]] = []

    def investigate(
        self,
        question: str,
        *,
        semantic_top_k: int | None = None,
        limit: int | None = None,
    ) -> InvestigationServiceResult:
        self.calls.append(
            {
                "question": question,
                "semantic_top_k": semantic_top_k,
                "limit": limit,
            }
        )
        if self._exc is not None:
            raise self._exc
        if self._result is not None:
            return self._result
        return _build_service_result(question=question)


@pytest.fixture(autouse=True)
def _cleanup_dependency_overrides_and_cache():
    app.dependency_overrides.clear()
    get_investigation_service.cache_clear()
    yield
    app.dependency_overrides.clear()
    get_investigation_service.cache_clear()


def test_successful_investigate_request_and_citations() -> None:
    fake_service = _FakeInvestigationService()
    app.dependency_overrides[get_investigation_service] = lambda: fake_service

    client = TestClient(app)
    response = client.post(
        "/api/v1/investigate",
        json={
            "question": "  Which creator received PAY-8801 despite PENDING KYC?  ",
            "semantic_top_k": 8,
            "limit": 25,
        },
    )

    assert response.status_code == 200
    assert fake_service.calls == [
        {
            "question": "Which creator received PAY-8801 despite PENDING KYC?",
            "semantic_top_k": 8,
            "limit": 25,
        }
    ]
    payload = response.json()
    assert payload["question"] == "Which creator received PAY-8801 despite PENDING KYC?"
    assert payload["status"] == "answered"
    assert "[SQL: creators:CR-208]" in payload["answer"]
    assert payload["citations"] == [
        "[SQL: creators:CR-208]",
        "[SQL: payouts:PAY-8801]",
        "[DOC: Monetization_Policy.pdf#p2]",
    ]
    assert len(payload["supported_facts"]) == 1
    assert len(payload["inferences"]) == 1
    assert payload["conflicts_or_gaps"] == []
    assert payload["route"] == "payout_kyc"
    assert payload["selected_sources"] == ["sql", "semantic"]
    assert len(payload["source_outcomes"]) == 2
    assert payload["source_errors"] == {}


def test_missing_or_blank_question_returns_422() -> None:
    fake_service = _FakeInvestigationService()
    app.dependency_overrides[get_investigation_service] = lambda: fake_service
    client = TestClient(app)

    for bad_body in (
        {},
        {"question": ""},
        {"question": "   \n\t  "},
    ):
        response = client.post("/api/v1/investigate", json=bad_body)
        assert response.status_code == 422

    assert fake_service.calls == []


@pytest.mark.parametrize("bad_top_k", [0, 51, -1, True])
def test_invalid_semantic_top_k_returns_422(bad_top_k: Any) -> None:
    fake_service = _FakeInvestigationService()
    app.dependency_overrides[get_investigation_service] = lambda: fake_service
    client = TestClient(app)

    response = client.post(
        "/api/v1/investigate",
        json={"question": "Valid question?", "semantic_top_k": bad_top_k},
    )
    assert response.status_code == 422
    assert fake_service.calls == []


@pytest.mark.parametrize("bad_limit", [0, 101, -5, True])
def test_invalid_limit_returns_422(bad_limit: Any) -> None:
    fake_service = _FakeInvestigationService()
    app.dependency_overrides[get_investigation_service] = lambda: fake_service
    client = TestClient(app)

    response = client.post(
        "/api/v1/investigate",
        json={"question": "Valid question?", "limit": bad_limit},
    )
    assert response.status_code == 422
    assert fake_service.calls == []


def test_insufficient_evidence_response_preserved() -> None:
    insufficient = _build_service_result(
        question="Any activity for CR-999?",
        status=AnswerStatus.INSUFFICIENT_EVIDENCE,
        answer="Insufficient evidence: no matching records were retrieved to answer the question.",
        supported_facts=[],
        inferences=[],
        conflicts_or_gaps=["No evidence records were retrieved for this question."],
        citations=[],
    )
    app.dependency_overrides[get_investigation_service] = lambda: _FakeInvestigationService(
        result=insufficient
    )
    client = TestClient(app)

    response = client.post("/api/v1/investigate", json={"question": "Any activity for CR-999?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "insufficient_evidence"
    assert payload["citations"] == []
    assert payload["supported_facts"] == []
    assert payload["conflicts_or_gaps"] == ["No evidence records were retrieved for this question."]


def test_partial_source_failures_preserved_in_response() -> None:
    partial = _build_service_result(
        question="Which bucket was exposed?",
        status=AnswerStatus.PARTIAL,
        answer="Log audit confirms public-read ACL [LOG: cloud_acl_audit.json:7108].",
        supported_facts=[
            CitedClaim(
                statement="ACL changed to public-read.",
                citations=["[LOG: cloud_acl_audit.json:7108]"],
            )
        ],
        inferences=[],
        conflicts_or_gaps=["Source 'semantic' reported an error: Pinecone unavailable"],
        citations=["[LOG: cloud_acl_audit.json:7108]"],
        route="s3_exposure",
        selected_sources=("log", "semantic"),
        source_outcomes=(
            SourceOutcome(
                source="log",
                operation="public_bucket_exposure_summary",
                ok=True,
                evidence_count=1,
            ),
            SourceOutcome(
                source="semantic",
                operation="semantic_search",
                ok=False,
                evidence_count=0,
                error="Pinecone unavailable",
            ),
        ),
        source_errors={"semantic": "Pinecone unavailable"},
    )
    app.dependency_overrides[get_investigation_service] = lambda: _FakeInvestigationService(
        result=partial
    )
    client = TestClient(app)

    response = client.post("/api/v1/investigate", json={"question": "Which bucket was exposed?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "partial"
    assert payload["source_errors"] == {"semantic": "Semantic retrieval failed."}
    assert payload["source_outcomes"][0] == {
        "source": "log",
        "operation": "public_bucket_exposure_summary",
        "ok": True,
        "evidence_count": 1,
        "error": None,
    }
    assert payload["source_outcomes"][1] == {
        "source": "semantic",
        "operation": "semantic_search",
        "ok": False,
        "evidence_count": 0,
        "error": "Semantic retrieval failed.",
    }
    assert "Semantic retrieval failed." in payload["conflicts_or_gaps"]
    assert "Pinecone unavailable" not in response.text


@pytest.mark.parametrize(
    ("source_name", "expected_message"),
    [
        ("sql", "SQL retrieval failed."),
        ("semantic", "Semantic retrieval failed."),
        ("log", "Log retrieval failed."),
        ("custom_store", "Retrieval source failed."),
    ],
)
def test_source_errors_sanitized_without_leaking_secrets_or_paths(
    source_name: str,
    expected_message: str,
) -> None:
    secret_key = "pcsk_dummy_secret_key_12345"
    secret_path = "/Users/internal/secrets/mwi_enterprise.db"
    raw_internal_error = (
        f"SDK error api_key={secret_key} opening db_path={secret_path} table=payouts"
    )
    service_result = _build_service_result(
        question="Check creator status",
        status=AnswerStatus.PARTIAL,
        conflicts_or_gaps=[
            f"Source '{source_name}' reported an error: {raw_internal_error}",
            "Conflict: non-error gap remains intact.",
        ],
        source_outcomes=(
            SourceOutcome(
                source="sql" if source_name != "sql" else "log",
                operation="healthy_check",
                ok=True,
                evidence_count=3,
                error=None,
            ),
            SourceOutcome(
                source=source_name,
                operation="failing_op",
                ok=False,
                evidence_count=0,
                error=raw_internal_error,
            ),
        ),
        source_errors={source_name: raw_internal_error},
    )

    # Internal InvestigationServiceResult retains full error details.
    assert service_result.investigation.source_errors[source_name] == raw_internal_error
    assert service_result.investigation.source_outcomes[1].error == raw_internal_error

    app.dependency_overrides[get_investigation_service] = lambda: _FakeInvestigationService(
        result=service_result
    )
    client = TestClient(app)

    response = client.post("/api/v1/investigate", json={"question": "Check creator status"})
    assert response.status_code == 200

    # HTTP response replaces raw details everywhere while keeping healthy outcome counts unchanged.
    payload = response.json()
    assert payload["source_errors"] == {source_name: expected_message}
    assert payload["source_outcomes"][0]["ok"] is True
    assert payload["source_outcomes"][0]["evidence_count"] == 3
    assert payload["source_outcomes"][0]["error"] is None
    assert payload["source_outcomes"][1]["ok"] is False
    assert payload["source_outcomes"][1]["evidence_count"] == 0
    assert payload["source_outcomes"][1]["error"] == expected_message
    assert expected_message in payload["conflicts_or_gaps"]
    assert "Conflict: non-error gap remains intact." in payload["conflicts_or_gaps"]

    assert secret_key not in response.text
    assert secret_path not in response.text
    assert "SDK error" not in response.text
    assert "table=payouts" not in response.text


@pytest.mark.parametrize(
    ("exc_factory", "expected_status", "expected_detail"),
    [
        (
            lambda s: InvestigationError(f"internal sql detail secret={s}"),
            400,
            "Investigation request failed validation.",
        ),
        (
            lambda s: ChatProviderError(f"Cohere bearer={s}"),
            503,
            "Answer generation service is currently unavailable.",
        ),
        (
            lambda s: AnswerGenerationError(f"Raw SDK payload secret={s}"),
            503,
            "Answer generation service is currently unavailable.",
        ),
    ],
)
def test_domain_errors_are_sanitized_without_leaking_secrets(
    exc_factory: Any,
    expected_status: int,
    expected_detail: str,
) -> None:
    secret = "top-secret-api-key-999"
    app.dependency_overrides[get_investigation_service] = lambda: _FakeInvestigationService(
        exc=exc_factory(secret)
    )
    client = TestClient(app)

    response = client.post("/api/v1/investigate", json={"question": "Investigate CR-208"})
    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}
    assert secret not in response.text


def test_cached_service_dependency_and_no_live_init_on_app_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_live_sdk(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Cohere/Pinecone SDK must not initialize at app import or dependency creation.")

    monkeypatch.setattr(cohere, "ClientV2", _fail_live_sdk)
    monkeypatch.setattr(pinecone_store, "PineconeVectorStore", _fail_live_sdk)

    # Re-importing app.main (executing create_app()) must not initialize Cohere or Pinecone.
    import app.main as main_module

    importlib.reload(main_module)

    first = get_investigation_service()
    second = get_investigation_service()
    assert isinstance(first, InvestigationService)
    assert first is second


def test_csv_source_error_is_sanitized_cleanly() -> None:
    secret_path = "/Users/private/secret/gifting_events.csv failed"
    fake_service = _FakeInvestigationService(
        result=_build_service_result(
            question="Check gifting events",
            status=AnswerStatus.PARTIAL,
            conflicts_or_gaps=[f"Source 'csv' reported an error: {secret_path}"],
            selected_sources=("csv", "semantic"),
            source_outcomes=(
                SourceOutcome(source="csv", operation="gifting_events", ok=False, evidence_count=0, error=secret_path),
                SourceOutcome(source="semantic", operation="search", ok=True, evidence_count=1, error=None),
            ),
            source_errors={"csv": secret_path},
        )
    )
    app.dependency_overrides[get_investigation_service] = lambda: fake_service

    client = TestClient(app)
    res = client.post("/api/v1/investigate", json={"question": "Check gifting events"})
    assert res.status_code == 200
    body = res.json()
    assert body["source_errors"] == {"csv": "CSV retrieval failed."}
    assert body["source_outcomes"][0]["error"] == "CSV retrieval failed."
    assert body["conflicts_or_gaps"] == ["CSV retrieval failed."]
    assert secret_path not in res.text


def test_citation_details_populated_from_retrieved_evidences_without_fabricating_missing() -> None:
    from datetime import datetime, timezone
    from app.schemas.evidence import Evidence, SourceType

    ev_sql = Evidence(
        evidence_id="sql:creators:CR-208",
        source_type=SourceType.SQL,
        source_file="database/mwi_enterprise.db",
        source_record_id="CR-208",
        content="Creator CR-208 (AetherStream): kyc_status=PENDING.",
        timestamp_utc=None,
        citation="[SQL: creators:CR-208]",
    )
    ev_doc_1 = Evidence(
        evidence_id="doc:Monetization_Policy.pdf:p2:c0",
        source_type=SourceType.DOCUMENT,
        source_file="documents/Monetization_Policy.pdf",
        source_record_id="p2#c0",
        content="Section A: Verified KYC is mandatory.",
        timestamp_utc=datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc),
        citation="[DOC: Monetization_Policy.pdf#p2]",
    )
    ev_doc_2 = Evidence(
        evidence_id="doc:Monetization_Policy.pdf:p2:c1",
        source_type=SourceType.DOCUMENT,
        source_file="documents/Monetization_Policy.pdf",
        source_record_id="p2#c1",
        content="Section B: Exceptions require CFO sign-off.",
        timestamp_utc=datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc),
        citation="[DOC: Monetization_Policy.pdf#p2]",
    )
    ev_unused = Evidence(
        evidence_id="email:EM-0099:c0",
        source_type=SourceType.EMAIL,
        source_file="emails/emails.json",
        source_record_id="EM-0099",
        content="Unreferenced email.",
        citation="[EMAIL: EM-0099]",
    )

    service_res = _build_service_result()
    custom_res = InvestigationServiceResult(
        question=service_res.question,
        answer=service_res.answer,  # cites CR-208, PAY-8801 (no evidence!), Policy.pdf#p2
        investigation=InvestigationResult(
            question=service_res.question,
            route="payout_kyc",
            selected_sources=("sql", "semantic"),
            evidences=(ev_sql, ev_doc_1, ev_doc_2, ev_unused),
            citations=tuple(service_res.answer.citations),
            sql_results=(),
            semantic_results=(),
            log_results=(),
            source_outcomes=service_res.investigation.source_outcomes,
            source_errors={},
        ),
    )
    fake_service = _FakeInvestigationService(result=custom_res)
    app.dependency_overrides[get_investigation_service] = lambda: fake_service

    client = TestClient(app)
    res = client.post("/api/v1/investigate", json={"question": "Check CR-208"})
    assert res.status_code == 200
    details = res.json()["citation_details"]

    # Missing PAY-8801 evidence must not be fabricated; unused EM-0099 excluded.
    assert [d["citation"] for d in details] == ["[SQL: creators:CR-208]", "[DOC: Monetization_Policy.pdf#p2]"]
    assert details[0]["source_type"] == "sql"
    assert details[0]["source_file"] == "database/mwi_enterprise.db"
    assert details[0]["source_record_id"] == "CR-208"
    assert "AetherStream" in details[0]["content"]
    assert details[1]["timestamp_utc"] == "2026-07-01T00:00:00Z"
    assert "Section A:" in details[1]["content"] and "Section B:" in details[1]["content"]
