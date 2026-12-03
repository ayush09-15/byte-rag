from __future__ import annotations

import json
from typing import Any

import cohere
from pydantic import SecretStr
import pytest

from app.core.config import Settings
from app.generation import (
    AnswerGenerationError,
    AnswerGenerator,
    AnswerStatus,
    ChatProvider,
    ChatProviderError,
    GeneratedAnswer,
)
from app.retrieval import (
    InvestigationError,
    InvestigationResult,
    SemanticSearchHit,
    SemanticSearchResult,
    SourceOutcome,
    SQLQueryResult,
)
from app.schemas.evidence import Evidence, SourceType
from app.services import InvestigationService, InvestigationServiceResult
from app.services import investigation_service as service_module
from app.vectorstore import pinecone_store


def _make_evidence(
    evidence_id: str,
    source_type: SourceType,
    citation: str,
    content: str,
    source_file: str,
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        source_type=source_type,
        source_file=source_file,
        content=content,
        citation=citation,
    )


def _sample_investigation(
    *,
    question: str = "Which creator received PAY-8801 despite PENDING KYC?",
    evidences: tuple[Evidence, ...] | None = None,
    source_errors: dict[str, str] | None = None,
) -> InvestigationResult:
    if evidences is None:
        ev1 = _make_evidence(
            "sql:creators:CR-208",
            SourceType.SQL,
            "[SQL: creators:CR-208]",
            "Creator CR-208: kyc_status=PENDING.",
            "database/mwi_enterprise.db",
        )
        ev2 = _make_evidence(
            "email:EM-0412:c0",
            SourceType.EMAIL,
            "[EMAIL: EM-0412]",
            "Priya Sharma requested exception payout PAY-8801.",
            "emails/emails.json",
        )
        ev_tuple = (ev1, ev2)
    else:
        ev_tuple = evidences

    sql_res = SQLQueryResult(
        query_name="unverified_paid_payouts",
        rows=({"creator_id": "CR-208"},) if ev_tuple else (),
        evidences=tuple(ev for ev in ev_tuple if ev.source_type == SourceType.SQL),
    )
    sem_res = SemanticSearchResult(
        query=question,
        index_name="byte-semantic-evidence",
        namespace="mwi",
        top_k=3,
        source_types=(SourceType.EMAIL,),
        hits=tuple(
            SemanticSearchHit(
                chunk_id="email:EM-0412:c0",
                evidence=ev,
                score=0.91,
                citation=ev.citation,
                source_type=ev.source_type,
                chunk_index=0,
                total_chunks=1,
                metadata=ev.metadata,
            )
            for ev in ev_tuple
            if ev.source_type == SourceType.EMAIL
        ),
        evidences=tuple(ev for ev in ev_tuple if ev.source_type != SourceType.SQL),
    )

    errors = dict(source_errors or {})
    outcomes = (
        SourceOutcome(
            source="sql",
            operation="unverified_paid_payouts",
            ok="sql" not in errors,
            evidence_count=len(sql_res.evidences),
            error=errors.get("sql"),
        ),
        SourceOutcome(
            source="semantic",
            operation="semantic_search",
            ok="semantic" not in errors,
            evidence_count=len(sem_res.evidences),
            error=errors.get("semantic"),
        ),
    )
    return InvestigationResult(
        question=question,
        route="payout_kyc",
        selected_sources=("sql", "semantic"),
        evidences=ev_tuple,
        citations=tuple(ev.citation for ev in ev_tuple),
        sql_results=(sql_res,),
        semantic_results=(sem_res,),
        log_results=(),
        source_outcomes=outcomes,
        source_errors=errors,
    )


class _FakeOrchestrator:
    def __init__(
        self,
        *,
        result: object | None = None,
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
    ) -> object:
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
        return _sample_investigation(question=question)


class _FakeChatProvider:
    def __init__(
        self,
        *,
        response: str | None = None,
        exc: Exception | None = None,
    ) -> None:
        self._response = response
        self._exc = exc
        self.calls: list[dict[str, Any]] = []

    def generate_text(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        json_mode: bool = True,
    ) -> str:
        self.calls.append(
            {
                "system_instruction": system_instruction,
                "user_prompt": user_prompt,
                "json_mode": json_mode,
            }
        )
        if self._exc is not None:
            raise self._exc
        return self._response or ""


def _valid_answer_json() -> str:
    return json.dumps(
        {
            "status": "answered",
            "answer": "Creator CR-208 has PENDING KYC [SQL: creators:CR-208] and an exception email [EMAIL: EM-0412].",
            "supported_facts": [
                {
                    "statement": "Creator CR-208 has kyc_status=PENDING.",
                    "citations": ["[SQL: creators:CR-208]"],
                },
                {
                    "statement": "Priya Sharma requested exception payout PAY-8801.",
                    "citations": ["[EMAIL: EM-0412]"],
                },
            ],
            "inferences": [],
            "conflicts_or_gaps": [],
        }
    )


def test_successful_investigation_and_metadata_citation_preservation() -> None:
    inv_result = _sample_investigation()
    orchestrator = _FakeOrchestrator(result=inv_result)
    chat_provider = _FakeChatProvider(response=_valid_answer_json())

    service = InvestigationService(
        orchestrator=orchestrator,  # type: ignore[arg-type]
        chat_provider=chat_provider,
    )
    res = service.investigate(inv_result.question, semantic_top_k=5, limit=15)

    assert isinstance(res, InvestigationServiceResult)
    assert res.question == inv_result.question
    assert res.investigation is inv_result
    assert res.investigation.route == "payout_kyc"
    assert res.investigation.selected_sources == ("sql", "semantic")
    assert res.investigation.citations == ("[SQL: creators:CR-208]", "[EMAIL: EM-0412]")
    assert len(res.investigation.sql_results) == 1
    assert len(res.investigation.semantic_results) == 1
    assert res.investigation.log_results == ()
    assert len(res.investigation.source_outcomes) == 2
    assert res.investigation.source_errors == {}

    assert isinstance(res.answer, GeneratedAnswer)
    assert res.answer.status == AnswerStatus.ANSWERED
    assert res.answer.citations == ["[SQL: creators:CR-208]", "[EMAIL: EM-0412]"]
    assert len(res.answer.supported_facts) == 2
    assert orchestrator.calls == [
        {"question": inv_result.question, "semantic_top_k": 5, "limit": 15}
    ]
    assert len(chat_provider.calls) == 1


def test_empty_evidence_returns_insufficient_evidence_and_skips_chat_provider() -> None:
    empty_inv = _sample_investigation(
        question="Any activity for CR-999?",
        evidences=(),
        source_errors={"log": "Logs directory missing"},
    )
    orchestrator = _FakeOrchestrator(result=empty_inv)
    chat_provider = _FakeChatProvider(response=_valid_answer_json())
    service = InvestigationService(
        orchestrator=orchestrator,  # type: ignore[arg-type]
        chat_provider=chat_provider,
    )

    res = service.investigate("Any activity for CR-999?")

    assert res.answer.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert res.answer.citations == []
    assert chat_provider.calls == []
    assert res.investigation.source_errors == {"log": "Logs directory missing"}
    assert any("Source 'log' reported an error" in g for g in res.answer.conflicts_or_gaps)


def test_partial_source_failures_yield_partial_answer_and_preserve_errors() -> None:
    sql_only_ev = _make_evidence(
        "sql:creators:CR-208",
        SourceType.SQL,
        "[SQL: creators:CR-208]",
        "Creator CR-208: kyc_status=PENDING.",
        "database/mwi_enterprise.db",
    )
    partial_inv = _sample_investigation(
        evidences=(sql_only_ev,),
        source_errors={"semantic": "Pinecone unavailable"},
    )
    chat_provider = _FakeChatProvider(
        response=json.dumps(
            {
                "status": "answered",
                "answer": "SQL shows CR-208 is PENDING KYC [SQL: creators:CR-208].",
                "supported_facts": [
                    {
                        "statement": "Creator CR-208 is PENDING KYC.",
                        "citations": ["[SQL: creators:CR-208]"],
                    }
                ],
                "inferences": [],
                "conflicts_or_gaps": [],
            }
        )
    )
    service = InvestigationService(
        orchestrator=_FakeOrchestrator(result=partial_inv),  # type: ignore[arg-type]
        chat_provider=chat_provider,
    )

    res = service.investigate(partial_inv.question)

    assert res.answer.status == AnswerStatus.PARTIAL
    assert res.answer.citations == ["[SQL: creators:CR-208]"]
    assert res.investigation.source_errors == {"semantic": "Pinecone unavailable"}
    assert any(
        not outcome.ok and outcome.source == "semantic"
        for outcome in res.investigation.source_outcomes
    )
    assert any("Pinecone unavailable" in gap for gap in res.answer.conflicts_or_gaps)


def test_errors_from_answer_generation_orchestrator_and_provider_propagate_safely() -> None:
    secret = "secret-provider-key-xyz"

    # ChatProvider failure wrapped cleanly as AnswerGenerationError without leaking secrets.
    service_bad_chat = InvestigationService(
        orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
        chat_provider=_FakeChatProvider(exc=ChatProviderError(f"auth failed key={secret}")),
    )
    with pytest.raises(AnswerGenerationError) as chat_exc:
        service_bad_chat.investigate("Check CR-208")
    assert secret not in str(chat_exc.value)

    # Malformed model JSON raises AnswerGenerationError.
    service_bad_json = InvestigationService(
        orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
        chat_provider=_FakeChatProvider(response="not valid json"),
    )
    with pytest.raises(AnswerGenerationError):
        service_bad_json.investigate("Check CR-208")

    # Orchestrator InvestigationError propagates cleanly.
    service_bad_orch = InvestigationService(
        orchestrator=_FakeOrchestrator(exc=InvestigationError("Orchestration validation failed.")),  # type: ignore[arg-type]
        chat_provider=_FakeChatProvider(response=_valid_answer_json()),
    )
    with pytest.raises(InvestigationError, match="Orchestration validation failed"):
        service_bad_orch.investigate("Check CR-208")


def test_injected_orchestrator_and_chat_provider_reused_across_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_providers = 0

    def _fail_create_chat_provider(*args: Any, **kwargs: Any) -> ChatProvider:
        nonlocal created_providers
        created_providers += 1
        raise AssertionError("create_chat_provider should not be called when ChatProvider is injected.")

    monkeypatch.setattr(service_module, "create_chat_provider", _fail_create_chat_provider)

    orchestrator = _FakeOrchestrator()
    chat_provider = _FakeChatProvider(response=_valid_answer_json())
    service = InvestigationService(
        orchestrator=orchestrator,  # type: ignore[arg-type]
        chat_provider=chat_provider,
    )

    first = service.investigate("Question one?")
    second = service.investigate("Question two?")

    assert len(orchestrator.calls) == 2
    assert len(chat_provider.calls) == 2
    assert created_providers == 0
    assert service._get_answer_generator() is service._get_answer_generator()
    assert first.answer.citations == second.answer.citations


def test_injected_answer_generator_skips_creating_chat_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_create_chat_provider(*args: Any, **kwargs: Any) -> ChatProvider:
        raise AssertionError("create_chat_provider must not be called when AnswerGenerator is injected.")

    monkeypatch.setattr(service_module, "create_chat_provider", _fail_create_chat_provider)

    fake_provider = _FakeChatProvider(response=_valid_answer_json())
    generator = AnswerGenerator(fake_provider)
    orchestrator = _FakeOrchestrator()
    service = InvestigationService(
        orchestrator=orchestrator,  # type: ignore[arg-type]
        answer_generator=generator,
    )

    res = service.investigate("Question with injected generator?")

    assert res.answer.status == AnswerStatus.ANSWERED
    assert len(fake_provider.calls) == 1


def test_default_dependencies_initialized_lazily_and_reused_without_live_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings_calls = 0
    orch_init_calls = 0
    provider_init_calls = 0
    client_init_calls = 0

    fake_settings = Settings(
        _env_file=None,
        chat_provider="cohere",
        cohere_api_key=SecretStr("offline-dummy-key"),
    )

    def _fake_get_settings() -> Settings:
        nonlocal settings_calls
        settings_calls += 1
        return fake_settings

    class _RecordingOrchestrator:
        def __init__(self, *, settings: Settings) -> None:
            nonlocal orch_init_calls
            orch_init_calls += 1
            self.settings = settings
            self.invocations = 0

        def investigate(
            self,
            question: str,
            *,
            semantic_top_k: int | None = None,
            limit: int | None = None,
        ) -> InvestigationResult:
            self.invocations += 1
            return _sample_investigation(question=question)

    fake_provider = _FakeChatProvider(response=_valid_answer_json())

    def _fake_create_chat_provider(settings: Settings | None = None) -> ChatProvider:
        nonlocal provider_init_calls
        provider_init_calls += 1
        assert settings is fake_settings
        return fake_provider

    def _fail_live_init(*args: Any, **kwargs: Any) -> Any:
        nonlocal client_init_calls
        client_init_calls += 1
        raise AssertionError("Cohere ClientV2 / Pinecone must not initialize during construction.")

    monkeypatch.setattr(service_module, "get_settings", _fake_get_settings)
    monkeypatch.setattr(service_module, "InvestigationOrchestrator", _RecordingOrchestrator)
    monkeypatch.setattr(service_module, "create_chat_provider", _fake_create_chat_provider)
    monkeypatch.setattr(cohere, "ClientV2", _fail_live_init)
    monkeypatch.setattr(pinecone_store, "PineconeVectorStore", _fail_live_init)

    service = InvestigationService()
    assert settings_calls == 0
    assert orch_init_calls == 0
    assert provider_init_calls == 0
    assert client_init_calls == 0

    res1 = service.investigate("First lazy question?")
    res2 = service.investigate("Second lazy question?")

    assert settings_calls == 1
    assert orch_init_calls == 1
    assert provider_init_calls == 1
    assert client_init_calls == 0
    assert len(fake_provider.calls) == 2
    assert res1.answer.status == AnswerStatus.ANSWERED
    assert res2.answer.status == AnswerStatus.ANSWERED


def test_invalid_inputs_and_dependency_combinations_rejected() -> None:
    with pytest.raises(InvestigationError, match="Settings"):
        InvestigationService(settings="invalid")  # type: ignore[arg-type]
    with pytest.raises(InvestigationError, match="investigate"):
        InvestigationService(orchestrator=object())  # type: ignore[arg-type]
    with pytest.raises(ChatProviderError, match="generate_text"):
        InvestigationService(chat_provider=object())  # type: ignore[arg-type]
    with pytest.raises(AnswerGenerationError, match="generate_from_investigation"):
        InvestigationService(answer_generator=object())  # type: ignore[arg-type]

    # Conflicting chat_provider and answer_generator rejected clearly.
    cp1 = _FakeChatProvider(response=_valid_answer_json())
    cp2 = _FakeChatProvider(response=_valid_answer_json())
    gen2 = AnswerGenerator(cp2)
    with pytest.raises(AnswerGenerationError, match="conflicting"):
        InvestigationService(chat_provider=cp1, answer_generator=gen2)

    # Identical chat_provider + AnswerGenerator wrapping it is accepted cleanly.
    coherent = InvestigationService(
        orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
        chat_provider=cp2,
        answer_generator=gen2,
    )
    assert coherent._get_answer_generator() is gen2

    # Invalid questions rejected before orchestrator call.
    orchestrator = _FakeOrchestrator()
    service = InvestigationService(
        orchestrator=orchestrator,  # type: ignore[arg-type]
        chat_provider=cp1,
    )
    for bad_q in ("", "   ", "\n\t", None, 42):
        with pytest.raises(InvestigationError, match="question"):
            service.investigate(bad_q)  # type: ignore[arg-type]
    assert orchestrator.calls == []

    # Non-InvestigationResult return from orchestrator raises clear InvestigationError.
    bad_orch = _FakeOrchestrator(result={"not": "InvestigationResult"})
    bad_service = InvestigationService(
        orchestrator=bad_orch,  # type: ignore[arg-type]
        chat_provider=cp1,
    )
    with pytest.raises(InvestigationError, match="InvestigationResult"):
        bad_service.investigate("Valid question")


def test_provider_aware_max_evidences_budget_prevents_gemini_truncation() -> None:
    many_evidences = tuple(
        _make_evidence(
            f"log:cloud_acl_audit.json:{7000 + idx}",
            SourceType.LOG,
            f"[LOG: cloud_acl_audit.json:{7000 + idx}]",
            f"Audit event {idx} on s3://mwi-staging-webrtc-sdk-01.",
            "logs/cloud_acl_audit.json",
        )
        for idx in range(60)
    )
    investigation = _sample_investigation(
        question="Which bucket was exposed?",
        evidences=many_evidences,
    )
    grounded_json = json.dumps(
        {
            "status": "answered",
            "answer": "Bucket s3://mwi-staging-webrtc-sdk-01 was exposed [LOG: cloud_acl_audit.json:7000].",
            "supported_facts": [
                {
                    "statement": "Bucket s3://mwi-staging-webrtc-sdk-01 was exposed.",
                    "citations": ["[LOG: cloud_acl_audit.json:7000]"],
                }
            ],
            "inferences": [],
            "conflicts_or_gaps": [],
        }
    )

    gemini_provider = _FakeChatProvider(response=grounded_json)
    gemini_service = InvestigationService(
        settings=Settings(_env_file=None, chat_provider="gemini"),
        orchestrator=_FakeOrchestrator(result=investigation),  # type: ignore[arg-type]
        chat_provider=gemini_provider,
    )
    gemini_result = gemini_service.investigate("Which bucket was exposed?")
    assert gemini_service._get_answer_generator().max_evidences == 160
    assert gemini_result.answer.status == AnswerStatus.ANSWERED
    assert gemini_result.answer.conflicts_or_gaps == []

    cohere_provider = _FakeChatProvider(response=grounded_json)
    cohere_service = InvestigationService(
        settings=Settings(_env_file=None, chat_provider="cohere"),
        orchestrator=_FakeOrchestrator(result=investigation),  # type: ignore[arg-type]
        chat_provider=cohere_provider,
    )
    cohere_result = cohere_service.investigate("Which bucket was exposed?")
    assert cohere_service._get_answer_generator().max_evidences == 30
    assert cohere_result.answer.status == AnswerStatus.PARTIAL
    assert any("30 additional retrieved evidence item(s)" in g for g in cohere_result.answer.conflicts_or_gaps)
