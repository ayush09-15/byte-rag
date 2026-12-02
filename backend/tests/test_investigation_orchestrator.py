import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.retrieval import (
    InvestigationError,
    InvestigationOrchestrator,
    InvestigationResult,
    LogInvestigator,
    SemanticSearchError,
    SemanticSearchHit,
    SemanticSearchResult,
    SourceOutcome,
    SQLiteReadOnlyInvestigator,
)
from app.schemas.evidence import Evidence, SourceType

_SQL_SCHEMA = """
CREATE TABLE employees (
    emp_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    department TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    manager_id TEXT,
    workstation_ip TEXT NOT NULL
);
CREATE TABLE agencies (
    agency_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    contact_email TEXT NOT NULL,
    commission_pct REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE creators (
    creator_id TEXT PRIMARY KEY,
    handle TEXT UNIQUE NOT NULL,
    tier TEXT NOT NULL,
    watch_hours_q3 INTEGER NOT NULL,
    kyc_status TEXT NOT NULL,
    agency_id TEXT REFERENCES agencies(agency_id),
    ad_split_pct INTEGER NOT NULL
);
CREATE TABLE channel_status (
    creator_id TEXT PRIMARY KEY REFERENCES creators(creator_id),
    is_live INTEGER NOT NULL,
    strike_count INTEGER NOT NULL,
    discovery_throttle_flag INTEGER NOT NULL DEFAULT 0,
    updated_by TEXT REFERENCES employees(emp_id),
    updated_at TEXT NOT NULL
);
CREATE TABLE payouts (
    payout_id TEXT PRIMARY KEY,
    creator_id TEXT NOT NULL REFERENCES creators(creator_id),
    gross_inr REAL NOT NULL,
    platform_fee_inr REAL NOT NULL,
    net_inr REAL NOT NULL,
    status TEXT NOT NULL,
    approved_by TEXT REFERENCES employees(emp_id),
    paid_at TEXT
);
CREATE TABLE fraud_overrides (
    override_id TEXT PRIMARY KEY,
    creator_id TEXT NOT NULL REFERENCES creators(creator_id),
    analyst_id TEXT NOT NULL REFERENCES employees(emp_id),
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _create_sample_dataset(root: Path) -> Path:
    db_path = root / "database" / "mwi_enterprise.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_SQL_SCHEMA)
        conn.executemany(
            "INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "EMP-040",
                    "Priya Sharma",
                    "Finance Operations Lead",
                    "Finance",
                    "priya.sharma@mwi.in",
                    None,
                    "10.42.7.40",
                ),
                (
                    "EMP-015",
                    "Arjun Nair",
                    "Cloud Security Engineer",
                    "Security",
                    "arjun.nair@mwi.in",
                    None,
                    "10.42.4.15",
                ),
            ],
        )
        conn.execute(
            "INSERT INTO creators VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("CR-208", "AetherStream", "Partner", 48200, "PENDING", None, 70),
        )
        conn.execute(
            "INSERT INTO payouts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "PAY-8801",
                "CR-208",
                600000.0,
                180000.0,
                420000.0,
                "PAID",
                "EMP-040",
                "2026-10-05T10:00:00Z",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [json.dumps({"timestamp_utc": "2026-11-10T01:00:00Z", "actor_ip": "10.0.0.1", "resource": "s3://mwi-other", "action": "GET_OBJECT", "status": "SUCCESS", "details": "Authorized GET_OBJECT"})] * 7107
    lines.append(
        json.dumps(
            {
                "timestamp_utc": "2026-11-10T14:22:18Z",
                "actor_ip": "10.42.8.87",
                "resource": "s3://mwi-staging-webrtc-sdk-01",
                "action": "PUT_BUCKET_ACL",
                "status": "SUCCESS",
                "details": "ACL changed from private to public-read",
            }
        )
    )
    for idx in range(23):
        lines.append(
            json.dumps(
                {
                    "timestamp_utc": "2026-11-12T09:15:00Z",
                    "actor_ip": "198.51.100.77",
                    "resource": "s3://mwi-staging-webrtc-sdk-01/webrtc_sdk_v3_internal.tar.gz",
                    "action": "GET_OBJECT",
                    "status": "SUCCESS",
                    "details": f"Anonymous external HTTP GET transfer #{idx}",
                }
            )
        )
    for idx in range(22):
        lines.append(
            json.dumps(
                {
                    "timestamp_utc": "2026-11-12T09:20:00Z",
                    "actor_ip": "198.51.100.77",
                    "resource": "s3://mwi-staging-webrtc-sdk-01/payout_ledger_q3_2026.csv",
                    "action": "GET_OBJECT",
                    "status": "SUCCESS",
                    "details": f"Anonymous external HTTP GET transfer ledger #{idx}",
                }
            )
        )
    # Pad up to physical line 7275 for remediation event
    while len(lines) < 7274:
        lines.append(
            json.dumps(
                {
                    "timestamp_utc": "2026-11-12T10:00:00Z",
                    "actor_ip": "10.0.0.2",
                    "resource": "s3://mwi-other",
                    "action": "LIST_BUCKET",
                    "status": "SUCCESS",
                    "details": "Authorized LIST_BUCKET",
                }
            )
        )
    lines.append(
        json.dumps(
            {
                "timestamp_utc": "2026-11-12T14:25:00Z",
                "actor_ip": "10.42.4.15",
                "resource": "s3://mwi-staging-webrtc-sdk-01",
                "action": "PUT_BUCKET_ACL",
                "status": "SUCCESS",
                "details": "ACL restored to private by EMP-015 (remediation for INC-2026-019)",
            }
        )
    )
    (logs_dir / "cloud_acl_audit.json").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def _make_settings(dataset_dir: Path, *, cohere_key: str | None = "secret-cohere") -> Settings:
    return Settings(
        _env_file=None,
        dataset_dir=dataset_dir,
        cohere_api_key=SecretStr(cohere_key) if cohere_key is not None else None,
        pinecone_api_key=SecretStr("secret-pinecone"),
    )


def _make_hit(
    chunk_id: str,
    *,
    source_type: SourceType,
    citation: str,
    source_file: str,
    content: str,
    score: float = 0.9,
) -> SemanticSearchHit:
    ev = Evidence(
        evidence_id=chunk_id,
        source_type=source_type,
        source_file=source_file,
        content=content,
        citation=citation,
        metadata={"parent_evidence_id": chunk_id.rsplit(":c", 1)[0]},
    )
    return SemanticSearchHit(
        chunk_id=chunk_id,
        evidence=ev,
        score=score,
        citation=citation,
        source_type=source_type,
        chunk_index=0,
        total_chunks=1,
        metadata=dict(ev.metadata),
    )


class _StubSemanticRetriever:
    def __init__(
        self,
        *,
        by_filter: dict[tuple[SourceType, ...] | None, list[SemanticSearchHit]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._by_filter = by_filter or {}
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        top_k: int | None = None,
        source_types: list[SourceType] | None = None,
        namespace: str | None = None,
    ) -> SemanticSearchResult:
        key = tuple(source_types) if source_types is not None else None
        self.calls.append(
            {"query": query, "top_k": top_k, "source_types": key, "namespace": namespace}
        )
        if self._error is not None:
            raise self._error
        hits = tuple(self._by_filter.get(key, []))
        return SemanticSearchResult(
            query=query,
            index_name="byte-semantic-evidence",
            namespace=namespace or "mwi",
            top_k=top_k or 8,
            source_types=key or (),
            hits=hits,
            evidences=tuple(h.evidence for h in hits),
        )


def test_sample_a_payout_kyc_routing_coverage_and_expected_facts(tmp_path: Path) -> None:
    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    settings = _make_settings(dataset_root)

    doc_hit = _make_hit(
        "doc:Monetization_Policy.pdf:p2:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Monetization_Policy.pdf#p2]",
        source_file="documents/Monetization_Policy.pdf",
        content="Major creator payouts require VERIFIED KYC.",
        score=0.92,
    )
    email_hit = _make_hit(
        "email:EM-0412:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0412]",
        source_file="emails/emails.json",
        content="Exception requested for AetherStream CR-208 Q3 payout PAY-8801.",
        score=0.89,
    )
    slack_hit = _make_hit(
        "slack:SL-0190:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0190]",
        source_file="slack/messages.json",
        content="Priya Sharma (EMP-040) approved PAY-8801 in #finance-ops.",
        score=0.85,
    )

    # Unfiltered returns only DOCUMENT + EMAIL -> orchestrator must fetch ONLY SLACK supplement.
    stub_semantic = _StubSemanticRetriever(
        by_filter={
            None: [doc_hit, email_hit],
            (SourceType.SLACK,): [doc_hit, slack_hit],  # includes duplicate doc_hit to verify dedup
        }
    )

    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=stub_semantic,  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=settings),
    )

    result = orchestrator.investigate(
        "Which creator received a major Q3 payout despite failing mandatory onboarding requirements? "
        "How much was paid, and who approved it?"
    )

    assert isinstance(result, InvestigationResult)
    assert result.route == "payout_kyc"
    assert result.selected_sources == ("sql", "semantic")
    assert result.source_errors == {}
    assert result.log_results == ()

    # Unfiltered search + single missing SLACK search = 2 semantic calls (no redundant DOC/EMAIL calls).
    assert [c["source_types"] for c in stub_semantic.calls] == [None, (SourceType.SLACK,)]

    row = result.sql_results[0].rows[0]
    assert row["creator_id"] == "CR-208"
    assert row["creator_handle"] == "AetherStream"
    assert row["kyc_status"] == "PENDING"
    assert row["payout_id"] == "PAY-8801"
    assert row["gross_inr"] == 600000.0
    assert row["platform_fee_inr"] == 180000.0
    assert row["net_inr"] == 420000.0
    assert row["approved_by"] == "EMP-040"
    assert row["approver_name"] == "Priya Sharma"

    # Deduplicated evidences & preserved citations across SQL + DOC + EMAIL + SLACK.
    ev_ids = [ev.evidence_id for ev in result.evidences]
    assert len(ev_ids) == len(set(ev_ids))
    assert set(result.citations) == {
        "[SQL: creators:CR-208]",
        "[SQL: payouts:PAY-8801]",
        "[SQL: employees:EMP-040]",
        "[DOC: Monetization_Policy.pdf#p2]",
        "[EMAIL: EM-0412]",
        "[SLACK: SL-0190]",
    }


def test_sample_b_s3_exposure_routing_coverage_and_no_redundant_semantic_calls(
    tmp_path: Path,
) -> None:
    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    settings = _make_settings(dataset_root)

    doc_hit = _make_hit(
        "doc:Cloud_Configuration_Standard.pdf:p1:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Cloud_Configuration_Standard.pdf#p1]",
        source_file="documents/Cloud_Configuration_Standard.pdf",
        content="S3 buckets must remain private.",
    )
    email_hit = _make_hit(
        "email:EM-0510:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0510]",
        source_file="emails/emails.json",
        content="Incident alert for s3://mwi-staging-webrtc-sdk-01 public-read exposure.",
    )
    slack_hit = _make_hit(
        "slack:SL-0301:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0301]",
        source_file="slack/messages.json",
        content="Remediating public-read bucket mwi-staging-webrtc-sdk-01.",
    )

    # All 3 modalities already returned by unfiltered search -> ZERO extra API calls.
    stub_semantic = _StubSemanticRetriever(
        by_filter={None: [doc_hit, email_hit, slack_hit]}
    )

    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=stub_semantic,  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=settings),
    )

    result = orchestrator.investigate(
        "Which S3 bucket was publicly exposed, what sensitive files were downloaded, "
        "and how many anonymous downloads occurred?"
    )

    assert result.route == "s3_exposure"
    assert result.selected_sources == ("log", "semantic")
    assert result.sql_results == ()
    assert result.source_errors == {}
    assert len(stub_semantic.calls) == 1

    log_summary = result.log_results[0]
    assert log_summary.target_bucket == "s3://mwi-staging-webrtc-sdk-01"
    assert log_summary.anonymous_download_count == 45
    assert log_summary.counts_by_object_key == {
        "webrtc_sdk_v3_internal.tar.gz": 23,
        "payout_ledger_q3_2026.csv": 22,
    }
    assert "[LOG: cloud_acl_audit.json:7108]" in result.citations
    assert "[LOG: cloud_acl_audit.json:7275]" in result.citations
    assert "[DOC: Cloud_Configuration_Standard.pdf#p1]" in result.citations
    assert "[EMAIL: EM-0510]" in result.citations
    assert "[SLACK: SL-0301]" in result.citations


def test_general_semantic_routing_entity_lookups_and_both_routes_hybrid(tmp_path: Path) -> None:
    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    settings = _make_settings(dataset_root)

    policy_hit = _make_hit(
        "doc:Handbook.pdf:p1:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Handbook.pdf#p1]",
        source_file="documents/Handbook.pdf",
        content="Security onboarding guidelines.",
    )
    stub_semantic = _StubSemanticRetriever(by_filter={None: [policy_hit]})

    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=stub_semantic,  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=settings),
    )

    # 1. General policy questions (even containing broad words like onboarding/approval)
    # route to semantic only with a single search call.
    gen_res = orchestrator.investigate("Summarize our security onboarding handbook.")
    assert gen_res.route == "semantic"
    assert gen_res.selected_sources == ("semantic",)
    assert gen_res.sql_results == ()
    assert gen_res.log_results == ()
    assert len(stub_semantic.calls) == 1
    assert gen_res.citations == ("[DOC: Handbook.pdf#p1]",)

    gen_approval = orchestrator.investigate("What is the company travel approval policy?")
    assert gen_approval.route == "semantic"
    assert gen_approval.selected_sources == ("semantic",)
    assert len(stub_semantic.calls) == 2

    # 2. Explicit entity ID without payout/s3 keywords triggers hybrid_fallback detail lookups.
    entity_res = orchestrator.investigate("Correlate activity for CR-208, PAY-8801, and EMP-015")
    assert entity_res.route == "hybrid_fallback"
    assert entity_res.selected_sources == ("sql", "log", "semantic")
    assert "[SQL: payouts:PAY-8801]" in entity_res.citations
    assert "[SQL: creators:CR-208]" in entity_res.citations
    assert "[SQL: employees:EMP-015]" in entity_res.citations
    assert "[LOG: cloud_acl_audit.json:7275]" in entity_res.citations

    # 3. Question matching both payout and S3 routes invokes both routes.
    both_res = orchestrator.investigate(
        "Check if the PAY-8801 payout ledger was exposed in public S3 bucket downloads."
    )
    assert both_res.route == "hybrid_fallback"
    assert both_res.selected_sources == ("sql", "log", "semantic")
    assert any(r.query_name == "unverified_paid_payouts" for r in both_res.sql_results)
    assert any(r.query_name == "public_bucket_exposure_summary" for r in both_res.log_results)


def test_partial_source_failures_and_lazy_initialization_failures(tmp_path: Path) -> None:
    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")

    # 1. Missing COHERE_API_KEY fails semantic lazily without blocking SQL results or leaking secrets.
    orchestrator_no_semantic = InvestigationOrchestrator(
        settings=_make_settings(dataset_root, cohere_key=None),
        sql_investigator=SQLiteReadOnlyInvestigator(settings=_make_settings(dataset_root)),
    )
    partial_sql_ok = orchestrator_no_semantic.investigate("Which creator failed KYC onboarding payout?")
    assert partial_sql_ok.route == "payout_kyc"
    assert "semantic" in partial_sql_ok.source_errors
    assert "COHERE_API_KEY" in partial_sql_ok.source_errors["semantic"]
    assert "[SQL: payouts:PAY-8801]" in partial_sql_ok.citations
    assert any(
        isinstance(o, SourceOutcome) and o.source == "sql" and o.ok
        for o in partial_sql_ok.source_outcomes
    )
    assert any(not o.ok and o.source == "semantic" for o in partial_sql_ok.source_outcomes)

    # 2. Missing SQLite DB fails SQL lazily without blocking semantic evidence.
    empty_root = tmp_path / "missing_everything"
    empty_root.mkdir()
    doc_hit = _make_hit(
        "doc:Policy.pdf:p1:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Policy.pdf#p1]",
        source_file="documents/Policy.pdf",
        content="Policy note.",
    )
    orchestrator_no_sql = InvestigationOrchestrator(
        settings=_make_settings(empty_root),
        semantic_retriever=_StubSemanticRetriever(by_filter={None: [doc_hit]}),  # type: ignore[arg-type]
    )
    partial_sem_ok = orchestrator_no_sql.investigate("Which creator got an unapproved payout?")
    assert "sql" in partial_sem_ok.source_errors
    assert "[DOC: Policy.pdf#p1]" in partial_sem_ok.citations

    # 3. Unexpected exception inside SemanticRetriever is sanitized without exposing secrets.
    broken_semantic = _StubSemanticRetriever(
        error=SemanticSearchError("Pinecone semantic query failed: UnauthorizedError")
    )
    orchestrator_log_ok = InvestigationOrchestrator(
        settings=_make_settings(dataset_root),
        log_investigator=LogInvestigator(settings=_make_settings(dataset_root)),
        semantic_retriever=broken_semantic,  # type: ignore[arg-type]
    )
    partial_log_ok = orchestrator_log_ok.investigate("Which S3 bucket was public-read?")
    assert "semantic" in partial_log_ok.source_errors
    assert "[LOG: cloud_acl_audit.json:7108]" in partial_log_ok.citations
    # Fatal semantic failure must not trigger redundant per-source retry calls.
    assert len(broken_semantic.calls) == 1


def test_empty_results_and_invalid_inputs(tmp_path: Path) -> None:
    empty_db_dir = tmp_path / "empty_dataset"
    (empty_db_dir / "database").mkdir(parents=True)
    db_path = empty_db_dir / "database" / "mwi_enterprise.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_SQL_SCHEMA)
        conn.commit()
    finally:
        conn.close()

    settings = _make_settings(empty_db_dir)
    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=_StubSemanticRetriever(by_filter={}),  # type: ignore[arg-type]
    )

    # Empty SQL + empty Semantic returns a clean valid InvestigationResult.
    empty_res = orchestrator.investigate("Check payout KYC status")
    assert empty_res.evidences == ()
    assert empty_res.citations == ()
    assert empty_res.source_errors == {}
    assert all(o.ok and o.evidence_count == 0 for o in empty_res.source_outcomes)

    # Invalid questions & parameters raise InvestigationError.
    for bad_q in ("", "   ", "\n", None, 123):
        with pytest.raises(InvestigationError, match="question"):
            orchestrator.investigate(bad_q)  # type: ignore[arg-type]

    for bad_k in (0, -1, 51, True):
        with pytest.raises(InvestigationError, match="semantic_top_k"):
            orchestrator.investigate("valid question", semantic_top_k=bad_k)  # type: ignore[arg-type]

    for bad_limit in (0, -2, True):
        with pytest.raises(InvestigationError, match="limit"):
            orchestrator.investigate("valid question", limit=bad_limit)  # type: ignore[arg-type]

    with pytest.raises(InvestigationError, match="default_semantic_top_k"):
        InvestigationOrchestrator(default_semantic_top_k=0)
