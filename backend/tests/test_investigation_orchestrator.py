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


def test_target_entity_sql_ordering_discovery_and_no_redundant_employee_queries(
    tmp_path: Path,
) -> None:
    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    db_path = dataset_root / "database" / "mwi_enterprise.db"
    conn = sqlite3.connect(db_path)
    try:
        # Insert EMP-031 (Account Manager) and unrelated larger unverified paid payouts
        # that would otherwise outrank PAY-8801 in ORDER BY net_inr DESC.
        conn.execute(
            "INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "EMP-031",
                "Arjun Sen",
                "Account Manager",
                "Creator Partnerships",
                "arjun.sen@mwi.in",
                None,
                "10.42.6.31",
            ),
        )
        for i in range(1, 6):
            cid = f"CR-9{i:02d}"
            pid = f"PAY-99{i:02d}"
            conn.execute(
                "INSERT INTO creators VALUES (?, ?, ?, ?, ?, ?, ?)",
                (cid, f"OtherCreator{i}", "Gold", 1000 * i, "PENDING", None, 70),
            )
            conn.execute(
                "INSERT INTO payouts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (pid, cid, 900000.0 + i, 200000.0, 700000.0 + i, "PAID", "EMP-015", "2026-10-01T00:00:00Z"),
            )
        conn.commit()
    finally:
        conn.close()

    doc_hit = _make_hit(
        "doc:Monetization_Policy.pdf:p2:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Monetization_Policy.pdf#p2]",
        source_file="documents/Monetization_Policy.pdf",
        content="Major creator payouts require VERIFIED KYC.",
    )
    email_hit = _make_hit(
        "email:EM-0412:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0412]",
        source_file="emails/emails.json",
        content="Arjun Sen (EMP-031) escalated CR-208 payout PAY-8801 for exception review.",
    )
    slack_hit = _make_hit(
        "slack:SL-0190:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0190]",
        source_file="slack/messages.json",
        content="Discussed PAY-8801 and EMP-031 escalation in #finance-ops.",
    )
    stub_semantic = _StubSemanticRetriever(by_filter={None: [doc_hit, email_hit, slack_hit]})
    settings = _make_settings(dataset_root)

    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=stub_semantic,  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=settings),
    )

    result = orchestrator.investigate(
        "Why did AetherStream (CR-208) receive PAY-8801 despite pending KYC? Did EMP-040 approve it?",
        limit=2,
    )

    operations = [outcome.operation for outcome in result.source_outcomes]
    assert operations.index("payout_detail:PAY-8801") < operations.index("unverified_paid_payouts")
    assert operations.index("creator_overview:CR-208") < operations.index("unverified_paid_payouts")
    # EMP-040 was already retrieved by payout_detail:PAY-8801, so no redundant employee_profile query.
    assert "employee_profile:EMP-040" not in operations
    # EMP-031 was discovered from semantic evidence tying to CR-208/PAY-8801 and fetched automatically.
    assert "employee_profile:EMP-031" in operations

    # Explicit limit still honored on broad discovery.
    unverified_res = next(r for r in result.sql_results if r.query_name == "unverified_paid_payouts")
    assert len(unverified_res.rows) == 2

    # Target evidence precedes unrelated payouts and carries full details + semantic coverage.
    assert result.citations.index("[SQL: payouts:PAY-8801]") < result.citations.index("[SQL: payouts:PAY-9905]")
    assert result.citations.index("[SQL: employees:EMP-031]") < result.citations.index("[SQL: payouts:PAY-9905]")
    assert "[SQL: creators:CR-208]" in result.citations
    assert "[SQL: payouts:PAY-8801]" in result.citations
    assert "[SQL: employees:EMP-031]" in result.citations
    assert "[DOC: Monetization_Policy.pdf#p2]" in result.citations
    assert "[EMAIL: EM-0412]" in result.citations
    assert "[SLACK: SL-0190]" in result.citations

    pay_ev = next(ev for ev in result.evidences if ev.evidence_id == "sql:payouts:PAY-8801")
    assert "gross=INR 600,000.00" in pay_ev.content
    assert "platform_fee=INR 180,000.00" in pay_ev.content
    assert "net=INR 420,000.00" in pay_ev.content


def test_tangential_high_scoring_hits_trigger_bounded_modality_fallback(
    tmp_path: Path,
) -> None:
    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    settings = _make_settings(dataset_root)

    # Two unrelated high-scoring DOCUMENT hits + one tangential high-scoring SLACK hit + empty EMAIL.
    tangential_doc_1 = _make_hit(
        "doc:Office_Catering.pdf:p1:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Office_Catering.pdf#p1]",
        source_file="documents/Office_Catering.pdf",
        content="Catering schedules for Friday cafeteria service and catch-of-the-day specials.",
        score=0.95,
    )
    tangential_doc_2 = _make_hit(
        "doc:Parking_Rules.pdf:p1:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Parking_Rules.pdf#p1]",
        source_file="documents/Parking_Rules.pdf",
        content="Basement parking passes renew quarterly for staff vehicles.",
        score=0.91,
    )
    tangential_slack = _make_hit(
        "slack:SL-0009:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0009]",
        source_file="slack/messages.json",
        content="Random team lunch hangout thread in #general.",
        score=0.88,
    )

    policy_doc = _make_hit(
        "doc:Monetization_Policy.pdf:p2:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Monetization_Policy.pdf#p2]",
        source_file="documents/Monetization_Policy.pdf",
        content="Creator payouts require verified KYC before release.",
        score=0.84,
    )
    relevant_email = _make_hit(
        "email:EM-0412:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0412]",
        source_file="emails/emails.json",
        content="Exception release requested for CR-208 PAY-8801.",
        score=0.82,
    )
    relevant_slack = _make_hit(
        "slack:SL-0190:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0190]",
        source_file="slack/messages.json",
        content="Discussed PAY-8801 override approval in #finance-ops.",
        score=0.81,
    )

    stub_semantic = _StubSemanticRetriever(
        by_filter={
            None: [tangential_doc_1, tangential_doc_2, tangential_slack],
            (SourceType.DOCUMENT,): [policy_doc],
            (SourceType.EMAIL,): [relevant_email],
            (SourceType.SLACK,): [relevant_slack],
        }
    )

    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=stub_semantic,  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=settings),
    )

    # Note "cat" in question tests no accidental substring match against "catering" / "catch".
    result = orchestrator.investigate(
        "Why did AetherStream (CR-208) receive payout PAY-8801 despite pending KYC cat check?"
    )

    called_filters = [c["source_types"] for c in stub_semantic.calls]
    assert called_filters == [
        None,
        (SourceType.DOCUMENT,),
        (SourceType.EMAIL,),
        (SourceType.SLACK,),
    ]
    assert "[DOC: Monetization_Policy.pdf#p2]" in result.citations
    assert "[EMAIL: EM-0412]" in result.citations
    assert "[SLACK: SL-0190]" in result.citations


def test_relevant_entity_and_topical_hits_avoid_unnecessary_fallback(
    tmp_path: Path,
) -> None:
    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    settings = _make_settings(dataset_root)

    # 1. Exact entity match counts even below score threshold (0.50);
    # 2. Topical overlap requires adequate score (>= 0.60); low-score topical hit triggers fallback.
    entity_hit_low_score = _make_hit(
        "slack:SL-0190:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0190]",
        source_file="slack/messages.json",
        content="Flagged PAY-8801 exception for review.",
        score=0.50,
    )
    topical_doc_good = _make_hit(
        "doc:Monetization_Policy.pdf:p2:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Monetization_Policy.pdf#p2]",
        source_file="documents/Monetization_Policy.pdf",
        content="Major payouts require verified KYC status.",
        score=0.65,
    )
    topical_email_too_low = _make_hit(
        "email:EM-0001:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0001]",
        source_file="emails/emails.json",
        content="General payout schedule note.",
        score=0.45,
    )
    fallback_email = _make_hit(
        "email:EM-0412:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0412]",
        source_file="emails/emails.json",
        content="Approved exception for CR-208.",
        score=0.89,
    )

    stub_semantic = _StubSemanticRetriever(
        by_filter={
            None: [entity_hit_low_score, topical_doc_good, topical_email_too_low],
            (SourceType.EMAIL,): [fallback_email],
        }
    )

    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=stub_semantic,  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=settings),
    )

    result = orchestrator.investigate(
        "Why did CR-208 receive payout PAY-8801 despite pending KYC?"
    )

    # Only EMAIL fell back (low score 0.45 without entity match); SLACK (entity) and DOC (topical + 0.65) avoided fallback.
    assert [c["source_types"] for c in stub_semantic.calls] == [None, (SourceType.EMAIL,)]
    assert "[EMAIL: EM-0412]" in result.citations


def test_single_cohere_query_embedding_reused_across_primary_and_fallbacks(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace
    from cohere.core.api_error import ApiError
    from app.embeddings import CohereEmbeddingProvider, DEFAULT_EMBEDDING_DIMENSIONS
    from app.retrieval import SemanticRetriever
    from app.vectorstore import PineconeQueryMatch

    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    settings = _make_settings(dataset_root)

    embed_calls: list[dict[str, Any]] = []
    query_calls: list[dict[str, Any]] = []

    class _CountingCohereClient:
        def embed(self, **kwargs: Any) -> SimpleNamespace:
            embed_calls.append(kwargs)
            return SimpleNamespace(
                embeddings=SimpleNamespace(float_=[[0.3] * DEFAULT_EMBEDDING_DIMENSIONS])
            )

    matches_by_filter: dict[str | None, list[PineconeQueryMatch]] = {
        None: [
            PineconeQueryMatch(
                chunk_id="doc:Parking.pdf:p1:c0",
                score=0.92,
                citation="[DOC: Parking.pdf#p1]",
                parent_evidence_id="doc:Parking.pdf:p1",
                source_type="document",
                source_file="documents/Parking.pdf",
                chunk_index=0,
                total_chunks=1,
                content="Parking garage hours and badge rules.",
                metadata={
                    "chunk_id": "doc:Parking.pdf:p1:c0",
                    "parent_evidence_id": "doc:Parking.pdf:p1",
                    "source_type": "document",
                    "source_file": "documents/Parking.pdf",
                    "citation": "[DOC: Parking.pdf#p1]",
                    "content": "Parking garage hours and badge rules.",
                },
            )
        ],
        "document": [
            PineconeQueryMatch(
                chunk_id="doc:Monetization_Policy.pdf:p2:c0",
                score=0.87,
                citation="[DOC: Monetization_Policy.pdf#p2]",
                parent_evidence_id="doc:Monetization_Policy.pdf:p2",
                source_type="document",
                source_file="documents/Monetization_Policy.pdf",
                chunk_index=0,
                total_chunks=1,
                content="Verified KYC is mandatory prior to creator payouts.",
                metadata={
                    "chunk_id": "doc:Monetization_Policy.pdf:p2:c0",
                    "parent_evidence_id": "doc:Monetization_Policy.pdf:p2",
                    "source_type": "document",
                    "source_file": "documents/Monetization_Policy.pdf",
                    "citation": "[DOC: Monetization_Policy.pdf#p2]",
                    "content": "Verified KYC is mandatory prior to creator payouts.",
                },
            )
        ],
        "email": [
            PineconeQueryMatch(
                chunk_id="email:EM-0412:c0",
                score=0.86,
                citation="[EMAIL: EM-0412]",
                parent_evidence_id="email:EM-0412",
                source_type="email",
                source_file="emails/emails.json",
                chunk_index=0,
                total_chunks=1,
                content="Exception email for CR-208 PAY-8801.",
                metadata={
                    "chunk_id": "email:EM-0412:c0",
                    "parent_evidence_id": "email:EM-0412",
                    "source_type": "email",
                    "source_file": "emails/emails.json",
                    "source_record_id": "EM-0412",
                    "citation": "[EMAIL: EM-0412]",
                    "content": "Exception email for CR-208 PAY-8801.",
                },
            )
        ],
        "slack": [
            PineconeQueryMatch(
                chunk_id="slack:SL-0190:c0",
                score=0.85,
                citation="[SLACK: SL-0190]",
                parent_evidence_id="slack:SL-0190",
                source_type="slack",
                source_file="slack/messages.json",
                chunk_index=0,
                total_chunks=1,
                content="Finance ops Slack thread on PAY-8801.",
                metadata={
                    "chunk_id": "slack:SL-0190:c0",
                    "parent_evidence_id": "slack:SL-0190",
                    "source_type": "slack",
                    "source_file": "slack/messages.json",
                    "source_record_id": "SL-0190",
                    "citation": "[SLACK: SL-0190]",
                    "content": "Finance ops Slack thread on PAY-8801.",
                },
            )
        ],
    }

    class _FakeVectorStore:
        dimension = DEFAULT_EMBEDDING_DIMENSIONS
        index_name = "byte-semantic-evidence"
        namespace = "mwi"

        def query(
            self,
            vector: list[float],
            *,
            top_k: int,
            metadata_filter: dict[str, Any] | None = None,
            namespace: str | None = None,
            include_values: bool = False,
        ) -> list[PineconeQueryMatch]:
            query_calls.append(
                {
                    "vector": list(vector),
                    "top_k": top_k,
                    "metadata_filter": metadata_filter,
                    "namespace": namespace,
                }
            )
            filter_type = (
                metadata_filter["source_type"]["$eq"]
                if metadata_filter is not None
                else None
            )
            return list(matches_by_filter.get(filter_type, []))

    semantic = SemanticRetriever(
        settings=settings,
        embedding_provider=CohereEmbeddingProvider(client=_CountingCohereClient()),
        vector_store=_FakeVectorStore(),  # type: ignore[arg-type]
    )
    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=semantic,
        log_investigator=LogInvestigator(settings=settings),
    )

    res = orchestrator.investigate("Why did AetherStream (CR-208) receive payout PAY-8801 despite pending KYC?")

    # Single Cohere embed call reused across 1 primary + 3 fallback Pinecone queries.
    assert len(embed_calls) == 1
    assert len(query_calls) == 4
    assert [q["metadata_filter"] for q in query_calls] == [
        None,
        {"source_type": {"$eq": "document"}},
        {"source_type": {"$eq": "email"}},
        {"source_type": {"$eq": "slack"}},
    ]
    assert "[DOC: Monetization_Policy.pdf#p2]" in res.citations
    assert "[EMAIL: EM-0412]" in res.citations
    assert "[SLACK: SL-0190]" in res.citations

    # Embed failure is captured cleanly in source_errors without running Pinecone or leaking secrets.
    secret = "cohere-secret-do-not-leak"

    class _FailingCohereClient:
        def embed(self, **kwargs: Any) -> SimpleNamespace:
            raise ApiError(status_code=401, body={"error": secret}, headers={"Authorization": secret})

    query_calls.clear()
    failing_semantic = SemanticRetriever(
        settings=settings,
        embedding_provider=CohereEmbeddingProvider(client=_FailingCohereClient()),
        vector_store=_FakeVectorStore(),  # type: ignore[arg-type]
    )
    failing_orch = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=failing_semantic,
        log_investigator=LogInvestigator(settings=settings),
    )
    failed_res = failing_orch.investigate("Why did CR-208 receive PAY-8801?")
    assert "semantic" in failed_res.source_errors
    assert secret not in failed_res.source_errors["semantic"]
    assert query_calls == []


def test_entity_boundary_matching_allows_sentence_punctuation_and_blocks_partials(
    tmp_path: Path,
) -> None:
    from app.retrieval.orchestrator import _extract_entities, _has_meaningful_modality_coverage

    # 1. Trailing sentence punctuation (period, comma, semicolon, colon, ')') matches exact entity.
    for q, ev_text, st in (
        ("Why was PAY-8801. approved?", "Exception approved for PAY-8801.", SourceType.EMAIL),
        ("Inspect CR-208, details", "Approved status for CR-208, awaiting review.", SourceType.DOCUMENT),
        ("Check PAY-8801; status", "Ref (PAY-8801): escalation.", SourceType.SLACK),
        ("Trace IP 10.42.8.87.", "Login originated from 10.42.8.87.", SourceType.EMAIL),
    ):
        entities = _extract_entities(q)
        hit = _make_hit(
            f"{st.value}:match:c0",
            source_type=st,
            citation="[EMAIL: TEST]",
            source_file="test.json",
            content=ev_text,
            score=0.45,  # Low score ensures match relies on exact entity check, not topical score.
        )
        assert _has_meaningful_modality_coverage(
            [hit],
            source_type=st,
            question=q,
            entities=entities,
        )

    # 2. Partial / extended / genuinely different identifiers must NOT match.
    for q, ev_text in (
        ("Check PAY-8801.", "Different payout PAY-88010 recorded."),
        ("Check CR-208,", "Different creator CR-2080 recorded."),
        ("Trace 10.42.8.87.", "Extended address 10.42.8.87.1 logged."),
        ("Trace 10.42.8.8.", "Different host 10.42.8.87 logged."),
        ("Check CR-208", "Unrelated creator CR-209 noted."),
    ):
        entities = _extract_entities(q)
        hit = _make_hit(
            "email:nomatch:c0",
            source_type=SourceType.EMAIL,
            citation="[EMAIL: NOMATCH]",
            source_file="emails/emails.json",
            content=ev_text,
            score=0.45,
        )
        assert not _has_meaningful_modality_coverage(
            [hit],
            source_type=SourceType.EMAIL,
            question=q,
            entities=entities,
        )

    # 3. End-to-end orchestrator check: trailing punctuation avoids fallback while partial ID triggers fallback.
    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    settings = _make_settings(dataset_root)

    hit_doc = _make_hit(
        "doc:Policy.pdf:p1:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Policy.pdf#p1]",
        source_file="documents/Policy.pdf",
        content="Covered entity CR-208,",
        score=0.45,
    )
    hit_email = _make_hit(
        "email:EM-0412:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0412]",
        source_file="emails/emails.json",
        content="Exception approved for PAY-8801.",
        score=0.45,
    )
    hit_slack_mismatch = _make_hit(
        "slack:SL-0001:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0001]",
        source_file="slack/messages.json",
        content="Different item PAY-88010 only.",
        score=0.45,
    )
    hit_slack_fallback = _make_hit(
        "slack:SL-0190:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0190]",
        source_file="slack/messages.json",
        content="Slack thread for PAY-8801.",
        score=0.88,
    )

    stub_semantic = _StubSemanticRetriever(
        by_filter={
            None: [hit_doc, hit_email, hit_slack_mismatch],
            (SourceType.SLACK,): [hit_slack_fallback],
        }
    )
    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=stub_semantic,  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=settings),
    )

    res = orchestrator.investigate("Why did CR-208, receive PAY-8801.?")
    assert [c["source_types"] for c in stub_semantic.calls] == [None, (SourceType.SLACK,)]
    assert "[SLACK: SL-0190]" in res.citations


def test_orchestrator_routes_csv_queries_and_preserves_csv_graceful_degradation(tmp_path: Path) -> None:
    from app.retrieval import CsvEventInvestigator, CsvInvestigationError

    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    logs_dir = dataset_root / "logs"
    (logs_dir / "gifting_events.csv").write_text(
        "\n".join(
            [
                "timestamp_utc,viewer_id,viewer_created_at,viewer_ip,creator_id,item_type,amount_inr",
                "2026-07-03T14:51:57Z,VWR-8508,2026-07-02T02:50:12Z,49.37.214.169,CR-208,SUPER_CROWN,2000.00",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (logs_dir / "payment_gateway.csv").write_text(
        "\n".join(
            [
                "timestamp_utc,txn_id,gateway_ref,event_type,amount_inr,status,error_code",
                "2026-10-02T03:12:00Z,TXN-00009,PGW-0000009,AUTH_FAILED,1999.00,FAILED,INSUFFICIENT_FUNDS",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    settings = _make_settings(dataset_root)

    # 1. Gifting + TXN queries route through deterministic CSV investigator alongside SQL/semantic.
    hit_doc = _make_hit(
        "doc:Monetization_Policy.pdf:p1:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Monetization_Policy.pdf#p1]",
        source_file="documents/Monetization_Policy.pdf",
        content="Super Crown gifting policy for CR-208.",
        score=0.88,
    )
    hit_email = _make_hit(
        "email:EM-0999:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0999]",
        source_file="emails/emails.json",
        content="Gifting transaction TXN-00009 alert for CR-208.",
        score=0.88,
    )
    hit_slack = _make_hit(
        "slack:SL-0999:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0999]",
        source_file="slack/messages.json",
        content="Checked CR-208 gifting TXN-00009.",
        score=0.88,
    )

    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=_StubSemanticRetriever(by_filter={None: [hit_doc, hit_email, hit_slack]}),  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=settings),
        csv_investigator=CsvEventInvestigator(settings=settings),
    )

    csv_res = orchestrator.investigate("Inspect gifting events for CR-208 and payment gateway TXN-00009")
    assert csv_res.route == "hybrid_fallback"
    assert "csv" in csv_res.selected_sources
    assert len(csv_res.csv_results) == 2
    assert "[LOG: gifting_events.csv:2]" in csv_res.citations
    assert "[LOG: payment_gateway.csv:2]" in csv_res.citations
    assert csv_res.source_errors == {}

    # 2. Pure Q1 payout question still stays on ("sql", "semantic") without extra CSV noise.
    q1_res = orchestrator.investigate("Why did AetherStream (CR-208) receive payout PAY-8801 despite pending KYC?")
    assert q1_res.route == "payout_kyc"
    assert q1_res.selected_sources == ("sql", "semantic")
    assert q1_res.csv_results == ()

    # 3. Failing CSV retriever degrades gracefully into source_errors['csv'].
    class _BrokenCsv:
        def gifting_events(self, **kwargs):
            raise CsvInvestigationError("gifting_events.csv missing")

        def payment_gateway_events(self, **kwargs):
            raise CsvInvestigationError("payment_gateway.csv missing")

    broken_orch = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=_StubSemanticRetriever(by_filter={None: [hit_doc, hit_email, hit_slack]}),  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=settings),
        csv_investigator=_BrokenCsv(),  # type: ignore[arg-type]
    )
    err_res = broken_orch.investigate("Check VWR-8508 gifting")
    assert "csv" in err_res.source_errors
    assert "gifting_events.csv missing" in err_res.source_errors["csv"]


def test_unqualified_onboarding_question_focuses_sql_followups_on_unverified_payouts(tmp_path: Path) -> None:
    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    db_path = dataset_root / "database" / "mwi_enterprise.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO creators VALUES ('CR-101', 'OrionBlade', 'Affiliate', 4173, 'VERIFIED', NULL, 60)"
        )
        conn.execute(
            "INSERT INTO payouts VALUES ('PAY-8258', 'CR-101', 78000.0, 31200.0, 46800.0, 'PAID', 'EMP-040', '2026-10-05T10:00:00Z')"
        )
        conn.execute(
            "INSERT INTO employees VALUES ('EMP-031', 'Arjun Sen', 'Senior Account Manager', 'Partnerships', 'arjun@mwi.in', 'EMP-001', '10.42.6.31')"
        )
        conn.execute(
            "INSERT INTO employees VALUES ('EMP-055', 'Other User', 'Manager', 'Partnerships', 'other@mwi.in', NULL, '10.42.6.55')"
        )
        conn.commit()
    finally:
        conn.close()

    tangential_email = _make_hit(
        "email:EM-0025:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0025]",
        source_file="emails/emails.json",
        content="Routine Creator Onboarding Batch for CR-101 coordinated by EMP-055.",
        score=0.91,
    )
    target_email = _make_hit(
        "email:EM-0013:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0013]",
        source_file="emails/emails.json",
        content="Exception release requested by EMP-031 for CR-208 payout PAY-8801.",
        score=0.89,
    )
    doc_hit = _make_hit(
        "doc:Monetization_Policy.pdf:p2:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Monetization_Policy.pdf#p2]",
        source_file="documents/Monetization_Policy.pdf",
        content="Mandatory VERIFIED KYC required before payouts.",
    )
    slack_hit = _make_hit(
        "slack:SL-0197:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0197]",
        source_file="slack/messages.json",
        content="EMP-040 approved PAY-8801 for CR-208.",
    )

    orchestrator = InvestigationOrchestrator(
        settings=_make_settings(dataset_root),
        sql_investigator=SQLiteReadOnlyInvestigator(settings=_make_settings(dataset_root)),
        semantic_retriever=_StubSemanticRetriever(by_filter={None: [tangential_email, target_email, doc_hit, slack_hit]}),  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=_make_settings(dataset_root)),
    )

    res = orchestrator.investigate(
        "Which creator received a major Q3 payout despite failing mandatory onboarding requirements?"
    )
    ops = [o.operation for o in res.source_outcomes]
    assert "creator_overview:CR-101" not in ops
    assert "employee_profile:EMP-055" not in ops
    assert "employee_profile:EMP-031" in ops
    assert "[SQL: creators:CR-208]" in res.citations
    assert "[SQL: payouts:PAY-8801]" in res.citations
    assert res.citations.index("[SQL: payouts:PAY-8801]") < res.citations.index("[EMAIL: EM-0025]")


def test_incident_ip_second_hop_dmca_and_semantic_sql_discovery(tmp_path: Path) -> None:
    dataset_root = _create_sample_dataset(tmp_path / "mwi_dataset")
    db_path = dataset_root / "database" / "mwi_enterprise.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE incidents (
                incident_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                severity TEXT NOT NULL,
                detected_at TEXT NOT NULL,
                notified_at TEXT,
                owner_id TEXT NOT NULL
            );
            CREATE TABLE dmca_strikes (
                strike_id TEXT PRIMARY KEY,
                creator_id TEXT NOT NULL,
                claimant TEXT NOT NULL,
                content_reference TEXT NOT NULL,
                issued_at TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE role_permissions (
                perm_id TEXT PRIMARY KEY,
                emp_id TEXT NOT NULL,
                permission_scope TEXT NOT NULL,
                granted_at TEXT NOT NULL,
                revoked_at TEXT
            );
            INSERT INTO employees VALUES (
                'EMP-087', 'Vikram Rao', 'DevOps Engineer', 'Infrastructure',
                'vikram@mwi.in', 'EMP-015', '10.42.8.87'
            );
            INSERT INTO incidents VALUES (
                'INC-2026-019', 'Staging S3 Bucket Exposure', 'SEV-1',
                '2026-11-10T14:25:00Z', '2026-11-10T16:50:00Z', 'EMP-015'
            );
            INSERT INTO dmca_strikes VALUES (
                'STR-001', 'CR-208', 'Meridian Music', 'VOD #7613',
                '2026-09-06T00:30:49Z', 'ACTIVE'
            );
            INSERT INTO role_permissions VALUES (
                'PERM-0001', 'EMP-087', 'prod-sec-admin',
                '2026-07-01T09:00:00Z', '2026-09-01T00:00:00Z'
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    with (dataset_root / "logs" / "auth_access.log").open("w", encoding="utf-8") as handle:
        handle.write(
            "2026-11-10T14:15:00Z [AUTH] emp_id=EMP-087 ip=10.42.8.87 method=VPN_SSO status=SUCCESS\n"
        )

    settings = _make_settings(dataset_root)
    doc_hit = _make_hit(
        "doc:Incident_Report.pdf:p1:c0",
        source_type=SourceType.DOCUMENT,
        citation="[DOC: Incident_Report.pdf#p1]",
        source_file="documents/Incident_Report.pdf",
        content="INC-2026-019 involved s3://mwi-staging-webrtc-sdk-01.",
    )
    email_hit = _make_hit(
        "email:EM-0049:c0",
        source_type=SourceType.EMAIL,
        citation="[EMAIL: EM-0049]",
        source_file="emails/emails.json",
        content="Customer notice sent at 16:50Z, missing the 2h SLA.",
    )
    slack_hit = _make_hit(
        "slack:SL-0318:c0",
        source_type=SourceType.SLACK,
        citation="[SLACK: SL-0318]",
        source_file="slack/messages.json",
        content="EMP-015 remediated s3://mwi-staging-webrtc-sdk-01.",
    )
    orchestrator = InvestigationOrchestrator(
        settings=settings,
        sql_investigator=SQLiteReadOnlyInvestigator(settings=settings),
        semantic_retriever=_StubSemanticRetriever(by_filter={None: [doc_hit, email_hit, slack_hit]}),  # type: ignore[arg-type]
        log_investigator=LogInvestigator(settings=settings),
    )

    inc_res = orchestrator.investigate(
        "In incident INC-2026-019, who made s3://mwi-staging-webrtc-sdk-01 public-read?"
    )
    assert inc_res.route == "hybrid_fallback"
    assert "[SQL: incidents:INC-2026-019]" in inc_res.citations
    assert "[SQL: employees:EMP-087]" in inc_res.citations
    assert "[SQL: role_permissions:PERM-0001]" in inc_res.citations
    assert "[LOG: auth_access.log:1]" in inc_res.citations

    dmca_res = orchestrator.investigate("Which creators have DMCA strikes?")
    assert "[SQL: dmca_strikes:STR-001]" in dmca_res.citations

    # Pure semantic query whose hit discovers CR-208 lazily queries SQL follow-up.
    lazy_sem_orchestrator = InvestigationOrchestrator(
        settings=settings,
        semantic_retriever=_StubSemanticRetriever(
            by_filter={
                None: [
                    _make_hit(
                        "email:EM-9999:c0",
                        source_type=SourceType.EMAIL,
                        citation="[EMAIL: EM-9999]",
                        source_file="emails/emails.json",
                        content="AetherStream is tracked as CR-208.",
                    )
                ]
            }
        ),  # type: ignore[arg-type]
    )
    lazy_res = lazy_sem_orchestrator.investigate("Tell me about AetherStream.")
    assert "[SQL: creators:CR-208]" in lazy_res.citations
    assert "[SQL: dmca_strikes:STR-001]" in lazy_res.citations
