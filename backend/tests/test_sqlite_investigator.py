import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from app.core.config import Settings
from app.retrieval import (
    ALLOWED_SQL_OPERATIONS,
    MAX_SQL_LIMIT,
    SQLiteInvestigationError,
    SQLiteReadOnlyInvestigator,
    SQLQueryResult,
)
from app.schemas.evidence import SourceType

_SCHEMA_SQL = """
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
CREATE TABLE incidents (
    incident_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    severity TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    notified_at TEXT,
    owner_id TEXT NOT NULL REFERENCES employees(emp_id)
);
CREATE TABLE dmca_strikes (
    strike_id TEXT PRIMARY KEY,
    creator_id TEXT NOT NULL REFERENCES creators(creator_id),
    claimant TEXT NOT NULL,
    content_reference TEXT NOT NULL,
    issued_at TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE transactions (
    txn_id TEXT PRIMARY KEY,
    viewer_id TEXT NOT NULL,
    creator_id TEXT NOT NULL REFERENCES creators(creator_id),
    item_type TEXT NOT NULL,
    amount_inr REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE projects (
    project_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    lead_emp_id TEXT NOT NULL REFERENCES employees(emp_id),
    department TEXT NOT NULL,
    status TEXT NOT NULL,
    target_date TEXT NOT NULL
);
CREATE TABLE role_permissions (
    perm_id TEXT PRIMARY KEY,
    emp_id TEXT NOT NULL REFERENCES employees(emp_id),
    permission_scope TEXT NOT NULL,
    granted_at TEXT NOT NULL,
    revoked_at TEXT
);
"""


def _create_seeded_db(db_path: Path) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_SCHEMA_SQL)
        conn.executemany(
            "INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "EMP-040",
                    "Priya Sharma",
                    "Finance Operations Lead",
                    "Finance",
                    "priya@mwi.in",
                    None,
                    "10.10.2.40",
                ),
                (
                    "EMP-054",
                    "Rohan Mehta",
                    "Trust Analyst",
                    "Trust & Safety",
                    "rohan@mwi.in",
                    "EMP-040",
                    "10.10.3.54",
                ),
            ],
        )
        conn.execute(
            "INSERT INTO agencies VALUES (?, ?, ?, ?, ?)",
            ("AG-01", "Starlight Talent", "talent@starlight.in", 12.5, "2026-01-10T00:00:00Z"),
        )
        conn.executemany(
            "INSERT INTO creators VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("CR-208", "AetherStream", "Partner", 480000, "PENDING", "AG-01", 70),
                ("CR-301", "RoguePixel", "Affiliate", 12000, "REJECTED", None, 50),
                ("CR-101", "VerifiedPro", "Partner", 510000, "VERIFIED", "AG-01", 70),
            ],
        )
        conn.execute(
            "INSERT INTO channel_status VALUES (?, ?, ?, ?, ?, ?)",
            ("CR-208", 1, 0, 0, "EMP-054", "2026-10-04T12:00:00Z"),
        )
        conn.executemany(
            "INSERT INTO payouts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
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
                (
                    "PAY-8802",
                    "CR-208",
                    10000.0,
                    3000.0,
                    7000.0,
                    "PENDING",
                    None,
                    None,
                ),
                (
                    "PAY-8700",
                    "CR-301",
                    50000.0,
                    15000.0,
                    35000.0,
                    "PAID",
                    None,
                    "2026-09-20T09:00:00Z",
                ),
                (
                    "PAY-8600",
                    "CR-101",
                    800000.0,
                    240000.0,
                    560000.0,
                    "PAID",
                    "EMP-040",
                    "2026-09-29T18:00:00Z",
                ),
            ],
        )
        conn.execute(
            "INSERT INTO fraud_overrides VALUES (?, ?, ?, ?, ?)",
            (
                "OVR-208",
                "CR-208",
                "EMP-054",
                "Manual bypass during Q3 creator push",
                "2026-10-04T15:00:00Z",
            ),
        )
        conn.execute(
            "INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?)",
            (
                "INC-2026-019",
                "Staging S3 Bucket Public ACL Exposure",
                "SEV-1",
                "2026-11-10T14:25:00Z",
                "2026-11-10T16:50:00Z",
                "EMP-054",
            ),
        )
        conn.execute(
            "INSERT INTO dmca_strikes VALUES (?, ?, ?, ?, ?, ?)",
            (
                "STR-001",
                "CR-208",
                "Meridian Music",
                "VOD #123",
                "2026-09-06T00:30:49Z",
                "ACTIVE",
            ),
        )
        conn.execute(
            "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "TXN-00001",
                "VWR-2938",
                "CR-208",
                "SUBSCRIPTION",
                199.0,
                "COMPLETED",
                "2026-10-01T01:08:50Z",
            ),
        )
        conn.execute(
            "INSERT INTO projects VALUES (?, ?, ?, ?, ?, ?)",
            (
                "PRJ-01",
                "WebRTC v3 Rollout",
                "EMP-040",
                "Engineering",
                "ACTIVE",
                "2026-11-30T00:00:00Z",
            ),
        )
        conn.execute(
            "INSERT INTO role_permissions VALUES (?, ?, ?, ?, ?)",
            (
                "PERM-0001",
                "EMP-054",
                "prod-sec-admin",
                "2026-07-01T09:00:00Z",
                None,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_read_only_blocks_writes_and_settings_resolution(tmp_path: Path) -> None:
    dataset_root = tmp_path / "mwi_dataset"
    db_file = _create_seeded_db(dataset_root / "database" / "mwi_enterprise.db")
    settings = Settings(_env_file=None, dataset_dir=dataset_root)

    investigator = SQLiteReadOnlyInvestigator(settings=settings)
    assert investigator.db_path == db_file.resolve()

    # Attempting INSERT/UPDATE/DELETE against the read-only connection fails cleanly.
    for write_sql in (
        "INSERT INTO agencies VALUES ('AG-99', 'Bad', 'bad@x.in', 10.0, '2026-10-01T00:00:00Z')",
        "UPDATE creators SET kyc_status = 'VERIFIED' WHERE creator_id = 'CR-208'",
        "DELETE FROM payouts WHERE payout_id = 'PAY-8801'",
    ):
        with pytest.raises(SQLiteInvestigationError, match="read-only"):
            investigator._execute_read_only(write_sql, ())

    # Original data remains untouched.
    check = investigator.creator_overview("CR-208")
    assert check.rows[0]["kyc_status"] == "PENDING"


def test_unverified_paid_payouts_identifies_cr208_pay8801_and_preserves_provenance(
    tmp_path: Path,
) -> None:
    db_file = _create_seeded_db(tmp_path / "mwi.db")
    investigator = SQLiteReadOnlyInvestigator(db_path=db_file)

    # Default call does NOT exclude paid_at='2026-10-05T10:00:00Z'.
    result = investigator.unverified_paid_payouts()
    assert isinstance(result, SQLQueryResult)
    assert result.query_name == "unverified_paid_payouts"
    assert [row["payout_id"] for row in result.rows] == ["PAY-8801", "PAY-8700"]

    top = result.rows[0]
    assert top["creator_id"] == "CR-208"
    assert top["kyc_status"] == "PENDING"
    assert top["payout_id"] == "PAY-8801"
    assert top["gross_inr"] == 600000.0
    assert top["platform_fee_inr"] == 180000.0
    assert top["net_inr"] == 420000.0
    assert top["approved_by"] == "EMP-040"
    assert top["approver_name"] == "Priya Sharma"
    assert top["paid_at"] == "2026-10-05T10:00:00Z"

    ev_by_id = {ev.evidence_id: ev for ev in result.evidences}
    assert {
        "sql:creators:CR-208",
        "sql:payouts:PAY-8801",
        "sql:employees:EMP-040",
        "sql:agencies:AG-01",
        "sql:creators:CR-301",
        "sql:payouts:PAY-8700",
    } == set(ev_by_id)

    for ev in result.evidences:
        assert ev.source_type == SourceType.SQL
        assert ev.source_file == "database/mwi_enterprise.db"

    creator_ev = ev_by_id["sql:creators:CR-208"]
    assert creator_ev.citation == "[SQL: creators:CR-208]"
    assert creator_ev.source_record_id == "CR-208"
    assert creator_ev.timestamp_utc is None
    assert creator_ev.metadata["table"] == "creators"
    assert creator_ev.metadata["kyc_status"] == "PENDING"

    payout_ev = ev_by_id["sql:payouts:PAY-8801"]
    assert payout_ev.citation == "[SQL: payouts:PAY-8801]"
    assert payout_ev.source_record_id == "PAY-8801"
    assert payout_ev.timestamp_utc == datetime(2026, 10, 5, 10, 0, tzinfo=timezone.utc)
    assert "INR 600,000.00" in payout_ev.content
    assert "INR 180,000.00" in payout_ev.content
    assert "INR 420,000.00" in payout_ev.content
    assert payout_ev.metadata["gross_inr"] == 600000.0
    assert payout_ev.metadata["platform_fee_inr"] == 180000.0
    assert payout_ev.metadata["net_inr"] == 420000.0

    approver_ev = ev_by_id["sql:employees:EMP-040"]
    assert approver_ev.citation == "[SQL: employees:EMP-040]"
    assert approver_ev.metadata["name"] == "Priya Sharma"

    # Optional filters work cleanly via parameters.
    high_value = investigator.unverified_paid_payouts(
        min_net_inr=100000,
        start_utc="2026-10-01T00:00:00Z",
        end_utc=datetime(2026, 10, 10, 0, 0, tzinfo=timezone.utc),
    )
    assert [row["payout_id"] for row in high_value.rows] == ["PAY-8801"]


def test_all_allowlisted_operations_and_nullable_relations(tmp_path: Path) -> None:
    db_file = _create_seeded_db(tmp_path / "mwi.db")
    investigator = SQLiteReadOnlyInvestigator(db_path=db_file)

    assert len(ALLOWED_SQL_OPERATIONS) == 23

    # payout_detail with nullable approver and nullable agency (PAY-8700 / CR-301).
    detail = investigator.payout_detail("PAY-8700")
    assert len(detail.rows) == 1
    assert detail.rows[0]["approved_by"] is None
    assert detail.rows[0]["agency_id"] is None
    detail_ids = {ev.evidence_id for ev in detail.evidences}
    assert detail_ids == {"sql:creators:CR-301", "sql:payouts:PAY-8700"}

    # creator_overview checks counts, channel status, and agency.
    overview = investigator.creator_overview("CR-208")
    assert len(overview.rows) == 1
    assert overview.rows[0]["total_payout_count"] == 2
    assert overview.rows[0]["paid_payout_count"] == 1
    assert overview.rows[0]["pending_payout_count"] == 1
    assert overview.rows[0]["fraud_override_count"] == 1
    assert {ev.evidence_id for ev in overview.evidences} == {
        "sql:creators:CR-208",
        "sql:channel_status:CR-208",
        "sql:agencies:AG-01",
    }

    # creator_payouts handles nullable paid_at + deduplicates shared creator/agency evidence.
    payouts = investigator.creator_payouts("CR-208")
    assert [row["payout_id"] for row in payouts.rows] == ["PAY-8801", "PAY-8802"]
    assert sum(1 for ev in payouts.evidences if ev.evidence_id == "sql:creators:CR-208") == 1
    unpaid_ev = next(ev for ev in payouts.evidences if ev.evidence_id == "sql:payouts:PAY-8802")
    assert unpaid_ev.timestamp_utc is None

    # fraud_overrides_by_creator
    overrides = investigator.fraud_overrides_by_creator("CR-208")
    assert len(overrides.rows) == 1
    assert overrides.rows[0]["override_id"] == "OVR-208"
    assert {ev.evidence_id for ev in overrides.evidences} == {
        "sql:fraud_overrides:OVR-208",
        "sql:creators:CR-208",
        "sql:employees:EMP-054",
    }

    # employee_profile
    emp = investigator.employee_profile("EMP-040")
    assert len(emp.rows) == 1
    assert emp.rows[0]["name"] == "Priya Sharma"
    assert [ev.evidence_id for ev in emp.evidences] == ["sql:employees:EMP-040"]
    assert emp.evidences[0].citation == "[SQL: employees:EMP-040]"


def test_extended_sql_operations_cover_all_11_tables_and_ip_name_lookups(tmp_path: Path) -> None:
    db_file = _create_seeded_db(tmp_path / "mwi.db")
    investigator = SQLiteReadOnlyInvestigator(db_path=db_file)

    assert investigator.has_table("incidents") is True
    assert investigator.has_table("nonexistent_table") is False

    by_ip = investigator.employee_by_ip("10.10.3.54")
    assert [r["emp_id"] for r in by_ip.rows] == ["EMP-054"]
    assert "workstation_ip=10.10.3.54" in by_ip.evidences[0].content

    by_name = investigator.employee_by_name("priya")
    assert [r["emp_id"] for r in by_name.rows] == ["EMP-040"]

    by_handle = investigator.creator_by_handle("aetherstream")
    assert [r["creator_id"] for r in by_handle.rows] == ["CR-208"]

    ag = investigator.agency_detail("AG-01")
    assert ag.evidences[0].citation == "[SQL: agencies:AG-01]"
    assert len(investigator.agencies_list().rows) == 1

    inc = investigator.incident_detail("INC-2026-019")
    assert {ev.citation for ev in inc.evidences} == {
        "[SQL: incidents:INC-2026-019]",
        "[SQL: employees:EMP-054]",
    }
    assert len(investigator.incidents_list(severity="sev-1").rows) == 1

    strike = investigator.dmca_strike_detail("STR-001")
    assert "[SQL: dmca_strikes:STR-001]" in {ev.citation for ev in strike.evidences}
    assert len(investigator.dmca_strikes_by_creator("CR-208").rows) == 1
    assert len(investigator.dmca_strikes_list(status="active").rows) == 1

    txn = investigator.transaction_detail("TXN-00001")
    assert "[SQL: transactions:TXN-00001]" in {ev.citation for ev in txn.evidences}
    assert len(investigator.transactions_by_creator("CR-208").rows) == 1
    assert len(investigator.transactions_by_viewer("VWR-2938").rows) == 1

    prj = investigator.project_detail("PRJ-01")
    assert {ev.citation for ev in prj.evidences} == {
        "[SQL: projects:PRJ-01]",
        "[SQL: employees:EMP-040]",
    }
    assert len(investigator.projects_list().rows) == 1

    perm = investigator.role_permission_detail("PERM-0001")
    assert {ev.citation for ev in perm.evidences} == {
        "[SQL: role_permissions:PERM-0001]",
        "[SQL: employees:EMP-054]",
    }
    assert len(investigator.role_permissions_by_employee("EMP-054").rows) == 1


def test_validation_injection_defense_limit_clamping_and_timeout(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # Missing DB or directory rejected cleanly.
    with pytest.raises(SQLiteInvestigationError, match="does not exist"):
        SQLiteReadOnlyInvestigator(db_path=tmp_path / "missing.db")
    with pytest.raises(SQLiteInvestigationError, match="not a file"):
        SQLiteReadOnlyInvestigator(db_path=tmp_path)

    # Invalid timeout or limit rejected cleanly.
    db_file = _create_seeded_db(tmp_path / "mwi.db")
    for bad_timeout in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(SQLiteInvestigationError, match="timeout_seconds"):
            SQLiteReadOnlyInvestigator(db_path=db_file, timeout_seconds=bad_timeout)  # type: ignore[arg-type]

    for bad_limit in (0, -5, True, "10"):
        with pytest.raises(SQLiteInvestigationError, match="limit"):
            SQLiteReadOnlyInvestigator(db_path=db_file, default_limit=bad_limit)  # type: ignore[arg-type]

    investigator = SQLiteReadOnlyInvestigator(db_path=db_file)

    # Unknown operation and unexpected kwargs rejected cleanly.
    with pytest.raises(SQLiteInvestigationError, match="Unsupported SQL operation"):
        investigator.run_query("SELECT * FROM payouts")
    with pytest.raises(SQLiteInvestigationError, match="Unexpected parameter"):
        investigator.run_query("employee_profile", emp_id="EMP-040", extra="bad")
    with pytest.raises(SQLiteInvestigationError, match="does not accept"):
        investigator.run_query("employee_profile", emp_id="EMP-040", limit=5)

    # SQL-injection-like ID does not match other rows or modify schema/data.
    sqli_res = investigator.creator_payouts("CR-208' OR '1'='1")
    assert sqli_res.rows == ()
    assert sqli_res.evidences == ()

    # Limit > MAX_SQL_LIMIT (100) clamps to 100.
    conn = sqlite3.connect(db_file)
    try:
        extra_payouts = [
            (
                f"PAY-X{i:03d}",
                "CR-301",
                1000.0,
                300.0,
                700.0,
                "PAID",
                None,
                "2026-09-01T00:00:00Z",
            )
            for i in range(110)
        ]
        conn.executemany(
            "INSERT INTO payouts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            extra_payouts,
        )
        conn.commit()
    finally:
        conn.close()

    clamped = investigator.creator_payouts("CR-301", limit=250)
    assert len(clamped.rows) == MAX_SQL_LIMIT == 100

    # Progress handler aborts queries when monotonic clock passes deadline.
    ticks = iter([100.0, 200.0])
    monkeypatch.setattr("app.retrieval.sqlite_store.time.monotonic", lambda: next(ticks, 200.0))
    monkeypatch.setattr("app.retrieval.sqlite_store._PROGRESS_HANDLER_STEP", 1)
    with pytest.raises(SQLiteInvestigationError, match="exceeded timeout"):
        investigator.unverified_paid_payouts()
