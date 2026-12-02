import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.core.config import Settings
from app.retrieval import (
    MAX_LOG_LIMIT,
    BucketExposureResult,
    LogInvestigationError,
    LogInvestigator,
    LogQueryResult,
)
from app.retrieval.log_search import _slice_and_dedupe
from app.schemas.evidence import SourceType


def _write_jsonl(path: Path, lines: list[str | dict[str, object]]) -> None:
    rendered = [
        item if isinstance(item, str) else json.dumps(item)
        for item in lines
    ]
    path.write_text("\n".join(rendered) + "\n", encoding="utf-8")


def _create_synthetic_logs(root: Path) -> Path:
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Physical lines 1..10 including a blank line at line 3 to verify exact 1-based line numbers.
    acl_lines: list[str | dict[str, object]] = [
        # Line 1: authorized GET_OBJECT on another bucket (must NOT count as anonymous)
        {
            "timestamp_utc": "2026-11-10T10:00:00Z",
            "actor_ip": "10.42.7.24",
            "resource": "s3://mwi-thumbnails-cdn-01/artifacts/build.tar.gz",
            "action": "GET_OBJECT",
            "status": "SUCCESS",
            "details": "Authorized GET_OBJECT request executed by EMP-007 under VPC policy",
        },
        # Line 2: authorized GET_OBJECT on staging bucket (must NOT count as anonymous)
        {
            "timestamp_utc": "2026-11-10T11:00:00Z",
            "actor_ip": "10.42.8.87",
            "resource": "s3://mwi-staging-webrtc-sdk-01/webrtc_sdk_v3_internal.tar.gz",
            "action": "GET_OBJECT",
            "status": "SUCCESS",
            "details": "Authorized GET_OBJECT request executed by EMP-087 under VPC policy",
        },
        # Line 3: blank line
        "",
        # Line 4: public-read ACL exposure event
        {
            "timestamp_utc": "2026-11-10T14:22:18Z",
            "actor_ip": "10.42.8.87",
            "resource": "s3://mwi-staging-webrtc-sdk-01",
            "action": "PUT_BUCKET_ACL",
            "status": "SUCCESS",
            "details": "ACL changed from private to public-read",
        },
        # Line 5: anonymous GET_OBJECT for file A from IP1
        {
            "timestamp_utc": "2026-11-11T08:00:00Z",
            "actor_ip": "198.51.100.77",
            "resource": "s3://mwi-staging-webrtc-sdk-01/webrtc_sdk_v3_internal.tar.gz",
            "action": "GET_OBJECT",
            "status": "SUCCESS",
            "details": "Anonymous external HTTP GET transfer (bytes=1024)",
        },
        # Line 6: anonymous GET_OBJECT for file A from IP2
        {
            "timestamp_utc": "2026-11-11T09:00:00Z",
            "actor_ip": "203.0.113.9",
            "resource": "s3://mwi-staging-webrtc-sdk-01/webrtc_sdk_v3_internal.tar.gz",
            "action": "GET_OBJECT",
            "status": "SUCCESS",
            "details": "Anonymous external HTTP GET transfer (bytes=1024)",
        },
        # Line 7: anonymous GET_OBJECT for file B from IP1
        {
            "timestamp_utc": "2026-11-11T10:00:00Z",
            "actor_ip": "198.51.100.77",
            "resource": "s3://mwi-staging-webrtc-sdk-01/nested/payout_ledger_q3_2026.csv",
            "action": "GET_OBJECT",
            "status": "SUCCESS",
            "details": "Anonymous external HTTP GET transfer (bytes=2048)",
        },
        # Line 8: denied anonymous attempt (status != SUCCESS, must NOT count)
        {
            "timestamp_utc": "2026-11-11T10:30:00Z",
            "actor_ip": "198.51.100.77",
            "resource": "s3://mwi-staging-webrtc-sdk-01/secret.csv",
            "action": "GET_OBJECT",
            "status": "DENIED",
            "details": "Anonymous external HTTP GET transfer denied",
        },
        # Line 9: remediation restoring private ACL
        {
            "timestamp_utc": "2026-11-12T14:25:00Z",
            "actor_ip": "10.42.4.15",
            "resource": "s3://mwi-staging-webrtc-sdk-01",
            "action": "PUT_BUCKET_ACL",
            "status": "SUCCESS",
            "details": "ACL restored to private by EMP-015 (remediation for INC-2026-019)",
        },
    ]
    _write_jsonl(logs_dir / "cloud_acl_audit.json", acl_lines)

    (logs_dir / "auth_access.log").write_text(
        "\n".join(
            [
                "2026-11-10T14:00:00Z [AUTH] emp_id=EMP-015 ip=10.42.4.15 method=VPN_SSO status=SUCCESS",
                "2026-11-10T14:05:00Z [AUTH] emp_id=EMP-0150 ip=10.42.4.150 method=VPN_SSO status=SUCCESS",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return logs_dir


def test_public_bucket_exposure_summary_detections_aggregations_and_citations(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "mwi_dataset"
    _create_synthetic_logs(dataset_root)
    settings = Settings(_env_file=None, dataset_dir=dataset_root)

    investigator = LogInvestigator(settings=settings)
    summary = investigator.public_bucket_exposure_summary()

    assert isinstance(summary, BucketExposureResult)
    assert summary.query_name == "public_bucket_exposure_summary"
    assert summary.target_bucket == "s3://mwi-staging-webrtc-sdk-01"
    assert summary.anonymous_download_count == 3
    assert summary.total_matches == 5

    # Exposure event at physical line 4 and remediation event at physical line 9.
    assert len(summary.exposure_events) == 1
    assert summary.exposure_events[0]["line_number"] == 4
    assert summary.exposure_events[0]["citation"] == "[LOG: cloud_acl_audit.json:4]"
    assert summary.exposure_events[0]["bucket"] == "mwi-staging-webrtc-sdk-01"
    assert summary.exposure_events[0]["object_key"] is None

    assert len(summary.remediation_events) == 1
    assert summary.remediation_events[0]["line_number"] == 9
    assert summary.remediation_events[0]["citation"] == "[LOG: cloud_acl_audit.json:9]"

    # Per-object & per-IP aggregates exclude authorized and denied GET_OBJECT events.
    assert summary.counts_by_object_key == {
        "webrtc_sdk_v3_internal.tar.gz": 2,
        "nested/payout_ledger_q3_2026.csv": 1,
    }
    assert summary.counts_by_bucket == {"mwi-staging-webrtc-sdk-01": 5}
    assert summary.counts_by_actor_ip == {
        "10.42.8.87": 1,
        "198.51.100.77": 2,
        "203.0.113.9": 1,
        "10.42.4.15": 1,
    }
    assert summary.counts_by_action == {"PUT_BUCKET_ACL": 2, "GET_OBJECT": 3}

    # Check Evidence provenance preservation from load_log_file.
    ev_by_id = {ev.evidence_id: ev for ev in summary.evidences}
    assert ev_by_id["log:cloud_acl_audit.json:4"].source_type == SourceType.LOG
    assert ev_by_id["log:cloud_acl_audit.json:4"].source_record_id == "L4"
    assert ev_by_id["log:cloud_acl_audit.json:4"].citation == "[LOG: cloud_acl_audit.json:4]"
    assert ev_by_id["log:cloud_acl_audit.json:4"].timestamp_utc == datetime(
        2026, 11, 10, 14, 22, 18, tzinfo=timezone.utc
    )


def test_cloud_acl_events_and_limit_preserves_full_aggregates(tmp_path: Path) -> None:
    logs_dir = _create_synthetic_logs(tmp_path / "mwi_dataset")
    investigator = LogInvestigator(logs_dir=logs_dir)

    # Filtered query with small limit truncates returned records/evidences while preserving totals.
    anon = investigator.cloud_acl_events(
        action="GET_OBJECT",
        bucket="s3://mwi-staging-webrtc-sdk-01",
        anonymous_only=True,
        limit=2,
    )
    assert isinstance(anon, LogQueryResult)
    assert anon.total_matches == 4  # includes DENIED at line 8 when status isn't filtered
    assert len(anon.records) == 2
    assert len(anon.evidences) == 2
    assert anon.counts_by_object_key == {
        "webrtc_sdk_v3_internal.tar.gz": 2,
        "nested/payout_ledger_q3_2026.csv": 1,
        "secret.csv": 1,
    }
    assert anon.counts_by_actor_ip == {"198.51.100.77": 3, "203.0.113.9": 1}

    # Public summary also preserves full aggregates when limit is small.
    limited_summary = investigator.public_bucket_exposure_summary(limit=2)
    assert limited_summary.anonymous_download_count == 3
    assert limited_summary.total_matches == 5
    assert len(limited_summary.records) == 2
    assert len(limited_summary.evidences) == 2

    # Actor IP filter narrows down cleanly.
    ip_filtered = investigator.cloud_acl_events(actor_ip="203.0.113.9")
    assert ip_filtered.total_matches == 1
    assert ip_filtered.records[0]["citation"] == "[LOG: cloud_acl_audit.json:6]"


def test_entity_and_ip_exact_token_lookup_and_deduplication(tmp_path: Path) -> None:
    logs_dir = _create_synthetic_logs(tmp_path / "mwi_dataset")
    investigator = LogInvestigator(logs_dir=logs_dir)

    # EMP-015 matches remediation in cloud_acl_audit.json:9 and auth_access.log:1, NOT EMP-0150!
    emp_res = investigator.log_events_by_entity("EMP-015")
    assert emp_res.total_matches == 2
    citations = {rec["citation"] for rec in emp_res.records}
    assert citations == {"[LOG: auth_access.log:1]", "[LOG: cloud_acl_audit.json:9]"}

    # IP exact-token lookup matches 10.42.4.15 without matching 10.42.4.150.
    ip_res = investigator.log_events_by_entity("10.42.4.15")
    assert ip_res.total_matches == 2
    assert {rec["citation"] for rec in ip_res.records} == {
        "[LOG: auth_access.log:1]",
        "[LOG: cloud_acl_audit.json:9]",
    }

    # Optional log_filename restricts search to one supported audit file.
    scoped = investigator.log_events_by_entity("EMP-015", log_filename="auth_access.log")
    assert scoped.total_matches == 1
    assert scoped.records[0]["citation"] == "[LOG: auth_access.log:1]"

    # Deduplication by evidence_id preserves first occurrence.
    ev = scoped.evidences[0]
    rec = scoped.records[0]
    dedup_records, dedup_evidences = _slice_and_dedupe([(ev, rec), (ev, rec)], limit=10)
    assert len(dedup_records) == 1
    assert len(dedup_evidences) == 1


def test_validation_malformed_jsonl_missing_paths_and_limit_clamping(tmp_path: Path) -> None:
    # Missing directory rejected cleanly.
    with pytest.raises(LogInvestigationError, match="does not exist"):
        LogInvestigator(logs_dir=tmp_path / "missing_logs")

    # Non-directory logs path rejected cleanly.
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(LogInvestigationError, match="not a directory"):
        LogInvestigator(logs_dir=file_path)

    logs_dir = _create_synthetic_logs(tmp_path / "mwi_dataset")
    investigator = LogInvestigator(logs_dir=logs_dir)

    # Unsupported filenames and path traversal rejected cleanly.
    for bad_file in ("../secret.json", "gifting_events.csv", "unknown.log", ""):
        with pytest.raises(LogInvestigationError):
            investigator.log_events_by_entity("EMP-015", log_filename=bad_file)

    # Invalid limits, blank tokens, and bad buckets rejected cleanly.
    for bad_limit in (0, -2, True, "5"):
        with pytest.raises(LogInvestigationError, match="limit"):
            investigator.cloud_acl_events(limit=bad_limit)  # type: ignore[arg-type]

    with pytest.raises(LogInvestigationError, match="non-empty"):
        investigator.log_events_by_entity("   ")
    with pytest.raises(LogInvestigationError, match="single non-whitespace token"):
        investigator.log_events_by_entity("EMP-015 EMP-040")
    with pytest.raises(LogInvestigationError, match="Invalid S3 bucket"):
        investigator.cloud_acl_events(bucket="s3://bucket/with/object")

    # Limit > MAX_LOG_LIMIT clamps cleanly to 100.
    many_logs_dir = tmp_path / "many" / "logs"
    many_logs_dir.mkdir(parents=True)
    many_rows = [
        {
            "timestamp_utc": "2026-11-11T08:00:00Z",
            "actor_ip": "198.51.100.77",
            "resource": f"s3://mwi-staging-webrtc-sdk-01/file_{i}.csv",
            "action": "GET_OBJECT",
            "status": "SUCCESS",
            "details": "Anonymous external HTTP GET transfer",
        }
        for i in range(110)
    ]
    _write_jsonl(many_logs_dir / "cloud_acl_audit.json", many_rows)
    clamped = LogInvestigator(logs_dir=many_logs_dir).public_bucket_exposure_summary(limit=250)
    assert clamped.anonymous_download_count == 110
    assert len(clamped.records) == MAX_LOG_LIMIT == 100
    assert len(clamped.evidences) == MAX_LOG_LIMIT == 100

    # Malformed JSONL raises LogInvestigationError cleanly without fabricating records.
    bad_logs_dir = tmp_path / "bad_jsonl" / "logs"
    bad_logs_dir.mkdir(parents=True)
    (bad_logs_dir / "cloud_acl_audit.json").write_text("{not-valid-json\n", encoding="utf-8")
    with pytest.raises(LogInvestigationError, match="Invalid JSON"):
        LogInvestigator(logs_dir=bad_logs_dir).public_bucket_exposure_summary()

    # Missing cloud_acl_audit.json raises LogInvestigationError.
    empty_logs_dir = tmp_path / "empty" / "logs"
    empty_logs_dir.mkdir(parents=True)
    with pytest.raises(LogInvestigationError, match="does not exist"):
        LogInvestigator(logs_dir=empty_logs_dir).public_bucket_exposure_summary()
