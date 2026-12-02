import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.ingestion.loaders.logs import LogLoadError, load_log_file
from app.schemas.evidence import Evidence, SourceType


def _dataset_logs_dir() -> Path | None:
    """Return external dataset logs directory only if readable on disk."""
    logs_dir = get_settings().resolved_dataset_dir / "logs"
    probe = logs_dir / "auth_access.log"
    try:
        with probe.open("rb") as fh:
            fh.read(1)
        return logs_dir
    except OSError:
        return None


def test_structured_auth_log_record(tmp_path: Path) -> None:
    """Structured [AUTH] line extracts timestamp, tag, KV fields, entities, and exact citation."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    log_path = logs_dir / "auth_access.log"
    raw_line = "2026-07-01T00:54:57Z [AUTH] emp_id=EMP-027 ip=10.42.7.42 method=GIT_SSH status=SUCCESS"
    log_path.write_text(raw_line + "\n", encoding="utf-8")

    records = load_log_file(log_path, dataset_dir=tmp_path)

    assert len(records) == 1
    ev = records[0]
    assert isinstance(ev, Evidence)
    assert ev.evidence_id == "log:auth_access.log:1"
    assert ev.source_type == SourceType.LOG
    assert ev.source_file == "logs/auth_access.log"
    assert ev.source_record_id == "L1"
    assert ev.citation == "[LOG: auth_access.log:1]"
    assert ev.timestamp_utc == datetime(2026, 7, 1, 0, 54, 57, tzinfo=timezone.utc)
    assert ev.content == raw_line
    assert ev.metadata["format"] == "log"
    assert ev.metadata["tag"] == "AUTH"
    assert ev.metadata["emp_id"] == "EMP-027"
    assert ev.metadata["ip"] == "10.42.7.42"
    assert ev.metadata["status"] == "SUCCESS"
    assert ev.metadata["fields"]["method"] == "GIT_SSH"
    assert ev.metadata["entity_ids"] == ["EMP-027"]


def test_prose_syslog_record_with_apostrophe_does_not_fail(tmp_path: Path) -> None:
    """Prose/syslog-style lines without KV fields still produce valid Evidence records."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    log_path = logs_dir / "rtmp_ingest.log"
    raw_line = (
        "2026-07-01T00:10:44Z ingest-bom-01 hls-packager[3925]: "
        "Creator CR-173's stream aligned 2000ms keyframe boundary cleanly."
    )
    log_path.write_text(raw_line + "\n", encoding="utf-8")

    records = load_log_file(log_path, dataset_dir=tmp_path)

    assert len(records) == 1
    ev = records[0]
    assert ev.citation == "[LOG: rtmp_ingest.log:1]"
    assert ev.content == raw_line
    assert ev.metadata["fields"] == {}
    assert ev.metadata["entity_ids"] == ["CR-173"]


def test_quoted_kv_values_with_spaces_preserved(tmp_path: Path) -> None:
    """Quoted key=value fields containing spaces are parsed intact."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    mod_path = logs_dir / "moderation_audit.log"
    mod_path.write_text(
        "\n".join(
            [
                '2026-07-05T10:06:08Z [AUDIT] actor=EMP-010 action=DMCA_STRIKE_LOGGED target=CR-125 strike_id=STR-023 claimant="Delta Wave Publishing"',
                '2026-11-14T21:14:02Z [ERROR] node=ingest-bom-03 event=ERR_DROP_CONN creator_id=CR-409 msg="Connection reset by peer (OOM)"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = load_log_file(mod_path, dataset_dir=tmp_path)

    assert len(records) == 2
    first, second = records
    assert first.metadata["tag"] == "AUDIT"
    assert first.metadata["fields"]["claimant"] == "Delta Wave Publishing"
    assert first.metadata["actor"] == "EMP-010"
    assert first.metadata["entity_ids"] == ["CR-125", "EMP-010", "STR-023"]

    assert second.metadata["tag"] == "ERROR"
    assert second.metadata["severity"] == "ERROR"
    assert second.metadata["fields"]["msg"] == "Connection reset by peer (OOM)"
    assert second.metadata["creator_id"] == "CR-409"


@pytest.mark.parametrize("entity_id", ["VWR-123", "PGW-123"])
def test_entity_id_extraction_for_viewer_and_gateway_ids(
    tmp_path: Path,
    entity_id: str,
) -> None:
    """Entity extraction recognizes VWR-* and PGW-* identifiers in log lines."""
    log_path = tmp_path / "entities.log"
    log_path.write_text(
        f"2026-07-01T00:00:00Z [INFO] ref={entity_id} status=OK\n",
        encoding="utf-8",
    )

    records = load_log_file(log_path, dataset_dir=tmp_path)

    assert len(records) == 1
    assert entity_id in records[0].metadata["entity_ids"]


def test_jsonl_nested_fields_and_blank_line_numbers(tmp_path: Path) -> None:
    """JSONL (.json/.jsonl) preserves nested fields and skips blank lines without shifting line numbers."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    jsonl_path = logs_dir / "cloud_acl_audit.json"

    line1 = json.dumps(
        {
            "timestamp_utc": "2026-07-01T00:20:05Z",
            "actor_ip": "10.42.7.24",
            "resource": "s3://mwi-bucket/object.tar.gz",
            "action": "GET_OBJECT",
            "status": "SUCCESS",
            "details": {"actor": "EMP-007", "policy": {"vpc_only": True}},
        }
    )
    line3 = json.dumps(
        {
            "timestamp_utc": "2026-07-01T05:50:05+05:30",
            "actor_ip": "10.42.7.25",
            "resource": "s3://mwi-bucket/secret",
            "action": "PUT_BUCKET_ACL",
            "status": "DENIED",
            "details": "Blocked public ACL attempt by EMP-087",
        }
    )
    jsonl_path.write_text(f"{line1}\n\n{line3}\n", encoding="utf-8")

    records = load_log_file(jsonl_path, dataset_dir=tmp_path)

    assert len(records) == 2
    r1, r3 = records

    assert r1.evidence_id == "log:cloud_acl_audit.json:1"
    assert r1.source_record_id == "L1"
    assert r1.citation == "[LOG: cloud_acl_audit.json:1]"
    assert r1.metadata["format"] == "jsonl"
    assert r1.metadata["line_number"] == 1
    assert r1.metadata["details"] == {"actor": "EMP-007", "policy": {"vpc_only": True}}
    assert r1.metadata["record"]["details"]["policy"]["vpc_only"] is True
    assert '"vpc_only": true' in r1.content

    # Line 2 was blank; line 3 keeps exact physical line number 3 and normalizes +05:30 -> UTC.
    assert r3.evidence_id == "log:cloud_acl_audit.json:3"
    assert r3.source_record_id == "L3"
    assert r3.citation == "[LOG: cloud_acl_audit.json:3]"
    assert r3.metadata["line_number"] == 3
    assert r3.timestamp_utc == datetime(2026, 7, 1, 0, 20, 5, tzinfo=timezone.utc)
    assert "timestamp_utc: 2026-07-01T00:20:05Z" in r3.content
    assert r3.metadata["entity_ids"] == ["EMP-087"]


def test_jsonl_reserved_keys_preserved_in_record_without_clobbering_loader_metadata(
    tmp_path: Path,
) -> None:
    """JSONL records with filename/line_number/format keys keep originals in metadata['record']."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    jsonl_path = logs_dir / "audit_events.jsonl"
    jsonl_path.write_text(
        "\n"
        + json.dumps(
            {
                "timestamp_utc": "2026-07-01T00:20:05Z",
                "filename": "inner_payload.txt",
                "line_number": 999,
                "format": "custom-inner",
                "action": "READ_CONFIG",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    records = load_log_file(jsonl_path, dataset_dir=tmp_path)

    assert len(records) == 1
    ev = records[0]
    assert ev.metadata["filename"] == "audit_events.jsonl"
    assert ev.metadata["line_number"] == 2
    assert ev.metadata["format"] == "jsonl"
    assert ev.metadata["record"]["filename"] == "inner_payload.txt"
    assert ev.metadata["record"]["line_number"] == 999
    assert ev.metadata["record"]["format"] == "custom-inner"
    assert ev.metadata["action"] == "READ_CONFIG"


def test_blank_lines_in_plain_log_preserve_line_numbers_and_determinism(tmp_path: Path) -> None:
    """Blank lines in .log files are skipped without shifting physical line numbers."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    log_path = logs_dir / "app.log"
    log_path.write_text(
        "\n2026-07-01T00:00:00Z first line\n   \n2026-07-01T05:35:00+05:30 fourth line\n",
        encoding="utf-8",
    )

    first = load_log_file(log_path, dataset_dir=tmp_path)
    second = load_log_file(log_path, dataset_dir=tmp_path)

    assert [(r.evidence_id, r.citation, r.source_record_id) for r in first] == [
        ("log:app.log:2", "[LOG: app.log:2]", "L2"),
        ("log:app.log:4", "[LOG: app.log:4]", "L4"),
    ]
    assert first[1].timestamp_utc == datetime(2026, 7, 1, 0, 5, 0, tzinfo=timezone.utc)
    assert [(r.evidence_id, r.citation) for r in first] == [
        (r.evidence_id, r.citation) for r in second
    ]


@pytest.mark.parametrize(
    "bad_line",
    [
        "2026-07-01T00:54:57 [AUTH] emp_id=EMP-001",  # naive timestamp
        "1700000000 [AUTH] emp_id=EMP-001",           # numeric Unix timestamp
        "not-a-ts [AUTH] emp_id=EMP-001",
        "2026-07-01T00:54:57Z",                       # timestamp only, no body
    ],
)
def test_invalid_plain_log_timestamps_and_lines_rejected(tmp_path: Path, bad_line: str) -> None:
    """Naive, numeric, or malformed timestamps in .log files raise LogLoadError."""
    log_path = tmp_path / "bad.log"
    log_path.write_text(bad_line + "\n", encoding="utf-8")
    with pytest.raises(LogLoadError, match="bad.log:1"):
        load_log_file(log_path, dataset_dir=tmp_path)


@pytest.mark.parametrize(
    "bad_jsonl_line",
    [
        "{not valid json",
        '["an", "array"]',
        '"a scalar string"',
        "12345",
        json.dumps({"action": "GET_OBJECT"}),  # missing timestamp_utc
        json.dumps({"timestamp_utc": "2026-07-01T00:20:05"}),  # naive
        json.dumps({"timestamp_utc": 1700000000}),             # numeric int
        json.dumps({"timestamp_utc": "1700000000"}),           # numeric str
    ],
)
def test_invalid_jsonl_lines_rejected(tmp_path: Path, bad_jsonl_line: str) -> None:
    """Invalid JSON, non-object JSON, and missing/invalid timestamps raise LogLoadError."""
    jsonl_path = tmp_path / "bad.jsonl"
    jsonl_path.write_text(bad_jsonl_line + "\n", encoding="utf-8")
    with pytest.raises(LogLoadError, match="bad.jsonl:1"):
        load_log_file(jsonl_path, dataset_dir=tmp_path)


def test_file_level_validation_and_empty_files(tmp_path: Path) -> None:
    """Missing, non-file, unsupported extension, invalid UTF-8, and empty files behave properly."""
    with pytest.raises(LogLoadError, match="does not exist"):
        load_log_file(tmp_path / "missing.log")

    subdir = tmp_path / "dir.log"
    subdir.mkdir()
    with pytest.raises(LogLoadError, match="not a file"):
        load_log_file(subdir)

    csv_file = tmp_path / "events.csv"
    csv_file.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(LogLoadError, match="Unsupported"):
        load_log_file(csv_file)

    bad_utf8 = tmp_path / "bad_bytes.log"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(LogLoadError, match="UTF-8"):
        load_log_file(bad_utf8)

    empty_log = tmp_path / "empty.log"
    empty_log.write_text("\n   \n", encoding="utf-8")
    assert load_log_file(empty_log, dataset_dir=tmp_path) == []

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("", encoding="utf-8")
    assert load_log_file(empty_jsonl, dataset_dir=tmp_path) == []


def test_external_dataset_logs_and_acl_integration() -> None:
    """Optional integration test: load all 3 .log files and cloud_acl_audit.json."""
    logs_dir = _dataset_logs_dir()
    if logs_dir is None:
        pytest.skip("External dataset not present or inaccessible in current environment")

    dataset_root = logs_dir.parent
    expected_counts = {
        "auth_access.log": 5000,
        "moderation_audit.log": 5000,
        "rtmp_ingest.log": 10000,
        "cloud_acl_audit.json": 8000,
    }

    for filename, expected_count in expected_counts.items():
        records = load_log_file(logs_dir / filename, dataset_dir=dataset_root)
        assert len(records) == expected_count
        assert records[0].citation == f"[LOG: {filename}:1]"
        assert records[-1].citation == f"[LOG: {filename}:{expected_count}]"
        assert all(isinstance(r, Evidence) for r in records)
        assert all(r.source_type == SourceType.LOG for r in records)
        assert all(r.source_file == f"logs/{filename}" for r in records)
        assert all(
            r.timestamp_utc is not None and r.timestamp_utc.tzinfo == timezone.utc
            for r in records
        )
