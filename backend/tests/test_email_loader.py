import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.ingestion.loaders.emails import EmailLoadError, load_emails
from app.schemas.evidence import Evidence, SourceType


def _dataset_emails_dir() -> Path | None:
    """Return external dataset emails directory only if readable on disk."""
    emails_dir = get_settings().resolved_dataset_dir / "emails"
    emails_file = emails_dir / "emails.json"
    try:
        with emails_file.open("rb") as fh:
            fh.read(1)
        return emails_dir
    except OSError:
        return None


def _email_dict(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "email_id": "EM-0001",
        "thread_id": "THR-0001",
        "timestamp_utc": "2026-07-02T09:00:00Z",
        "sender": "siddharth.kapoor@mwi.in",
        "recipients": ["divya.tiwari@mwi.in"],
        "cc": [],
        "subject": "Q3 Onboarding Kickoff",
        "body": "Please review Q3 partner onboarding milestones.",
        "attachments": [],
    }
    record.update(overrides)
    return record


def _write_emails(tmp_path: Path, payload: object) -> Path:
    emails_dir = tmp_path / "emails"
    emails_dir.mkdir(parents=True, exist_ok=True)
    emails_file = emails_dir / "emails.json"
    emails_file.write_text(json.dumps(payload), encoding="utf-8")
    return emails_file


def test_load_plain_email_without_cc_or_attachments(tmp_path: Path) -> None:
    """Plain email maps cleanly without CC or Attachments lines in content."""
    emails_file = _write_emails(tmp_path, [_email_dict()])

    records = load_emails(emails_file)

    assert len(records) == 1
    ev = records[0]
    assert isinstance(ev, Evidence)
    assert ev.source_type == SourceType.EMAIL
    assert ev.source_file == "emails/emails.json"
    assert ev.source_record_id == "EM-0001"
    assert ev.evidence_id == "email:EM-0001"
    assert ev.citation == "[EMAIL: EM-0001]"
    assert ev.timestamp_utc == datetime(2026, 7, 2, 9, 0, tzinfo=timezone.utc)

    assert "Subject: Q3 Onboarding Kickoff" in ev.content
    assert "From: siddharth.kapoor@mwi.in" in ev.content
    assert "To: divya.tiwari@mwi.in" in ev.content
    assert "CC:" not in ev.content
    assert "Attachments:" not in ev.content
    assert "Thread ID: THR-0001" in ev.content
    assert "Timestamp (UTC): 2026-07-02T09:00:00Z" in ev.content
    assert "Please review Q3 partner onboarding milestones." in ev.content

    assert ev.metadata == {
        "email_id": "EM-0001",
        "thread_id": "THR-0001",
        "sender": "siddharth.kapoor@mwi.in",
        "recipients": ["divya.tiwari@mwi.in"],
        "cc": [],
        "subject": "Q3 Onboarding Kickoff",
        "attachments": [],
    }


def test_load_email_with_populated_cc(tmp_path: Path) -> None:
    """Populated CC addresses appear in content and metadata."""
    emails_file = _write_emails(
        tmp_path,
        [_email_dict(cc=["sanjana.mahajan@mwi.in", "divya.chopra@mwi.in"])],
    )

    records = load_emails(emails_file)

    assert len(records) == 1
    ev = records[0]
    assert "CC: sanjana.mahajan@mwi.in, divya.chopra@mwi.in" in ev.content
    assert ev.metadata["cc"] == ["sanjana.mahajan@mwi.in", "divya.chopra@mwi.in"]


def test_load_email_with_attachment_and_ignore_orphans(tmp_path: Path) -> None:
    """Referenced attachment emits Attachment Evidence after parent email; orphans are ignored."""
    emails_file = _write_emails(
        tmp_path,
        [
            _email_dict(
                email_id="EM-0018",
                thread_id="THR-0006",
                timestamp_utc="2026-10-22T11:15:00Z",
                sender="legal@apexaudiogroup.com",
                recipients=["dmca@mwi.in"],
                cc=["amrita.mahajan@mwi.in"],
                subject="FORMAL DMCA NOTICE",
                body="See attached takedown notice.",
                attachments=["notice.txt"],
            )
        ],
    )
    att_dir = tmp_path / "emails" / "attachments"
    att_dir.mkdir(parents=True)
    (att_dir / "notice.txt").write_text("Notice Ref: AAG-01\nCreator: CR-512\n", encoding="utf-8")
    (att_dir / "orphan_unreferenced.txt").write_text("Should not be ingested", encoding="utf-8")

    records = load_emails(emails_file)

    assert len(records) == 2
    email_ev, att_ev = records

    assert email_ev.source_type == SourceType.EMAIL
    assert "Attachments: notice.txt" in email_ev.content

    assert isinstance(att_ev, Evidence)
    assert att_ev.source_type == SourceType.EMAIL_ATTACHMENT
    assert att_ev.source_file == "emails/attachments/notice.txt"
    assert att_ev.source_record_id == "EM-0018:notice.txt"
    assert att_ev.evidence_id == "email_attachment:EM-0018:notice.txt"
    assert att_ev.citation == "[EMAIL: EM-0018]"
    assert att_ev.timestamp_utc == datetime(2026, 10, 22, 11, 15, tzinfo=timezone.utc)

    assert "Parent Email: EM-0018" in att_ev.content
    assert "Thread ID: THR-0006" in att_ev.content
    assert "Subject: FORMAL DMCA NOTICE" in att_ev.content
    assert "From: legal@apexaudiogroup.com" in att_ev.content
    assert "To: dmca@mwi.in" in att_ev.content
    assert "Timestamp (UTC): 2026-10-22T11:15:00Z" in att_ev.content
    assert "Attachment: notice.txt" in att_ev.content
    assert att_ev.content.endswith("Notice Ref: AAG-01\nCreator: CR-512\n")

    assert att_ev.metadata == {
        "filename": "notice.txt",
        "parent_email_id": "EM-0018",
        "thread_id": "THR-0006",
        "sender": "legal@apexaudiogroup.com",
        "recipients": ["dmca@mwi.in"],
        "cc": ["amrita.mahajan@mwi.in"],
        "subject": "FORMAL DMCA NOTICE",
        "line_count": 2,
    }


def test_multiple_emails_same_thread_ordering_and_determinism(tmp_path: Path) -> None:
    """Preserve original email order, shared thread_id, and deterministic IDs/citations."""
    emails_file = _write_emails(
        tmp_path,
        [
            _email_dict(email_id="EM-0010", thread_id="THR-0003", subject="Incident Start"),
            _email_dict(email_id="EM-0011", thread_id="THR-0003", subject="Re: Incident Start"),
        ],
    )

    first = load_emails(emails_file)
    second = load_emails(emails_file)

    assert [e.source_record_id for e in first] == ["EM-0010", "EM-0011"]
    assert all(e.metadata["thread_id"] == "THR-0003" for e in first)
    assert [(e.evidence_id, e.citation) for e in first] == [
        (e.evidence_id, e.citation) for e in second
    ]


def test_timestamp_utc_normalization_from_non_utc_offset(tmp_path: Path) -> None:
    """Aware non-UTC ISO-8601 timestamps normalize cleanly to UTC."""
    emails_file = _write_emails(
        tmp_path,
        [_email_dict(timestamp_utc="2026-10-14T14:45:00+05:30")],
    )

    records = load_emails(emails_file)

    assert len(records) == 1
    assert records[0].timestamp_utc == datetime(2026, 10, 14, 9, 15, tzinfo=timezone.utc)
    assert "Timestamp (UTC): 2026-10-14T09:15:00Z" in records[0].content


@pytest.mark.parametrize(
    "bad_ts",
    [
        "2026-10-14T09:15:00",  # naive string
        1700000000,             # numeric Unix int
        "1700000000",           # numeric string
        "not-a-timestamp",
    ],
)
def test_invalid_timestamps_raise_email_load_error(tmp_path: Path, bad_ts: object) -> None:
    """Naive, numeric, or invalid timestamps raise EmailLoadError."""
    emails_file = _write_emails(tmp_path, [_email_dict(timestamp_utc=bad_ts)])
    with pytest.raises(EmailLoadError):
        load_emails(emails_file)


def test_validation_errors_on_json_and_fields(tmp_path: Path) -> None:
    """Malformed JSON, non-list root, missing fields, duplicate IDs, and bad lists fail clearly."""
    with pytest.raises(EmailLoadError, match="does not exist"):
        load_emails(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(EmailLoadError, match="Malformed JSON"):
        load_emails(bad_json)

    not_list = _write_emails(tmp_path, {"email_id": "EM-0001"})
    with pytest.raises(EmailLoadError, match="root list"):
        load_emails(not_list)

    missing_field = _email_dict()
    del missing_field["subject"]
    with pytest.raises(EmailLoadError, match="missing required fields"):
        load_emails(_write_emails(tmp_path, [missing_field]))

    dup_ids = _write_emails(
        tmp_path,
        [_email_dict(email_id="EM-0001"), _email_dict(email_id="EM-0001")],
    )
    with pytest.raises(EmailLoadError, match="Duplicate email_id"):
        load_emails(dup_ids)

    bad_recipients = _write_emails(tmp_path, [_email_dict(recipients="a@mwi.in")])
    with pytest.raises(EmailLoadError, match="must be a list"):
        load_emails(bad_recipients)

    bad_cc_entry = _write_emails(tmp_path, [_email_dict(cc=[123])])
    with pytest.raises(EmailLoadError, match="Invalid string entry"):
        load_emails(bad_cc_entry)


@pytest.mark.parametrize(
    "unsafe_name",
    [
        "../secret.txt",
        "/etc/passwd",
        "subdir/file.txt",
        "sub\\file.txt",
        "..",
    ],
)
def test_unsafe_attachment_filenames_rejected(tmp_path: Path, unsafe_name: str) -> None:
    """Path traversal and directory-escaping attachment names must be rejected."""
    att_dir = tmp_path / "emails" / "attachments"
    att_dir.mkdir(parents=True)
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    emails_file = _write_emails(tmp_path, [_email_dict(attachments=[unsafe_name])])

    with pytest.raises(EmailLoadError, match="Unsafe attachment filename"):
        load_emails(emails_file, attachments_dir=att_dir)


def test_duplicate_missing_and_invalid_utf8_attachments(tmp_path: Path) -> None:
    """Duplicate attachment refs, missing files, and invalid UTF-8 raise EmailLoadError."""
    att_dir = tmp_path / "emails" / "attachments"
    att_dir.mkdir(parents=True)

    dup_att = _write_emails(tmp_path, [_email_dict(attachments=["a.txt", "a.txt"])])
    (att_dir / "a.txt").write_text("ok", encoding="utf-8")
    with pytest.raises(EmailLoadError, match="Duplicate attachment reference"):
        load_emails(dup_att, attachments_dir=att_dir)

    missing_att = _write_emails(tmp_path, [_email_dict(attachments=["missing.txt"])])
    with pytest.raises(EmailLoadError, match="Missing attachment file"):
        load_emails(missing_att, attachments_dir=att_dir)

    (att_dir / "bad_bytes.txt").write_bytes(b"\xff\xfe\x00\x80")
    bad_utf8 = _write_emails(tmp_path, [_email_dict(attachments=["bad_bytes.txt"])])
    with pytest.raises(EmailLoadError, match="UTF-8"):
        load_emails(bad_utf8, attachments_dir=att_dir)


def test_empty_attachment_and_line_count_preservation(tmp_path: Path) -> None:
    """Empty attachments and trailing-newline attachments preserve exact content and line_count."""
    att_dir = tmp_path / "emails" / "attachments"
    att_dir.mkdir(parents=True)
    (att_dir / "empty.txt").write_text("", encoding="utf-8")
    (att_dir / "single_trailing_nl.txt").write_text("Line 1\nLine 2\n", encoding="utf-8")
    (att_dir / "double_trailing_nl.txt").write_text("Line 1\nLine 2\n\n", encoding="utf-8")

    emails_file = _write_emails(
        tmp_path,
        [
            _email_dict(email_id="EM-0100", attachments=["empty.txt"]),
            _email_dict(email_id="EM-0101", attachments=["single_trailing_nl.txt"]),
            _email_dict(email_id="EM-0102", attachments=["double_trailing_nl.txt"]),
        ],
    )

    records = load_emails(emails_file, attachments_dir=att_dir)
    assert len(records) == 6

    empty_att = records[1]
    assert empty_att.metadata["line_count"] == 0
    assert empty_att.content.endswith("Attachment: empty.txt")

    single_nl_att = records[3]
    assert single_nl_att.metadata["line_count"] == 2
    assert single_nl_att.content.endswith("\n\nLine 1\nLine 2\n")

    double_nl_att = records[5]
    assert double_nl_att.metadata["line_count"] == 3
    assert double_nl_att.content.endswith("\n\nLine 1\nLine 2\n\n")


def test_symlink_escaping_attachments_dir_rejected(tmp_path: Path) -> None:
    """Symlink inside attachments dir pointing outside must be rejected."""
    att_dir = tmp_path / "emails" / "attachments"
    att_dir.mkdir(parents=True)
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("sensitive", encoding="utf-8")

    symlink_path = att_dir / "linked.txt"
    try:
        symlink_path.symlink_to(outside_file)
    except OSError:
        pytest.skip("Symlink creation unsupported in current environment")

    emails_file = _write_emails(tmp_path, [_email_dict(attachments=["linked.txt"])])
    with pytest.raises(EmailLoadError, match="escapes attachments directory"):
        load_emails(emails_file, attachments_dir=att_dir)


@pytest.mark.parametrize("blank_value", ["", "   "])
@pytest.mark.parametrize("field_name", ["sender", "thread_id", "subject", "body"])
def test_blank_required_email_fields_rejected(
    tmp_path: Path,
    field_name: str,
    blank_value: str,
) -> None:
    """Blank or whitespace-only sender, thread_id, subject, or body raises EmailLoadError."""
    emails_file = _write_emails(tmp_path, [_email_dict(**{field_name: blank_value})])
    with pytest.raises(EmailLoadError, match=field_name):
        load_emails(emails_file)


def test_empty_recipients_list_rejected(tmp_path: Path) -> None:
    """An empty recipients list raises EmailLoadError while empty cc remains valid."""
    emails_file = _write_emails(tmp_path, [_email_dict(recipients=[])])
    with pytest.raises(EmailLoadError, match="at least one non-empty string"):
        load_emails(emails_file)

    valid_empty_cc = _write_emails(tmp_path, [_email_dict(cc=[])])
    records = load_emails(valid_empty_cc)
    assert len(records) == 1
    assert records[0].metadata["cc"] == []


def test_external_dataset_emails_and_attachments_integration() -> None:
    """Optional integration test: load all 200 emails and 2 attachments when dataset is available."""
    emails_dir = _dataset_emails_dir()
    if emails_dir is None:
        pytest.skip("External dataset not present or inaccessible in current environment")

    records = load_emails(emails_dir / "emails.json", attachments_dir=emails_dir / "attachments")

    email_records = [r for r in records if r.source_type == SourceType.EMAIL]
    att_records = [r for r in records if r.source_type == SourceType.EMAIL_ATTACHMENT]

    assert len(email_records) == 200
    assert len(att_records) == 2
    assert len(records) == 202
    assert len({r.evidence_id for r in records}) == 202

    assert [a.metadata["filename"] for a in att_records] == [
        "dmca_notice_apex_audio_vortex.txt",
        "hdfc_fraud_alert_nov17.txt",
    ]
    assert [a.citation for a in att_records] == ["[EMAIL: EM-0018]", "[EMAIL: EM-0070]"]
    assert all(r.timestamp_utc is not None and r.timestamp_utc.tzinfo == timezone.utc for r in records)
