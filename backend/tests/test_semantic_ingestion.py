import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.core.config import Settings, get_settings
from app.ingestion import semantic
from app.ingestion.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from app.ingestion.semantic import (
    SemanticIngestionError,
    load_and_chunk_semantic_evidences,
    load_semantic_evidences,
)
from app.schemas.chunk import EvidenceChunk, SUPPORTED_CHUNK_SOURCE_TYPES
from app.schemas.evidence import Evidence, SourceType


def _readable_dataset_root() -> Path | None:
    """Return external dataset root only when readable on disk."""
    root = get_settings().resolved_dataset_dir
    try:
        if (
            (root / "documents").is_dir()
            and (root / "emails" / "emails.json").is_file()
            and (root / "slack" / "messages.json").is_file()
        ):
            with (root / "emails" / "emails.json").open("rb") as fh:
                fh.read(1)
            return root
    except OSError:
        return None
    return None


def _create_synthetic_dataset(root: Path) -> Path:
    docs_dir = root / "documents"
    docs_dir.mkdir(parents=True)
    (docs_dir / "z_second.md").write_text(
        "# Incident Review\n" + ("Payout retry timeline details. " * 12),
        encoding="utf-8",
    )
    (docs_dir / "a_first.txt").write_text(
        "1. POLICY OVERVIEW\n------------------\nStandard escrow release rules apply.\n",
        encoding="utf-8",
    )
    # Non-document file in documents/ must be skipped cleanly.
    (docs_dir / "ignored_table.csv").write_text("col1,col2\n1,2\n", encoding="utf-8")

    emails_dir = root / "emails"
    attachments_dir = emails_dir / "attachments"
    attachments_dir.mkdir(parents=True)
    (attachments_dir / "alert.txt").write_text(
        "Gateway Alert: Razorpay timeout spike on 2026-07-02.",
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
                    "subject": "Gateway Timeout Notice",
                    "body": "See attached alert for creator payout delays.",
                    "attachments": ["alert.txt"],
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
                    "topic": "Incident tracking",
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
                    "text": "Investigating payout settlement retries.",
                }
            ]
        ),
        encoding="utf-8",
    )

    # Non-semantic sources present in the same dataset directory must never be loaded.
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


def test_load_semantic_evidences_resolves_settings_when_dataset_dir_omitted(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mwi_synthetic")
    monkeypatch.setattr(
        semantic,
        "get_settings",
        lambda: Settings(_env_file=None, dataset_dir=dataset_root),
    )

    records = load_semantic_evidences()

    assert [r.source_type for r in records] == [
        SourceType.DOCUMENT,
        SourceType.DOCUMENT,
        SourceType.EMAIL,
        SourceType.EMAIL_ATTACHMENT,
        SourceType.SLACK,
    ]
    assert [r.source_file for r in records] == [
        "documents/a_first.txt",
        "documents/z_second.md",
        "emails/emails.json",
        "emails/attachments/alert.txt",
        "slack/messages.json",
    ]
    assert {r.source_type for r in records} == SUPPORTED_CHUNK_SOURCE_TYPES
    assert all(
        r.source_type not in {SourceType.LOG, SourceType.CSV, SourceType.SQL}
        for r in records
    )


def test_load_semantic_evidences_with_mocked_loaders_ordering_and_exclusions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "mocked_dataset")
    (dataset_root / "documents" / "b_middle.pdf").write_bytes(b"%PDF-1.4")

    doc_calls: list[tuple[str, Path | str | None]] = []
    email_calls: list[tuple[Path | str, Path | str | None]] = []
    slack_calls: list[tuple[Path | str, Path | str | None, Path | str | None]] = []

    doc_ev_a = Evidence(
        evidence_id="doc:documents/a_first.txt:L1-L2",
        source_type=SourceType.DOCUMENT,
        source_file="documents/a_first.txt",
        source_record_id="L1-L2",
        content="Alpha document policy.",
        citation="[DOC: a_first.txt#L1-L2]",
        metadata={"heading": "Policy"},
    )
    doc_ev_b = Evidence(
        evidence_id="doc:documents/b_middle.pdf:p1",
        source_type=SourceType.DOCUMENT,
        source_file="documents/b_middle.pdf",
        source_record_id="p1",
        content="Beta PDF page.",
        citation="[DOC: b_middle.pdf#p1]",
        metadata={"page": 1},
    )
    doc_ev_z = Evidence(
        evidence_id="doc:documents/z_second.md:incident-review",
        source_type=SourceType.DOCUMENT,
        source_file="documents/z_second.md",
        source_record_id="incident-review",
        content="Zulu markdown section.",
        citation="[DOC: z_second.md#incident-review]",
        metadata={"heading_path": ["Incident Review"]},
    )
    leaked_log = Evidence(
        evidence_id="log:auth_access.log:1",
        source_type=SourceType.LOG,
        source_file="logs/auth_access.log",
        source_record_id="L1",
        content="should be excluded",
        timestamp_utc=datetime(2026, 7, 2, 10, 0, tzinfo=timezone.utc),
        citation="[LOG: auth_access.log:1]",
    )
    email_ev = Evidence(
        evidence_id="email:EM-0001",
        source_type=SourceType.EMAIL,
        source_file="emails/emails.json",
        source_record_id="EM-0001",
        content="Email body content.",
        timestamp_utc=datetime(2026, 7, 2, 9, 0, tzinfo=timezone.utc),
        citation="[EMAIL: EM-0001]",
        metadata={"sender": "finance@mwi.in", "subject": "Gateway Timeout Notice"},
    )
    att_ev = Evidence(
        evidence_id="email_attachment:EM-0001:alert.txt",
        source_type=SourceType.EMAIL_ATTACHMENT,
        source_file="emails/attachments/alert.txt",
        source_record_id="EM-0001:alert.txt",
        content="Attachment body content.",
        timestamp_utc=datetime(2026, 7, 2, 9, 0, tzinfo=timezone.utc),
        citation="[EMAIL: EM-0001]",
        metadata={"parent_email_id": "EM-0001", "filename": "alert.txt"},
    )
    slack_ev = Evidence(
        evidence_id="slack:SL-0001",
        source_type=SourceType.SLACK,
        source_file="slack/messages.json",
        source_record_id="SL-0001",
        content="Slack message content.",
        timestamp_utc=datetime(2026, 7, 2, 10, 15, tzinfo=timezone.utc),
        citation="[SLACK: SL-0001]",
        metadata={"channel_name": "#incidents"},
    )
    leaked_sql = Evidence(
        evidence_id="sql:employees:EMP-001",
        source_type=SourceType.SQL,
        source_file="sql/mwi.db",
        source_record_id="EMP-001",
        content="should be excluded",
        citation="[SQL: employees:EMP-001]",
    )

    doc_map = {
        "a_first.txt": [doc_ev_a],
        "b_middle.pdf": [doc_ev_b, leaked_log],
        "z_second.md": [doc_ev_z],
    }

    def _fake_load_document(path: Path | str, dataset_dir: Path | str | None = None):
        file_path = Path(path)
        doc_calls.append((file_path.name, dataset_dir))
        return list(doc_map[file_path.name])

    def _fake_load_emails(emails_path: Path | str, attachments_dir: Path | str | None = None):
        email_calls.append((emails_path, attachments_dir))
        return [email_ev, att_ev]

    def _fake_load_slack(
        messages_path: Path | str,
        users_path: Path | str | None = None,
        channels_path: Path | str | None = None,
    ):
        slack_calls.append((messages_path, users_path, channels_path))
        return [slack_ev, leaked_sql]

    monkeypatch.setattr(semantic, "load_document", _fake_load_document)
    monkeypatch.setattr(semantic, "load_emails", _fake_load_emails)
    monkeypatch.setattr(semantic, "load_slack_messages", _fake_load_slack)

    records = load_semantic_evidences(dataset_dir=dataset_root)

    assert doc_calls == [
        ("a_first.txt", dataset_root.resolve()),
        ("b_middle.pdf", dataset_root.resolve()),
        ("z_second.md", dataset_root.resolve()),
    ]
    assert email_calls == [
        (dataset_root.resolve() / "emails" / "emails.json", dataset_root.resolve() / "emails" / "attachments")
    ]
    assert slack_calls == [
        (
            dataset_root.resolve() / "slack" / "messages.json",
            dataset_root.resolve() / "slack" / "users.json",
            dataset_root.resolve() / "slack" / "channels.json",
        )
    ]

    assert [r.evidence_id for r in records] == [
        doc_ev_a.evidence_id,
        doc_ev_b.evidence_id,
        doc_ev_z.evidence_id,
        email_ev.evidence_id,
        att_ev.evidence_id,
        slack_ev.evidence_id,
    ]
    assert records == [doc_ev_a, doc_ev_b, doc_ev_z, email_ev, att_ev, slack_ev]


def test_load_and_chunk_semantic_evidences_forwards_params_and_preserves_provenance(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "chunk_dataset")

    default_chunks = load_and_chunk_semantic_evidences(dataset_dir=dataset_root)
    assert len(default_chunks) == 5
    assert all(isinstance(chunk, EvidenceChunk) for chunk in default_chunks)
    assert [chunk.citation for chunk in default_chunks] == [
        "[DOC: a_first.txt#L1-L3]",
        "[DOC: z_second.md#incident-review]",
        "[EMAIL: EM-0001]",
        "[EMAIL: EM-0001]",
        "[SLACK: SL-0001]",
    ]

    custom_chunks = load_and_chunk_semantic_evidences(
        dataset_dir=dataset_root,
        chunk_size=120,
        chunk_overlap=20,
    )
    assert len(custom_chunks) > len(default_chunks)
    assert all(len(chunk.content) <= 120 for chunk in custom_chunks)
    z_chunks = [c for c in custom_chunks if c.parent_evidence_id == "doc:documents/z_second.md:incident-review"]
    assert len(z_chunks) >= 2
    assert all(c.citation == "[DOC: z_second.md#incident-review]" for c in z_chunks)
    assert all(c.metadata["heading_path"] == ["Incident Review"] for c in z_chunks)

    forwarded_calls: list[tuple[int, int]] = []

    def _spy_chunk_evidences(evidences, *, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
        forwarded_calls.append((chunk_size, chunk_overlap))
        return []

    monkeypatch.setattr(semantic, "chunk_evidences", _spy_chunk_evidences)
    load_and_chunk_semantic_evidences(dataset_dir=dataset_root)
    load_and_chunk_semantic_evidences(dataset_dir=dataset_root, chunk_size=500, chunk_overlap=50)
    assert forwarded_calls == [
        (DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP),
        (500, 50),
    ]


@pytest.mark.parametrize(
    "missing_relpath",
    [
        None,
        "documents",
        "emails",
        "emails/emails.json",
        "slack",
        "slack/messages.json",
        "slack/users.json",
        "slack/channels.json",
    ],
)
def test_missing_dataset_paths_raise_semantic_ingestion_error(
    tmp_path: Path,
    missing_relpath: str | None,
) -> None:
    if missing_relpath is None:
        missing_root = tmp_path / "does_not_exist"
        with pytest.raises(SemanticIngestionError, match="does not exist"):
            load_semantic_evidences(missing_root)
        return

    dataset_root = _create_synthetic_dataset(tmp_path / "incomplete")
    target = dataset_root / missing_relpath
    if target.is_dir():
        for child in sorted(target.rglob("*"), reverse=True):
            if child.is_file():
                child.unlink()
            else:
                child.rmdir()
        target.rmdir()
    else:
        target.unlink()

    with pytest.raises(SemanticIngestionError, match="not found"):
        load_semantic_evidences(dataset_root)


def test_blank_dataset_dir_raises_semantic_ingestion_error() -> None:
    with pytest.raises(SemanticIngestionError, match="empty"):
        load_semantic_evidences("   ")


def test_external_dataset_semantic_ingestion_1288_chunks_integration() -> None:
    """Optional integration test: assemble and chunk all semantic MWI records when dataset is readable."""
    dataset_root = _readable_dataset_root()
    if dataset_root is None:
        pytest.skip("External dataset not present or inaccessible in current environment")

    evidences = load_semantic_evidences(dataset_root)
    chunks = load_and_chunk_semantic_evidences(dataset_root)

    assert evidences
    assert len({ev.evidence_id for ev in evidences}) == len(evidences)
    assert {ev.source_type for ev in evidences} == SUPPORTED_CHUNK_SOURCE_TYPES

    assert len(chunks) == 1288
    assert len({chunk.chunk_id for chunk in chunks}) == 1288
    assert {chunk.source_type for chunk in chunks} == SUPPORTED_CHUNK_SOURCE_TYPES
