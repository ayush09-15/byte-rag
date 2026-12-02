import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.ingestion.loaders.slack import SlackLoadError, load_slack_messages
from app.schemas.evidence import Evidence, SourceType


def _dataset_slack_dir() -> Path | None:
    """Return external dataset slack directory only if readable on disk."""
    slack_dir = get_settings().resolved_dataset_dir / "slack"
    messages_file = slack_dir / "messages.json"
    try:
        with messages_file.open("rb") as fh:
            fh.read(1)
        return slack_dir
    except OSError:
        return None


def _user_dict(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "user_id": "U-001",
        "emp_id": "EMP-001",
        "name": "Siddharth Kapoor",
        "display_name": "siddharth.kapoor",
        "role": "VP of Partnerships",
        "department": "Partnerships",
        "email": "siddharth.kapoor@mwi.in",
        "is_admin": True,
    }
    record.update(overrides)
    return record


def _channel_dict(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "channel_id": "CH-01",
        "name": "general",
        "channel_name": "#general",
        "is_private": False,
        "created_at": "2026-07-01T00:00:00Z",
        "topic": "General announcements",
        "purpose": "Company-wide announcements",
        "member_user_ids": ["U-001"],
        "message_count": 1,
    }
    record.update(overrides)
    return record


def _message_dict(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "message_id": "SL-0001",
        "channel_id": "CH-01",
        "channel_name": "#general",
        "thread_ts": None,
        "is_thread_reply": False,
        "user_id": "U-001",
        "emp_id": "EMP-001",
        "timestamp_utc": "2026-07-02T04:30:00Z",
        "text": "Welcome to Q3!",
    }
    record.update(overrides)
    return record


def _write_slack_bundle(
    tmp_path: Path,
    messages: object,
    users: object | None = None,
    channels: object | None = None,
) -> Path:
    slack_dir = tmp_path / "slack"
    slack_dir.mkdir(parents=True, exist_ok=True)
    messages_file = slack_dir / "messages.json"
    messages_file.write_text(json.dumps(messages), encoding="utf-8")
    (slack_dir / "users.json").write_text(
        json.dumps([_user_dict()] if users is None else users),
        encoding="utf-8",
    )
    (slack_dir / "channels.json").write_text(
        json.dumps([_channel_dict()] if channels is None else channels),
        encoding="utf-8",
    )
    return messages_file


def test_standalone_message_mapping_and_enrichment(tmp_path: Path) -> None:
    """Standalone message maps to Evidence with author/channel enrichment and verbatim text."""
    original_text = "  Check `EM-0001` status.  "
    messages_file = _write_slack_bundle(tmp_path, [_message_dict(text=original_text)])

    records = load_slack_messages(messages_file)

    assert len(records) == 1
    ev = records[0]
    assert isinstance(ev, Evidence)
    assert ev.evidence_id == "slack:SL-0001"
    assert ev.source_type == SourceType.SLACK
    assert ev.source_file == "slack/messages.json"
    assert ev.source_record_id == "SL-0001"
    assert ev.citation == "[SLACK: SL-0001]"
    assert ev.timestamp_utc == datetime(2026, 7, 2, 4, 30, tzinfo=timezone.utc)

    assert "Channel: #general (public)" in ev.content
    assert "Timestamp (UTC): 2026-07-02T04:30:00Z" in ev.content
    assert "Siddharth Kapoor (@siddharth.kapoor)" in ev.content
    assert "VP of Partnerships, Partnerships (EMP-001)" in ev.content
    assert "Thread:" not in ev.content
    assert ev.content.endswith(original_text)

    assert ev.metadata == {
        "message_id": "SL-0001",
        "channel_id": "CH-01",
        "channel_name": "#general",
        "is_private": False,
        "thread_ts": None,
        "is_thread_reply": False,
        "parent_message_id": None,
        "reply_count": 0,
        "user_id": "U-001",
        "emp_id": "EMP-001",
        "author": {
            "name": "Siddharth Kapoor",
            "display_name": "siddharth.kapoor",
            "role": "VP of Partnerships",
            "department": "Partnerships",
            "email": "siddharth.kapoor@mwi.in",
        },
    }


def test_thread_parent_with_multiple_replies_and_private_channel(tmp_path: Path) -> None:
    """Thread parent gets reply_count, replies get parent_message_id, and private flag is reflected."""
    users = [
        _user_dict(),
        _user_dict(
            user_id="U-002",
            emp_id="EMP-002",
            name="Meera Krishnan",
            display_name="meera.krishnan",
            role="VP of Engineering",
            department="Engineering",
            email="meera.krishnan@mwi.in",
        ),
    ]
    channels = [
        _channel_dict(
            channel_id="CH-07",
            name="incident-response",
            channel_name="#incident-response",
            is_private=True,
            member_user_ids=["U-001", "U-002"],
        )
    ]
    messages = [
        _message_dict(
            message_id="SL-0010",
            channel_id="CH-07",
            channel_name="#incident-response",
            thread_ts="2026-10-14T09:00:00Z",
            is_thread_reply=False,
            timestamp_utc="2026-10-14T09:00:00Z",
            text="Opening SEV-1 bridge.",
        ),
        _message_dict(
            message_id="SL-0011",
            channel_id="CH-07",
            channel_name="#incident-response",
            thread_ts="2026-10-14T09:00:00Z",
            is_thread_reply=True,
            user_id="U-002",
            emp_id="EMP-002",
            timestamp_utc="2026-10-14T09:05:00Z",
            text="Investigating ingest-bom-03.",
        ),
        _message_dict(
            message_id="SL-0012",
            channel_id="CH-07",
            channel_name="#incident-response",
            thread_ts="2026-10-14T09:00:00Z",
            is_thread_reply=True,
            timestamp_utc="2026-10-14T09:08:00Z",
            text="Acknowledged.",
        ),
    ]
    messages_file = _write_slack_bundle(tmp_path, messages, users=users, channels=channels)

    records = load_slack_messages(messages_file)

    assert [r.source_record_id for r in records] == ["SL-0010", "SL-0011", "SL-0012"]
    parent, reply1, reply2 = records

    assert "Channel: #incident-response (private)" in parent.content
    assert "Thread: 2026-10-14T09:00:00Z (parent, 2 replies)" in parent.content
    assert parent.metadata["parent_message_id"] is None
    assert parent.metadata["reply_count"] == 2

    assert "Thread: 2026-10-14T09:00:00Z (reply to SL-0010)" in reply1.content
    assert reply1.metadata["parent_message_id"] == "SL-0010"
    assert reply1.metadata["reply_count"] == 0
    assert reply1.metadata["author"]["name"] == "Meera Krishnan"

    assert reply2.metadata["parent_message_id"] == "SL-0010"
    assert reply2.metadata["reply_count"] == 0


def test_utc_timestamp_normalization_and_determinism(tmp_path: Path) -> None:
    """Non-UTC aware timestamps normalize to UTC and repeated loads are deterministic."""
    messages = [
        _message_dict(
            message_id="SL-0001",
            thread_ts="2026-10-14T14:45:00+05:30",
            timestamp_utc="2026-10-14T14:45:00+05:30",
        ),
        _message_dict(
            message_id="SL-0002",
            thread_ts="2026-10-14T09:15:00Z",
            is_thread_reply=True,
            timestamp_utc="2026-10-14T14:50:00+05:30",
            text="Reply in IST normalized to UTC.",
        ),
    ]
    messages_file = _write_slack_bundle(tmp_path, messages)

    first = load_slack_messages(messages_file)
    second = load_slack_messages(messages_file)

    assert first[0].timestamp_utc == datetime(2026, 10, 14, 9, 15, tzinfo=timezone.utc)
    assert "Timestamp (UTC): 2026-10-14T09:15:00Z" in first[0].content
    assert first[1].timestamp_utc == datetime(2026, 10, 14, 9, 20, tzinfo=timezone.utc)
    assert first[1].metadata["parent_message_id"] == "SL-0001"
    assert [(r.evidence_id, r.citation, r.source_record_id) for r in first] == [
        (r.evidence_id, r.citation, r.source_record_id) for r in second
    ]


@pytest.mark.parametrize(
    "bad_ts",
    [
        "2026-10-14T09:15:00",  # naive
        1700000000,             # numeric int
        1700000000.5,           # numeric float
        "1700000000",           # numeric string
        "invalid-ts",
    ],
)
def test_invalid_timestamps_rejected(tmp_path: Path, bad_ts: object) -> None:
    """Naive, numeric, and invalid timestamps raise SlackLoadError."""
    messages_file = _write_slack_bundle(tmp_path, [_message_dict(timestamp_utc=bad_ts)])
    with pytest.raises(SlackLoadError):
        load_slack_messages(messages_file)


def test_missing_malformed_and_non_list_json_files(tmp_path: Path) -> None:
    """Missing files, malformed JSON, and non-list JSON roots raise SlackLoadError."""
    with pytest.raises(SlackLoadError, match="does not exist"):
        load_slack_messages(tmp_path / "missing.json")

    messages_file = _write_slack_bundle(tmp_path, [])
    (messages_file.parent / "users.json").unlink()
    with pytest.raises(SlackLoadError, match="users file does not exist"):
        load_slack_messages(messages_file)

    messages_file = _write_slack_bundle(tmp_path, [])
    (messages_file.parent / "channels.json").unlink()
    with pytest.raises(SlackLoadError, match="channels file does not exist"):
        load_slack_messages(messages_file)

    bad_json_file = _write_slack_bundle(tmp_path, [])
    bad_json_file.write_text("{bad json", encoding="utf-8")
    with pytest.raises(SlackLoadError, match="Malformed JSON"):
        load_slack_messages(bad_json_file)

    for target in ("messages.json", "users.json", "channels.json"):
        msg_file = _write_slack_bundle(tmp_path, [])
        (msg_file.parent / target).write_text('{"not": "a list"}', encoding="utf-8")
        with pytest.raises(SlackLoadError, match="root list"):
            load_slack_messages(msg_file)


def test_missing_fields_and_blank_strings_rejected(tmp_path: Path) -> None:
    """Missing required keys and blank IDs/text raise SlackLoadError."""
    no_text = _message_dict()
    del no_text["text"]
    with pytest.raises(SlackLoadError, match="Missing required fields"):
        load_slack_messages(_write_slack_bundle(tmp_path, [no_text]))

    for field in ("message_id", "text"):
        with pytest.raises(SlackLoadError, match=field):
            load_slack_messages(_write_slack_bundle(tmp_path, [_message_dict(**{field: "   "})]))

    no_role = _user_dict()
    del no_role["role"]
    with pytest.raises(SlackLoadError, match="Missing required fields"):
        load_slack_messages(_write_slack_bundle(tmp_path, [], users=[no_role]))

    no_topic = _channel_dict()
    del no_topic["topic"]
    with pytest.raises(SlackLoadError, match="Missing required fields"):
        load_slack_messages(_write_slack_bundle(tmp_path, [], channels=[no_topic]))


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    """Duplicate message_id, user_id, and channel_id raise SlackLoadError."""
    dup_msgs = _write_slack_bundle(tmp_path, [_message_dict(), _message_dict()])
    with pytest.raises(SlackLoadError, match="Duplicate message_id"):
        load_slack_messages(dup_msgs)

    dup_users = _write_slack_bundle(tmp_path, [], users=[_user_dict(), _user_dict()])
    with pytest.raises(SlackLoadError, match="Duplicate user_id"):
        load_slack_messages(dup_users)

    dup_chans = _write_slack_bundle(tmp_path, [], channels=[_channel_dict(), _channel_dict()])
    with pytest.raises(SlackLoadError, match="Duplicate channel_id"):
        load_slack_messages(dup_chans)


def test_referential_integrity_and_mismatch_errors(tmp_path: Path) -> None:
    """Unresolved users/channels, member_user_ids, emp_id, and channel_name mismatches fail."""
    bad_user = _write_slack_bundle(tmp_path, [_message_dict(user_id="U-999")])
    with pytest.raises(SlackLoadError, match="Unresolved user_id"):
        load_slack_messages(bad_user)

    bad_chan = _write_slack_bundle(tmp_path, [_message_dict(channel_id="CH-99")])
    with pytest.raises(SlackLoadError, match="Unresolved channel_id"):
        load_slack_messages(bad_chan)

    emp_mismatch = _write_slack_bundle(tmp_path, [_message_dict(emp_id="EMP-999")])
    with pytest.raises(SlackLoadError, match="emp_id mismatch"):
        load_slack_messages(emp_mismatch)

    chan_mismatch = _write_slack_bundle(tmp_path, [_message_dict(channel_name="#wrong")])
    with pytest.raises(SlackLoadError, match="channel_name mismatch"):
        load_slack_messages(chan_mismatch)

    bad_member = _write_slack_bundle(
        tmp_path,
        [],
        channels=[_channel_dict(member_user_ids=["U-001", "U-999"])],
    )
    with pytest.raises(SlackLoadError, match="Unresolved user_id 'U-999' in member_user_ids"):
        load_slack_messages(bad_member)


def test_thread_validation_errors(tmp_path: Path) -> None:
    """Orphan replies, missing parents, multiple parents, and cross-channel threads fail."""
    orphan = _write_slack_bundle(
        tmp_path,
        [_message_dict(thread_ts=None, is_thread_reply=True)],
    )
    with pytest.raises(SlackLoadError, match="Orphan thread reply"):
        load_slack_messages(orphan)

    missing_parent = _write_slack_bundle(
        tmp_path,
        [
            _message_dict(
                message_id="SL-0002",
                thread_ts="2026-07-02T04:30:00Z",
                is_thread_reply=True,
                timestamp_utc="2026-07-02T04:35:00Z",
            )
        ],
    )
    with pytest.raises(SlackLoadError, match="Missing thread parent"):
        load_slack_messages(missing_parent)

    multi_parents = _write_slack_bundle(
        tmp_path,
        [
            _message_dict(
                message_id="SL-0001",
                thread_ts="2026-07-02T04:30:00Z",
                is_thread_reply=False,
                timestamp_utc="2026-07-02T04:30:00Z",
            ),
            _message_dict(
                message_id="SL-0002",
                thread_ts="2026-07-02T04:30:00Z",
                is_thread_reply=False,
                timestamp_utc="2026-07-02T04:30:00Z",
            ),
        ],
    )
    with pytest.raises(SlackLoadError, match="Multiple thread parents"):
        load_slack_messages(multi_parents)

    channels = [
        _channel_dict(channel_id="CH-01", name="general", channel_name="#general"),
        _channel_dict(channel_id="CH-02", name="infra-alerts", channel_name="#infra-alerts"),
    ]
    cross_channel = _write_slack_bundle(
        tmp_path,
        [
            _message_dict(
                message_id="SL-0001",
                channel_id="CH-01",
                channel_name="#general",
                thread_ts="2026-07-02T04:30:00Z",
                is_thread_reply=False,
                timestamp_utc="2026-07-02T04:30:00Z",
            ),
            _message_dict(
                message_id="SL-0002",
                channel_id="CH-02",
                channel_name="#infra-alerts",
                thread_ts="2026-07-02T04:30:00Z",
                is_thread_reply=True,
                timestamp_utc="2026-07-02T04:35:00Z",
            ),
        ],
        channels=channels,
    )
    with pytest.raises(SlackLoadError, match="Cross-channel thread reference"):
        load_slack_messages(cross_channel)


def test_empty_messages_list_returns_empty(tmp_path: Path) -> None:
    """An empty messages.json list returns [] when users.json and channels.json are valid."""
    messages_file = _write_slack_bundle(tmp_path, [])
    assert load_slack_messages(messages_file) == []


def test_external_dataset_slack_integration() -> None:
    """Optional integration test: load all 650 messages across 60 users and 7 channels."""
    slack_dir = _dataset_slack_dir()
    if slack_dir is None:
        pytest.skip("External dataset not present or inaccessible in current environment")

    records = load_slack_messages(slack_dir / "messages.json")

    assert len(records) == 650
    assert len({r.evidence_id for r in records}) == 650
    assert all(isinstance(r, Evidence) for r in records)
    assert all(r.source_type == SourceType.SLACK for r in records)
    assert all(r.source_file == "slack/messages.json" for r in records)
    assert all(r.timestamp_utc is not None and r.timestamp_utc.tzinfo == timezone.utc for r in records)
    assert {r.metadata["channel_id"] for r in records} == {f"CH-0{i}" for i in range(1, 8)}
    assert {r.metadata["user_id"] for r in records} <= {
        u["user_id"] for u in json.loads((slack_dir / "users.json").read_text(encoding="utf-8"))
    }
    assert sum(1 for r in records if r.metadata["thread_ts"] is None) == 8
    assert sum(r.metadata["reply_count"] for r in records) == 432
