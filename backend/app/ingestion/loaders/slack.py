from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import get_settings
from app.schemas.evidence import Evidence, SourceType

_REQUIRED_USER_FIELDS: frozenset[str] = frozenset(
    {
        "user_id",
        "emp_id",
        "name",
        "display_name",
        "role",
        "department",
        "email",
        "is_admin",
    }
)

_REQUIRED_CHANNEL_FIELDS: frozenset[str] = frozenset(
    {
        "channel_id",
        "name",
        "channel_name",
        "is_private",
        "created_at",
        "topic",
        "purpose",
        "member_user_ids",
        "message_count",
    }
)

_REQUIRED_MESSAGE_FIELDS: frozenset[str] = frozenset(
    {
        "message_id",
        "channel_id",
        "channel_name",
        "thread_ts",
        "is_thread_reply",
        "user_id",
        "emp_id",
        "timestamp_utc",
        "text",
    }
)


class SlackLoadError(Exception):
    """Raised when Slack JSON files fail structural, referential, or thread validation."""


@dataclass(frozen=True)
class _SlackUser:
    user_id: str
    emp_id: str
    name: str
    display_name: str
    role: str
    department: str
    email: str
    is_admin: bool


@dataclass(frozen=True)
class _SlackChannel:
    channel_id: str
    name: str
    channel_name: str
    is_private: bool
    created_at: datetime
    topic: str
    purpose: str
    member_user_ids: list[str]
    message_count: int


@dataclass(frozen=True)
class _SlackMessage:
    message_id: str
    channel_id: str
    channel_name: str
    thread_ts: str | None
    thread_ts_dt: datetime | None
    is_thread_reply: bool
    user_id: str
    emp_id: str
    timestamp_dt: datetime
    text: str


def load_slack_messages(
    messages_path: Path | str,
    users_path: Path | str | None = None,
    channels_path: Path | str | None = None,
) -> list[Evidence]:
    """Load Slack messages, users, and channels into deterministic Evidence records."""
    messages_file = Path(messages_path)
    users_file = Path(users_path) if users_path is not None else messages_file.parent / "users.json"
    channels_file = (
        Path(channels_path) if channels_path is not None else messages_file.parent / "channels.json"
    )

    users_by_id = _load_users(users_file)
    channels_by_id = _load_channels(channels_file, users_by_id)
    messages = _load_messages(messages_file, users_by_id, channels_by_id)

    if not messages:
        return []

    parent_by_channel_ts, reply_parent_by_msg_id, reply_counts = _resolve_threads(messages)
    source_file = _resolve_source_file(messages_file)

    records: list[Evidence] = []
    for msg in messages:
        user = users_by_id[msg.user_id]
        channel = channels_by_id[msg.channel_id]
        parent_message_id = reply_parent_by_msg_id.get(msg.message_id)
        is_thread_parent = msg.thread_ts_dt is not None and not msg.is_thread_reply
        reply_count = reply_counts[msg.message_id] if is_thread_parent else 0
        # Ensure parent_by_channel_ts lookup remains consistent for parents.
        if is_thread_parent:
            assert parent_by_channel_ts[(msg.channel_id, msg.timestamp_dt)].message_id == msg.message_id

        records.append(
            _build_message_evidence(
                msg=msg,
                user=user,
                channel=channel,
                source_file=source_file,
                parent_message_id=parent_message_id,
                reply_count=reply_count,
            )
        )
    return records


def _read_json_list(path: Path, label: str) -> list[object]:
    """Read a UTF-8 JSON file and validate that it exists, is a file, and has a list root."""
    if not path.exists():
        raise SlackLoadError(f"Slack {label} file does not exist: {path}")
    if not path.is_file():
        raise SlackLoadError(f"Slack {label} path is not a file: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SlackLoadError(f"Failed to read Slack {label} file '{path}': {exc}") from exc

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SlackLoadError(f"Malformed JSON in Slack {label} file '{path}': {exc}") from exc

    if not isinstance(parsed, list):
        raise SlackLoadError(
            f"Expected JSON root list in Slack {label} file '{path}', got {type(parsed).__name__}"
        )
    return parsed


def _resolve_source_file(messages_file: Path) -> str:
    """Resolve messages.json path relative to DATASET_DIR, defaulting to slack/<filename>."""
    resolved = messages_file.resolve()
    dataset_root = get_settings().resolved_dataset_dir
    try:
        return resolved.relative_to(dataset_root).as_posix()
    except ValueError:
        parts = resolved.parts
        if "slack" in parts:
            idx = len(parts) - 1 - parts[::-1].index("slack")
            return Path(*parts[idx:]).as_posix()
        return f"slack/{messages_file.name}"


def _load_users(users_file: Path) -> dict[str, _SlackUser]:
    """Load and validate Slack users keyed by unique user_id."""
    raw_items = _read_json_list(users_file, "users")
    users: dict[str, _SlackUser] = {}

    for index, raw in enumerate(raw_items):
        obj = _require_dict_with_fields(raw, _REQUIRED_USER_FIELDS, f"user index {index}")
        user_id = _require_non_blank_str(obj["user_id"], "user_id", f"user index {index}")
        if user_id in users:
            raise SlackLoadError(f"Duplicate user_id '{user_id}' at user index {index}")

        ctx = f"user '{user_id}' (index {index})"
        users[user_id] = _SlackUser(
            user_id=user_id,
            emp_id=_require_non_blank_str(obj["emp_id"], "emp_id", ctx),
            name=_require_non_blank_str(obj["name"], "name", ctx),
            display_name=_require_non_blank_str(obj["display_name"], "display_name", ctx),
            role=_require_non_blank_str(obj["role"], "role", ctx),
            department=_require_non_blank_str(obj["department"], "department", ctx),
            email=_require_non_blank_str(obj["email"], "email", ctx),
            is_admin=_require_bool(obj["is_admin"], "is_admin", ctx),
        )
    return users


def _load_channels(
    channels_file: Path,
    users_by_id: dict[str, _SlackUser],
) -> dict[str, _SlackChannel]:
    """Load and validate Slack channels and verify member_user_ids resolve to known users."""
    raw_items = _read_json_list(channels_file, "channels")
    channels: dict[str, _SlackChannel] = {}

    for index, raw in enumerate(raw_items):
        obj = _require_dict_with_fields(raw, _REQUIRED_CHANNEL_FIELDS, f"channel index {index}")
        channel_id = _require_non_blank_str(
            obj["channel_id"], "channel_id", f"channel index {index}"
        )
        if channel_id in channels:
            raise SlackLoadError(f"Duplicate channel_id '{channel_id}' at channel index {index}")

        ctx = f"channel '{channel_id}' (index {index})"
        member_ids = _require_str_list(obj["member_user_ids"], "member_user_ids", ctx)
        for member_id in member_ids:
            if member_id not in users_by_id:
                raise SlackLoadError(
                    f"Unresolved user_id '{member_id}' in member_user_ids of {ctx}"
                )

        channels[channel_id] = _SlackChannel(
            channel_id=channel_id,
            name=_require_non_blank_str(obj["name"], "name", ctx),
            channel_name=_require_non_blank_str(obj["channel_name"], "channel_name", ctx),
            is_private=_require_bool(obj["is_private"], "is_private", ctx),
            created_at=_parse_aware_iso_timestamp(obj["created_at"], "created_at", ctx),
            topic=_require_non_blank_str(obj["topic"], "topic", ctx),
            purpose=_require_non_blank_str(obj["purpose"], "purpose", ctx),
            member_user_ids=member_ids,
            message_count=_require_non_negative_int(obj["message_count"], "message_count", ctx),
        )
    return channels


def _load_messages(
    messages_file: Path,
    users_by_id: dict[str, _SlackUser],
    channels_by_id: dict[str, _SlackChannel],
) -> list[_SlackMessage]:
    """Load and validate Slack messages, preserving original file order."""
    raw_items = _read_json_list(messages_file, "messages")
    messages: list[_SlackMessage] = []
    seen_message_ids: set[str] = set()

    for index, raw in enumerate(raw_items):
        obj = _require_dict_with_fields(raw, _REQUIRED_MESSAGE_FIELDS, f"message index {index}")
        message_id = _require_non_blank_str(
            obj["message_id"], "message_id", f"message index {index}"
        )
        if message_id in seen_message_ids:
            raise SlackLoadError(f"Duplicate message_id '{message_id}' at message index {index}")
        seen_message_ids.add(message_id)

        ctx = f"message '{message_id}' (index {index})"
        user_id = _require_non_blank_str(obj["user_id"], "user_id", ctx)
        emp_id = _require_non_blank_str(obj["emp_id"], "emp_id", ctx)
        channel_id = _require_non_blank_str(obj["channel_id"], "channel_id", ctx)
        channel_name = _require_non_blank_str(obj["channel_name"], "channel_name", ctx)

        user = users_by_id.get(user_id)
        if user is None:
            raise SlackLoadError(f"Unresolved user_id '{user_id}' in {ctx}")
        if user.emp_id != emp_id:
            raise SlackLoadError(
                f"emp_id mismatch in {ctx}: message has '{emp_id}', user '{user_id}' has '{user.emp_id}'"
            )

        channel = channels_by_id.get(channel_id)
        if channel is None:
            raise SlackLoadError(f"Unresolved channel_id '{channel_id}' in {ctx}")
        if channel.channel_name != channel_name:
            raise SlackLoadError(
                f"channel_name mismatch in {ctx}: message has '{channel_name}', channel '{channel_id}' has '{channel.channel_name}'"
            )

        is_thread_reply = _require_bool(obj["is_thread_reply"], "is_thread_reply", ctx)
        timestamp_dt = _parse_aware_iso_timestamp(obj["timestamp_utc"], "timestamp_utc", ctx)

        raw_thread_ts = obj["thread_ts"]
        if raw_thread_ts is None:
            thread_ts: str | None = None
            thread_ts_dt: datetime | None = None
        else:
            thread_ts = _require_non_blank_str(raw_thread_ts, "thread_ts", ctx)
            thread_ts_dt = _parse_aware_iso_timestamp(thread_ts, "thread_ts", ctx)

        # Preserve original message text verbatim after ensuring it is a non-blank string.
        raw_text = obj["text"]
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise SlackLoadError(f"Invalid or empty 'text' in {ctx}")

        messages.append(
            _SlackMessage(
                message_id=message_id,
                channel_id=channel_id,
                channel_name=channel_name,
                thread_ts=thread_ts,
                thread_ts_dt=thread_ts_dt,
                is_thread_reply=is_thread_reply,
                user_id=user_id,
                emp_id=emp_id,
                timestamp_dt=timestamp_dt,
                text=raw_text,
            )
        )
    return messages


def _resolve_threads(
    messages: list[_SlackMessage],
) -> tuple[dict[tuple[str, datetime], _SlackMessage], dict[str, str], Counter[str]]:
    """Validate thread invariants and map replies to same-channel parent messages."""
    parent_by_channel_ts: dict[tuple[str, datetime], _SlackMessage] = {}
    parent_channels_by_ts: dict[datetime, set[str]] = {}

    for msg in messages:
        if msg.is_thread_reply and msg.thread_ts_dt is None:
            raise SlackLoadError(
                f"Orphan thread reply '{msg.message_id}': is_thread_reply=True with thread_ts=None"
            )
        if not msg.is_thread_reply and msg.thread_ts_dt is not None:
            if msg.thread_ts_dt != msg.timestamp_dt:
                raise SlackLoadError(
                    f"Thread parent '{msg.message_id}' must have thread_ts matching its timestamp_utc"
                )
            key = (msg.channel_id, msg.timestamp_dt)
            if key in parent_by_channel_ts:
                existing = parent_by_channel_ts[key]
                raise SlackLoadError(
                    f"Multiple thread parents for channel '{msg.channel_id}' at {msg.thread_ts}: "
                    f"'{existing.message_id}' and '{msg.message_id}'"
                )
            parent_by_channel_ts[key] = msg
            parent_channels_by_ts.setdefault(msg.timestamp_dt, set()).add(msg.channel_id)

    reply_parent_by_msg_id: dict[str, str] = {}
    reply_counts: Counter[str] = Counter()

    for msg in messages:
        if not msg.is_thread_reply:
            continue
        assert msg.thread_ts_dt is not None
        key = (msg.channel_id, msg.thread_ts_dt)
        parent = parent_by_channel_ts.get(key)
        if parent is None:
            other_channels = parent_channels_by_ts.get(msg.thread_ts_dt)
            if other_channels:
                raise SlackLoadError(
                    f"Cross-channel thread reference in '{msg.message_id}' (channel '{msg.channel_id}'): "
                    f"thread_ts '{msg.thread_ts}' belongs to channel(s) {sorted(other_channels)}"
                )
            raise SlackLoadError(
                f"Missing thread parent for reply '{msg.message_id}' "
                f"(channel '{msg.channel_id}', thread_ts '{msg.thread_ts}')"
            )
        reply_parent_by_msg_id[msg.message_id] = parent.message_id
        reply_counts[parent.message_id] += 1

    return parent_by_channel_ts, reply_parent_by_msg_id, reply_counts


def _build_message_evidence(
    msg: _SlackMessage,
    user: _SlackUser,
    channel: _SlackChannel,
    source_file: str,
    parent_message_id: str | None,
    reply_count: int,
) -> Evidence:
    """Build normalized Evidence for a single Slack message."""
    visibility = "private" if channel.is_private else "public"
    ts_iso = _format_utc_iso(msg.timestamp_dt)
    header_lines = [
        f"Channel: {channel.channel_name} ({visibility})",
        f"Timestamp (UTC): {ts_iso}",
        f"Author: {user.name} (@{user.display_name}) — {user.role}, {user.department} ({user.emp_id})",
    ]
    if msg.thread_ts is not None:
        if msg.is_thread_reply:
            header_lines.append(f"Thread: {msg.thread_ts} (reply to {parent_message_id})")
        else:
            header_lines.append(f"Thread: {msg.thread_ts} (parent, {reply_count} replies)")

    content = f"{'\n'.join(header_lines)}\n\n{msg.text}"

    return Evidence(
        evidence_id=f"slack:{msg.message_id}",
        source_type=SourceType.SLACK,
        source_file=source_file,
        source_record_id=msg.message_id,
        content=content,
        timestamp_utc=msg.timestamp_dt,
        citation=f"[SLACK: {msg.message_id}]",
        metadata={
            "message_id": msg.message_id,
            "channel_id": msg.channel_id,
            "channel_name": msg.channel_name,
            "is_private": channel.is_private,
            "thread_ts": msg.thread_ts,
            "is_thread_reply": msg.is_thread_reply,
            "parent_message_id": parent_message_id,
            "reply_count": reply_count,
            "user_id": msg.user_id,
            "emp_id": msg.emp_id,
            "author": {
                "name": user.name,
                "display_name": user.display_name,
                "role": user.role,
                "department": user.department,
                "email": user.email,
            },
        },
    )


def _format_utc_iso(dt: datetime) -> str:
    """Format a timezone-aware datetime as an ISO-8601 UTC string ending in Z."""
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _require_dict_with_fields(
    raw: object,
    required_fields: frozenset[str],
    ctx: str,
) -> dict[str, object]:
    """Ensure raw item is a JSON object containing all required fields."""
    if not isinstance(raw, dict):
        raise SlackLoadError(f"Expected JSON object at {ctx}, got {type(raw).__name__}")
    missing = sorted(required_fields - raw.keys())
    if missing:
        raise SlackLoadError(f"Missing required fields at {ctx}: {', '.join(missing)}")
    return raw


def _require_non_blank_str(value: object, field_name: str, ctx: str) -> str:
    """Require a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise SlackLoadError(f"Invalid or empty '{field_name}' at {ctx}")
    return value.strip()


def _require_bool(value: object, field_name: str, ctx: str) -> bool:
    """Require a strict boolean field."""
    if not isinstance(value, bool):
        raise SlackLoadError(f"Field '{field_name}' at {ctx} must be a boolean")
    return value


def _require_non_negative_int(value: object, field_name: str, ctx: str) -> int:
    """Require a non-boolean integer >= 0."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SlackLoadError(f"Field '{field_name}' at {ctx} must be a non-negative integer")
    return value


def _require_str_list(value: object, field_name: str, ctx: str) -> list[str]:
    """Require a list of non-blank strings."""
    if not isinstance(value, list):
        raise SlackLoadError(f"Field '{field_name}' at {ctx} must be a list")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise SlackLoadError(f"Invalid string entry in '{field_name}' at {ctx}")
        cleaned.append(item.strip())
    return cleaned


def _parse_aware_iso_timestamp(value: object, field_name: str, ctx: str) -> datetime:
    """Parse a timezone-aware ISO-8601 string (rejecting numeric/naive values) and convert to UTC."""
    if not isinstance(value, str) or not value.strip():
        raise SlackLoadError(
            f"Field '{field_name}' at {ctx} must be a timezone-aware ISO-8601 string"
        )
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise SlackLoadError(
            f"Invalid ISO-8601 '{field_name}' value '{value}' at {ctx}: {exc}"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SlackLoadError(
            f"Naive timestamp '{value}' in '{field_name}' at {ctx} must include timezone"
        )
    return parsed.astimezone(timezone.utc)
