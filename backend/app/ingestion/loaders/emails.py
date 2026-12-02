from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from app.core.config import get_settings
from app.schemas.evidence import Evidence, SourceType

_REQUIRED_EMAIL_FIELDS: frozenset[str] = frozenset(
    {
        "email_id",
        "thread_id",
        "timestamp_utc",
        "sender",
        "recipients",
        "cc",
        "subject",
        "body",
        "attachments",
    }
)


class EmailLoadError(Exception):
    """Raised when emails.json or referenced email attachments fail validation or loading."""


@dataclass(frozen=True)
class _ValidatedEmail:
    """Validated intermediate representation of a single email JSON object."""

    email_id: str
    thread_id: str
    timestamp_raw: str
    sender: str
    recipients: list[str]
    cc: list[str]
    subject: str
    body: str
    attachments: list[str]


def load_emails(
    emails_path: Path | str,
    attachments_dir: Path | str | None = None,
) -> list[Evidence]:
    """Load emails.json and referenced UTF-8 attachments into deterministic Evidence records."""
    emails_file = Path(emails_path)
    if not emails_file.exists():
        raise EmailLoadError(f"Emails file does not exist: {emails_file}")
    if not emails_file.is_file():
        raise EmailLoadError(f"Emails path is not a file: {emails_file}")

    raw_records = _read_emails_json(emails_file)
    resolved_attachments_dir = (
        Path(attachments_dir).resolve()
        if attachments_dir is not None
        else (emails_file.parent / "attachments").resolve()
    )
    email_source_file = _resolve_email_source_file(emails_file)

    records: list[Evidence] = []
    seen_email_ids: set[str] = set()

    for index, raw_record in enumerate(raw_records):
        validated = _validate_email_record(raw_record, index, seen_email_ids)
        seen_email_ids.add(validated.email_id)

        email_evidence = _build_email_evidence(validated, email_source_file)
        records.append(email_evidence)

        for filename in validated.attachments:
            attachment_evidence = _build_attachment_evidence(
                parent=validated,
                parent_timestamp=email_evidence.timestamp_utc,
                filename=filename,
                attachments_dir=resolved_attachments_dir,
            )
            records.append(attachment_evidence)

    return records


def _read_emails_json(emails_file: Path) -> list[object]:
    """Read and parse emails.json, enforcing UTF-8 and a top-level JSON list."""
    try:
        raw_text = emails_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EmailLoadError(f"Failed to read emails file '{emails_file}': {exc}") from exc

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise EmailLoadError(f"Malformed JSON in '{emails_file}': {exc}") from exc

    if not isinstance(parsed, list):
        raise EmailLoadError(
            f"Expected JSON root list in '{emails_file}', got {type(parsed).__name__}"
        )
    return parsed


def _resolve_email_source_file(emails_file: Path) -> str:
    """Resolve emails.json path relative to DATASET_DIR, defaulting to emails/<filename>."""
    resolved = emails_file.resolve()
    dataset_root = get_settings().resolved_dataset_dir
    try:
        return resolved.relative_to(dataset_root).as_posix()
    except ValueError:
        parts = resolved.parts
        if "emails" in parts:
            idx = len(parts) - 1 - parts[::-1].index("emails")
            return Path(*parts[idx:]).as_posix()
        return f"emails/{emails_file.name}"


def _validate_email_record(
    raw_record: object,
    index: int,
    seen_email_ids: set[str],
) -> _ValidatedEmail:
    """Validate structure, types, uniqueness, and required fields of one email object."""
    if not isinstance(raw_record, dict):
        raise EmailLoadError(
            f"Email record at index {index} must be a JSON object, got {type(raw_record).__name__}"
        )

    missing = sorted(_REQUIRED_EMAIL_FIELDS - raw_record.keys())
    if missing:
        raise EmailLoadError(
            f"Email record at index {index} missing required fields: {', '.join(missing)}"
        )

    email_id = _require_non_blank_str(raw_record["email_id"], "email_id", index)
    if email_id in seen_email_ids:
        raise EmailLoadError(f"Duplicate email_id '{email_id}' at index {index}")

    thread_id = _require_non_blank_str(raw_record["thread_id"], "thread_id", index, email_id)
    timestamp_raw = _require_non_blank_str(
        raw_record["timestamp_utc"], "timestamp_utc", index, email_id
    )
    sender = _require_non_blank_str(raw_record["sender"], "sender", index, email_id)
    recipients = _require_str_list(
        raw_record["recipients"],
        "recipients",
        index,
        email_id,
        allow_empty=False,
    )
    cc = _require_str_list(raw_record["cc"], "cc", index, email_id)
    subject = _require_non_blank_str(raw_record["subject"], "subject", index, email_id)
    body = _require_non_blank_str(raw_record["body"], "body", index, email_id)
    attachments = _validate_attachments_list(raw_record["attachments"], index, email_id)

    return _ValidatedEmail(
        email_id=email_id,
        thread_id=thread_id,
        timestamp_raw=timestamp_raw,
        sender=sender,
        recipients=recipients,
        cc=cc,
        subject=subject,
        body=body,
        attachments=attachments,
    )


def _require_non_blank_str(
    value: object,
    field_name: str,
    index: int,
    email_id: str | None = None,
) -> str:
    """Require a non-empty, non-whitespace string field."""
    loc = f"email '{email_id}' (index {index})" if email_id else f"index {index}"
    if not isinstance(value, str) or not value.strip():
        raise EmailLoadError(f"Invalid or empty '{field_name}' at {loc}")
    return value.strip()


def _require_str_list(
    value: object,
    field_name: str,
    index: int,
    email_id: str,
    *,
    allow_empty: bool = True,
) -> list[str]:
    """Require a list of non-empty strings, optionally requiring at least one item."""
    if not isinstance(value, list):
        raise EmailLoadError(
            f"Field '{field_name}' in email '{email_id}' (index {index}) must be a list"
        )
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise EmailLoadError(
                f"Invalid string entry in '{field_name}' for email '{email_id}' (index {index})"
            )
        cleaned.append(item.strip())
    if not allow_empty and not cleaned:
        raise EmailLoadError(
            f"Field '{field_name}' in email '{email_id}' (index {index}) must contain at least one non-empty string"
        )
    return cleaned


def _validate_attachments_list(value: object, index: int, email_id: str) -> list[str]:
    """Validate attachment list entries are unique, safe single-segment filenames."""
    filenames = _require_str_list(value, "attachments", index, email_id)
    seen: set[str] = set()
    for filename in filenames:
        if filename in seen:
            raise EmailLoadError(
                f"Duplicate attachment reference '{filename}' in email '{email_id}'"
            )
        _ensure_safe_filename(filename, email_id)
        seen.add(filename)
    return filenames


def _ensure_safe_filename(filename: str, email_id: str) -> None:
    """Reject path traversal, directory separators, or absolute paths in attachment names."""
    if (
        "\x00" in filename
        or "/" in filename
        or "\\" in filename
        or filename in {".", ".."}
        or Path(filename).is_absolute()
        or Path(filename).name != filename
    ):
        raise EmailLoadError(
            f"Unsafe attachment filename '{filename}' referenced in email '{email_id}'"
        )


def _build_email_evidence(email: _ValidatedEmail, source_file: str) -> Evidence:
    """Construct an Evidence model for a single validated email record."""
    header_lines = [
        f"Subject: {email.subject}",
        f"From: {email.sender}",
        f"To: {', '.join(email.recipients)}",
    ]
    if email.cc:
        header_lines.append(f"CC: {', '.join(email.cc)}")
    header_lines.extend(
        [
            f"Thread ID: {email.thread_id}",
            f"Timestamp (UTC): {email.timestamp_raw}",
        ]
    )
    if email.attachments:
        header_lines.append(f"Attachments: {', '.join(email.attachments)}")

    content = f"{'\n'.join(header_lines)}\n\n{email.body}"

    try:
        evidence = Evidence(
            evidence_id=f"email:{email.email_id}",
            source_type=SourceType.EMAIL,
            source_file=source_file,
            source_record_id=email.email_id,
            content=content,
            timestamp_utc=email.timestamp_raw,  # type: ignore[arg-type]
            citation=f"[EMAIL: {email.email_id}]",
            metadata={
                "email_id": email.email_id,
                "thread_id": email.thread_id,
                "sender": email.sender,
                "recipients": list(email.recipients),
                "cc": list(email.cc),
                "subject": email.subject,
                "attachments": list(email.attachments),
            },
        )
    except ValidationError as exc:
        raise EmailLoadError(
            f"Invalid Evidence payload for email '{email.email_id}': {exc}"
        ) from exc

    # Reflect normalized UTC timestamp string in content header if a non-UTC offset was given.
    if evidence.timestamp_utc is not None:
        normalized_ts = _format_utc_iso(evidence.timestamp_utc)
        if normalized_ts != email.timestamp_raw:
            updated_content = content.replace(
                f"Timestamp (UTC): {email.timestamp_raw}",
                f"Timestamp (UTC): {normalized_ts}",
                1,
            )
            evidence = evidence.model_copy(update={"content": updated_content})

    return evidence


def _format_utc_iso(dt: datetime) -> str:
    """Format a timezone-aware datetime as an ISO-8601 UTC string ending in Z."""
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _build_attachment_evidence(
    parent: _ValidatedEmail,
    parent_timestamp: datetime | None,
    filename: str,
    attachments_dir: Path,
) -> Evidence:
    """Safely resolve, read as UTF-8, and construct Evidence for a referenced attachment."""
    if not attachments_dir.exists() or not attachments_dir.is_dir():
        raise EmailLoadError(
            f"Attachments directory does not exist for email '{parent.email_id}': {attachments_dir}"
        )

    resolved_path = (attachments_dir / filename).resolve()
    if not resolved_path.is_relative_to(attachments_dir):
        raise EmailLoadError(
            f"Attachment path escapes attachments directory for '{filename}' in email '{parent.email_id}'"
        )
    if not resolved_path.exists() or not resolved_path.is_file():
        raise EmailLoadError(
            f"Missing attachment file '{filename}' referenced by email '{parent.email_id}'"
        )

    try:
        attachment_text = resolved_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EmailLoadError(
            f"Failed to read UTF-8 attachment '{filename}' for email '{parent.email_id}': {exc}"
        ) from exc

    line_count = len(attachment_text.splitlines())
    timestamp_str = (
        _format_utc_iso(parent_timestamp)
        if parent_timestamp is not None
        else parent.timestamp_raw
    )
    context_header = "\n".join(
        [
            f"Parent Email: {parent.email_id}",
            f"Thread ID: {parent.thread_id}",
            f"Subject: {parent.subject}",
            f"From: {parent.sender}",
            f"To: {', '.join(parent.recipients)}",
            f"Timestamp (UTC): {timestamp_str}",
            f"Attachment: {filename}",
        ]
    )
    content = f"{context_header}\n\n{attachment_text}" if attachment_text else context_header

    return Evidence(
        evidence_id=f"email_attachment:{parent.email_id}:{filename}",
        source_type=SourceType.EMAIL_ATTACHMENT,
        source_file=f"emails/attachments/{filename}",
        source_record_id=f"{parent.email_id}:{filename}",
        content=content,
        timestamp_utc=parent_timestamp,
        citation=f"[EMAIL: {parent.email_id}]",
        metadata={
            "filename": filename,
            "parent_email_id": parent.email_id,
            "thread_id": parent.thread_id,
            "sender": parent.sender,
            "recipients": list(parent.recipients),
            "cc": list(parent.cc),
            "subject": parent.subject,
            "line_count": line_count,
        },
    )
