from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.schemas.evidence import Evidence, SourceType

SUPPORTED_LOG_EXTENSIONS: frozenset[str] = frozenset({".log", ".json", ".jsonl"})

_TAG_PREFIX_RE = re.compile(r"^\[([A-Za-z0-9_-]+)\]\s*(.*)$")
_KV_TOKEN_RE = re.compile(
    r'(?:^|\s)([A-Za-z_][A-Za-z0-9_]*)=("((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\'|(\S+))'
)
_ENTITY_ID_RE = re.compile(
    r"\b(?:EMP|CR|TXN|INC|AG|PRJ|CH|EM|SL|VW|VWR|PGW|STR|OVR)-[A-Za-z0-9_-]+\b|\bPG_ERR_\d+\b"
)
_SEVERITY_TAGS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARN", "WARNING", "ERROR", "CRITICAL"})
_PROMOTED_LOG_FIELDS: tuple[str, ...] = (
    "actor",
    "emp_id",
    "ip",
    "action",
    "target",
    "status",
    "creator_id",
    "node",
    "event",
)
_RESERVED_JSONL_KEYS: frozenset[str] = frozenset(
    {"filename", "format", "line_number", "record", "entity_ids"}
)


class LogLoadError(Exception):
    """Raised when a log or JSONL audit file cannot be read or fails validation."""


def load_log_file(
    path: Path | str,
    dataset_dir: Path | str | None = None,
) -> list[Evidence]:
    """Load a plain-text .log or JSONL (.json/.jsonl) file into Evidence records."""
    file_path = Path(path)
    if not file_path.exists():
        raise LogLoadError(f"Log file does not exist: {file_path}")
    if not file_path.is_file():
        raise LogLoadError(f"Log path is not a file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_LOG_EXTENSIONS:
        raise LogLoadError(
            f"Unsupported log extension '{file_path.suffix}' for '{file_path.name}'"
        )

    source_file = _resolve_source_file(file_path, dataset_dir)
    if suffix == ".log":
        return _load_plain_text_log(file_path, source_file)
    return _load_jsonl_log(file_path, source_file)


def _resolve_source_file(file_path: Path, dataset_dir: Path | str | None) -> str:
    """Resolve source_file relative to dataset_dir, falling back to logs/<filename>."""
    resolved = file_path.resolve()
    base_dir = (
        Path(dataset_dir).resolve()
        if dataset_dir is not None
        else get_settings().resolved_dataset_dir
    )
    try:
        return resolved.relative_to(base_dir).as_posix()
    except ValueError:
        parts = resolved.parts
        if "logs" in parts:
            idx = len(parts) - 1 - parts[::-1].index("logs")
            return Path(*parts[idx:]).as_posix()
        return f"logs/{file_path.name}"


def _load_plain_text_log(file_path: Path, source_file: str) -> list[Evidence]:
    """Parse a line-oriented plain-text .log file preserving physical 1-based line numbers."""
    records: list[Evidence] = []
    try:
        with file_path.open("r", encoding="utf-8") as fh:
            for line_number, raw in enumerate(fh, start=1):
                line = raw.rstrip("\r\n")
                if not line.strip():
                    continue
                records.append(_parse_plain_text_line(line, file_path.name, source_file, line_number))
    except (OSError, UnicodeDecodeError) as exc:
        raise LogLoadError(f"Failed to read UTF-8 log file '{file_path.name}': {exc}") from exc
    return records


def _parse_plain_text_line(
    line: str,
    filename: str,
    source_file: str,
    line_number: int,
) -> Evidence:
    """Parse one nonblank plain-text log line into an Evidence object."""
    parts = line.lstrip().split(None, 1)
    if len(parts) < 2:
        raise LogLoadError(
            f"Log line missing message body after timestamp in '{filename}:{line_number}'"
        )

    ts_token, remainder = parts
    timestamp_dt = _parse_aware_iso_timestamp(ts_token, filename, line_number)

    tag: str | None = None
    severity: str | None = None
    body_text = remainder
    tag_match = _TAG_PREFIX_RE.match(remainder)
    if tag_match:
        tag = tag_match.group(1)
        body_text = tag_match.group(2)
        if tag.upper() in _SEVERITY_TAGS:
            severity = tag.upper()

    kv_fields = _extract_kv_fields(body_text)
    entity_ids = sorted(set(_ENTITY_ID_RE.findall(line)))

    metadata: dict[str, Any] = {
        "filename": filename,
        "format": "log",
        "line_number": line_number,
        "raw_line": line,
        "fields": kv_fields,
        "entity_ids": entity_ids,
    }
    if tag is not None:
        metadata["tag"] = tag
    if severity is not None:
        metadata["severity"] = severity
    for key in _PROMOTED_LOG_FIELDS:
        if key in kv_fields:
            metadata[key] = kv_fields[key]

    return Evidence(
        evidence_id=f"log:{filename}:{line_number}",
        source_type=SourceType.LOG,
        source_file=source_file,
        source_record_id=f"L{line_number}",
        content=line,
        timestamp_utc=timestamp_dt,
        citation=f"[LOG: {filename}:{line_number}]",
        metadata=metadata,
    )


def _extract_kv_fields(text: str) -> dict[str, str]:
    """Extract quote-aware key=value pairs without failing on prose apostrophes."""
    fields: dict[str, str] = {}
    for match in _KV_TOKEN_RE.finditer(text):
        key = match.group(1)
        if match.group(3) is not None:
            value = match.group(3)
        elif match.group(4) is not None:
            value = match.group(4)
        else:
            value = match.group(5)
        fields[key] = value
    return fields


def _load_jsonl_log(file_path: Path, source_file: str) -> list[Evidence]:
    """Parse newline-delimited JSON objects preserving physical 1-based line numbers."""
    records: list[Evidence] = []
    try:
        with file_path.open("r", encoding="utf-8") as fh:
            for line_number, raw in enumerate(fh, start=1):
                line = raw.rstrip("\r\n")
                if not line.strip():
                    continue
                records.append(_parse_jsonl_line(line, file_path.name, source_file, line_number))
    except (OSError, UnicodeDecodeError) as exc:
        raise LogLoadError(f"Failed to read UTF-8 JSONL file '{file_path.name}': {exc}") from exc
    return records


def _parse_jsonl_line(
    line: str,
    filename: str,
    source_file: str,
    line_number: int,
) -> Evidence:
    """Parse and validate a single JSONL object line into an Evidence object."""
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError as exc:
        raise LogLoadError(f"Invalid JSON at '{filename}:{line_number}': {exc}") from exc

    if not isinstance(parsed, dict):
        raise LogLoadError(
            f"Expected JSON object at '{filename}:{line_number}', got {type(parsed).__name__}"
        )

    if "timestamp_utc" not in parsed:
        raise LogLoadError(f"Missing 'timestamp_utc' at '{filename}:{line_number}'")

    timestamp_dt = _parse_aware_iso_timestamp(parsed["timestamp_utc"], filename, line_number)
    entity_ids = sorted(set(_ENTITY_ID_RE.findall(line)))

    content_lines: list[str] = []
    for key, value in parsed.items():
        if key == "timestamp_utc":
            rendered = _format_utc_iso(timestamp_dt)
        elif isinstance(value, (dict, list)):
            rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
        else:
            rendered = str(value)
        content_lines.append(f"{key}: {rendered}")

    metadata: dict[str, Any] = {
        "filename": filename,
        "format": "jsonl",
        "line_number": line_number,
        "record": dict(parsed),
        "entity_ids": entity_ids,
    }
    for key, value in parsed.items():
        if key not in _RESERVED_JSONL_KEYS:
            metadata[key] = value

    return Evidence(
        evidence_id=f"log:{filename}:{line_number}",
        source_type=SourceType.LOG,
        source_file=source_file,
        source_record_id=f"L{line_number}",
        content="\n".join(content_lines),
        timestamp_utc=timestamp_dt,
        citation=f"[LOG: {filename}:{line_number}]",
        metadata=metadata,
    )


def _parse_aware_iso_timestamp(value: object, filename: str, line_number: int) -> datetime:
    """Parse a timezone-aware ISO-8601 timestamp string and normalize to UTC."""
    if not isinstance(value, str) or not value.strip():
        raise LogLoadError(
            f"Invalid or missing timestamp at '{filename}:{line_number}': {value!r}"
        )
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise LogLoadError(
            f"Invalid ISO-8601 timestamp '{value}' at '{filename}:{line_number}': {exc}"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise LogLoadError(
            f"Naive timestamp '{value}' at '{filename}:{line_number}' must include timezone"
        )
    return parsed.astimezone(timezone.utc)


def _format_utc_iso(dt: datetime) -> str:
    """Format a timezone-aware datetime as an ISO-8601 UTC string ending in Z."""
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
