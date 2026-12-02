from __future__ import annotations

import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.schemas.evidence import Evidence, SourceType

SUPPORTED_CSV_EXTENSIONS: frozenset[str] = frozenset({".csv"})

_GIFTING_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "timestamp_utc",
        "viewer_id",
        "viewer_created_at",
        "viewer_ip",
        "creator_id",
        "item_type",
        "amount_inr",
    }
)

_PAYMENT_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "timestamp_utc",
        "txn_id",
        "gateway_ref",
        "event_type",
        "amount_inr",
        "status",
        "error_code",
    }
)

_OPTIONAL_EMPTY_COLUMNS: frozenset[str] = frozenset({"error_code"})


class CsvLoadError(Exception):
    """Raised when a CSV event file cannot be read or fails schema/row validation."""


def load_csv_file(
    path: Path | str,
    dataset_dir: Path | str | None = None,
) -> list[Evidence]:
    """Load a CSV event file into Evidence records using physical csv.reader.line_num tracking."""
    file_path = Path(path)
    if not file_path.exists():
        raise CsvLoadError(f"CSV file does not exist: {file_path}")
    if not file_path.is_file():
        raise CsvLoadError(f"CSV path is not a file: {file_path}")

    if file_path.suffix.lower() not in SUPPORTED_CSV_EXTENSIONS:
        raise CsvLoadError(
            f"Unsupported CSV extension '{file_path.suffix}' for '{file_path.name}'"
        )

    source_file = _resolve_source_file(file_path, dataset_dir)
    return _read_csv_records(file_path, source_file)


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


def _read_csv_records(file_path: Path, source_file: str) -> list[Evidence]:
    """Stream CSV rows while tracking physical 1-based file line numbers."""
    records: list[Evidence] = []
    reader: Any = None
    try:
        with file_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh, strict=True)
            header = _read_and_validate_header(reader, file_path.name)
            if header is None:
                return []

            prev_line_num = reader.line_num
            row_number = 0
            for raw_row in reader:
                line_start = prev_line_num + 1
                line_end = reader.line_num
                prev_line_num = line_end

                if not raw_row or (len(raw_row) == 1 and not raw_row[0].strip()):
                    continue

                row_number += 1
                if len(raw_row) != len(header):
                    raise CsvLoadError(
                        f"Column count mismatch at '{file_path.name}:{line_start}': "
                        f"expected {len(header)}, got {len(raw_row)}"
                    )

                row_map = dict(zip(header, raw_row))
                records.append(
                    _build_csv_evidence(
                        row_map=row_map,
                        header=header,
                        filename=file_path.name,
                        source_file=source_file,
                        line_number=line_start,
                        line_end=line_end,
                        row_number=row_number,
                    )
                )
    except (OSError, UnicodeDecodeError) as exc:
        raise CsvLoadError(f"Failed to read UTF-8 CSV file '{file_path.name}': {exc}") from exc
    except csv.Error as exc:
        line_ctx = f" near line {reader.line_num}" if reader is not None else ""
        raise CsvLoadError(
            f"Malformed CSV syntax in '{file_path.name}'{line_ctx}: {exc}"
        ) from exc

    return records


def _read_and_validate_header(reader: Any, filename: str) -> list[str] | None:
    """Read header row (skipping leading blank lines) and validate column names."""
    header: list[str] | None = None
    for raw_row in reader:
        if not raw_row or (len(raw_row) == 1 and not raw_row[0].strip()):
            continue
        header = raw_row
        break

    if header is None:
        return None

    cleaned_header: list[str] = []
    seen: set[str] = set()
    for col_idx, col_name in enumerate(header, start=1):
        trimmed = col_name.strip()
        if not trimmed:
            raise CsvLoadError(
                f"Blank column header at position {col_idx} in '{filename}:{reader.line_num}'"
            )
        if trimmed in seen:
            raise CsvLoadError(
                f"Duplicate column header '{trimmed}' in '{filename}:{reader.line_num}'"
            )
        seen.add(trimmed)
        cleaned_header.append(trimmed)

    if "timestamp_utc" not in seen:
        raise CsvLoadError(f"Missing required 'timestamp_utc' column in '{filename}'")

    if filename == "gifting_events.csv":
        missing = sorted(_GIFTING_REQUIRED_COLUMNS - seen)
        if missing:
            raise CsvLoadError(
                f"Missing required gifting_events columns in '{filename}': {', '.join(missing)}"
            )
    elif filename == "payment_gateway.csv":
        missing = sorted(_PAYMENT_REQUIRED_COLUMNS - seen)
        if missing:
            raise CsvLoadError(
                f"Missing required payment_gateway columns in '{filename}': {', '.join(missing)}"
            )

    return cleaned_header


def _build_csv_evidence(
    *,
    row_map: dict[str, str],
    header: list[str],
    filename: str,
    source_file: str,
    line_number: int,
    line_end: int,
    row_number: int,
) -> Evidence:
    """Validate row fields and build a normalized Evidence object."""
    for col in header:
        if col not in _OPTIONAL_EMPTY_COLUMNS and not row_map[col].strip():
            raise CsvLoadError(
                f"Missing or blank required field '{col}' at '{filename}:{line_number}'"
            )

    timestamp_dt = _parse_aware_iso_timestamp(
        row_map["timestamp_utc"],
        field_name="timestamp_utc",
        filename=filename,
        line_number=line_number,
    )

    viewer_created_dt: datetime | None = None
    if "viewer_created_at" in row_map:
        viewer_created_dt = _parse_aware_iso_timestamp(
            row_map["viewer_created_at"],
            field_name="viewer_created_at",
            filename=filename,
            line_number=line_number,
        )

    amount_decimal: Decimal | None = None
    if "amount_inr" in row_map:
        amount_decimal = _parse_decimal(
            row_map["amount_inr"],
            field_name="amount_inr",
            filename=filename,
            line_number=line_number,
        )

    content_lines: list[str] = []
    for col in header:
        val = row_map[col]
        if col == "timestamp_utc":
            rendered = _format_utc_iso(timestamp_dt)
        elif col == "viewer_created_at" and viewer_created_dt is not None:
            rendered = _format_utc_iso(viewer_created_dt)
        else:
            rendered = val
        content_lines.append(f"{col}: {rendered}")

    metadata: dict[str, Any] = {
        "filename": filename,
        "format": "csv",
        "line_number": line_number,
        "line_end": line_end,
        "row_number": row_number,
    }
    for col in header:
        metadata[col] = row_map[col]

    if amount_decimal is not None:
        metadata["amount_inr_decimal"] = amount_decimal
    if viewer_created_dt is not None:
        metadata["viewer_created_at_utc"] = viewer_created_dt

    record_id = f"L{line_number}"
    return Evidence(
        evidence_id=f"csv:{filename}:{line_number}",
        source_type=SourceType.CSV,
        source_file=source_file,
        source_record_id=record_id,
        content="\n".join(content_lines),
        timestamp_utc=timestamp_dt,
        citation=f"[LOG: {filename}:{line_number}]",
        metadata=metadata,
    )


def _parse_aware_iso_timestamp(
    value: str,
    *,
    field_name: str,
    filename: str,
    line_number: int,
) -> datetime:
    """Parse a timezone-aware ISO-8601 timestamp string and normalize to UTC."""
    trimmed = value.strip()
    if not trimmed:
        raise CsvLoadError(f"Empty '{field_name}' at '{filename}:{line_number}'")
    try:
        parsed = datetime.fromisoformat(trimmed)
    except ValueError as exc:
        raise CsvLoadError(
            f"Invalid ISO-8601 '{field_name}' value '{value}' at '{filename}:{line_number}': {exc}"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise CsvLoadError(
            f"Naive timestamp '{value}' in '{field_name}' at '{filename}:{line_number}' must include timezone"
        )
    return parsed.astimezone(timezone.utc)


def _parse_decimal(
    value: str,
    *,
    field_name: str,
    filename: str,
    line_number: int,
) -> Decimal:
    """Parse a finite Decimal value from a numeric CSV string."""
    trimmed = value.strip()
    try:
        parsed = Decimal(trimmed)
    except (InvalidOperation, ValueError) as exc:
        raise CsvLoadError(
            f"Invalid decimal '{field_name}' value '{value}' at '{filename}:{line_number}': {exc}"
        ) from exc
    if not parsed.is_finite():
        raise CsvLoadError(
            f"Non-finite decimal '{field_name}' value '{value}' at '{filename}:{line_number}'"
        )
    return parsed


def _format_utc_iso(dt: datetime) -> str:
    """Format a timezone-aware datetime as an ISO-8601 UTC string ending in Z."""
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
