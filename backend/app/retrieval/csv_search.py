from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.ingestion.loaders.csv_events import CsvLoadError, load_csv_file
from app.schemas.evidence import Evidence

DEFAULT_LOGS_SUBDIR = Path("logs")
GIFTING_EVENTS_FILENAME = "gifting_events.csv"
PAYMENT_GATEWAY_FILENAME = "payment_gateway.csv"
SUPPORTED_CSV_FILENAMES: frozenset[str] = frozenset(
    {
        GIFTING_EVENTS_FILENAME,
        PAYMENT_GATEWAY_FILENAME,
    }
)
DEFAULT_CSV_LIMIT = 100
MAX_CSV_LIMIT = 100


class CsvInvestigationError(Exception):
    """Raised when CSV investigation validation, file resolution, or parsing fails."""


@dataclass(frozen=True)
class CsvQueryResult:
    """Structured records, full-scan aggregates, and Evidence for deterministic CSV queries."""

    query_name: str
    filename: str
    total_matches: int
    total_amount_inr: str
    counts_by_key: dict[str, dict[str, int]]
    records: tuple[dict[str, Any], ...]
    evidences: tuple[Evidence, ...]


class CsvEventInvestigator:
    """Deterministic CSV event retriever delegating parsing to BYTE's CSV loader."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        logs_dir: Path | str | None = None,
        default_limit: int = DEFAULT_CSV_LIMIT,
    ) -> None:
        self.default_limit = _validate_and_clamp_limit(default_limit)
        resolved_settings = settings if settings is not None else get_settings()

        if logs_dir is not None:
            if isinstance(logs_dir, str) and not logs_dir.strip():
                raise CsvInvestigationError("logs_dir must not be empty or whitespace-only.")
            resolved_logs_dir = Path(logs_dir).resolve()
            resolved_dataset_dir = resolved_logs_dir.parent
        else:
            resolved_dataset_dir = resolved_settings.resolved_dataset_dir
            resolved_logs_dir = (resolved_dataset_dir / DEFAULT_LOGS_SUBDIR).resolve()

        if not resolved_logs_dir.exists():
            raise CsvInvestigationError(f"Logs directory does not exist: {resolved_logs_dir}")
        if not resolved_logs_dir.is_dir():
            raise CsvInvestigationError(f"Logs path is not a directory: {resolved_logs_dir}")

        self.dataset_dir = resolved_dataset_dir
        self.logs_dir = resolved_logs_dir

    def gifting_events(
        self,
        *,
        creator_id: str | None = None,
        viewer_id: str | None = None,
        viewer_ip: str | None = None,
        item_type: str | None = None,
        limit: int | None = None,
    ) -> CsvQueryResult:
        """Query gifting_events.csv deterministically with exact line-number citations."""
        norm_creator = _normalize_optional_filter(creator_id, "creator_id")
        norm_viewer = _normalize_optional_filter(viewer_id, "viewer_id")
        norm_ip = _normalize_optional_filter(viewer_ip, "viewer_ip")
        norm_item = _normalize_optional_filter(item_type, "item_type")
        effective_limit = (
            _validate_and_clamp_limit(limit) if limit is not None else self.default_limit
        )

        csv_path = self._resolve_supported_file(GIFTING_EVENTS_FILENAME)
        loaded = self._load_csv_evidences(csv_path)

        matched: list[tuple[Evidence, dict[str, Any]]] = []
        for ev in loaded:
            meta = ev.metadata
            if norm_creator is not None and str(meta.get("creator_id", "")).upper() != norm_creator.upper():
                continue
            if norm_viewer is not None and str(meta.get("viewer_id", "")).upper() != norm_viewer.upper():
                continue
            if norm_ip is not None and str(meta.get("viewer_ip", "")).strip() != norm_ip:
                continue
            if norm_item is not None and str(meta.get("item_type", "")).upper() != norm_item.upper():
                continue
            matched.append((ev, _evidence_to_record(ev)))

        return _build_result(
            query_name="gifting_events",
            filename=GIFTING_EVENTS_FILENAME,
            matched_pairs=matched,
            count_fields=("item_type", "creator_id", "viewer_id", "viewer_ip"),
            limit=effective_limit,
        )

    def payment_gateway_events(
        self,
        *,
        txn_id: str | None = None,
        gateway_ref: str | None = None,
        status: str | None = None,
        error_code: str | None = None,
        event_type: str | None = None,
        limit: int | None = None,
    ) -> CsvQueryResult:
        """Query payment_gateway.csv deterministically with exact line-number citations."""
        norm_txn = _normalize_optional_filter(txn_id, "txn_id")
        norm_ref = _normalize_optional_filter(gateway_ref, "gateway_ref")
        norm_status = _normalize_optional_filter(status, "status")
        norm_err = _normalize_optional_filter(error_code, "error_code")
        norm_event = _normalize_optional_filter(event_type, "event_type")
        effective_limit = (
            _validate_and_clamp_limit(limit) if limit is not None else self.default_limit
        )

        csv_path = self._resolve_supported_file(PAYMENT_GATEWAY_FILENAME)
        loaded = self._load_csv_evidences(csv_path)

        matched: list[tuple[Evidence, dict[str, Any]]] = []
        for ev in loaded:
            meta = ev.metadata
            if norm_txn is not None and str(meta.get("txn_id", "")).upper() != norm_txn.upper():
                continue
            if norm_ref is not None and str(meta.get("gateway_ref", "")).upper() != norm_ref.upper():
                continue
            if norm_status is not None and str(meta.get("status", "")).upper() != norm_status.upper():
                continue
            if norm_err is not None and str(meta.get("error_code", "")).upper() != norm_err.upper():
                continue
            if norm_event is not None and str(meta.get("event_type", "")).upper() != norm_event.upper():
                continue
            matched.append((ev, _evidence_to_record(ev)))

        return _build_result(
            query_name="payment_gateway_events",
            filename=PAYMENT_GATEWAY_FILENAME,
            matched_pairs=matched,
            count_fields=("event_type", "status", "error_code", "txn_id"),
            limit=effective_limit,
        )

    def events_by_entity(
        self,
        entity_or_ip: str,
        *,
        csv_filename: str | None = None,
        limit: int | None = None,
    ) -> CsvQueryResult:
        """Exact-token lookup across supported CSV files preserving line-number citations."""
        token = _normalize_optional_filter(entity_or_ip, "entity_or_ip")
        if token is None:
            raise CsvInvestigationError("entity_or_ip must be a non-empty string.")
        if any(ch.isspace() for ch in token):
            raise CsvInvestigationError("entity_or_ip must be a single non-whitespace token.")

        effective_limit = (
            _validate_and_clamp_limit(limit) if limit is not None else self.default_limit
        )

        if csv_filename is not None:
            target_paths = [self._resolve_supported_file(csv_filename)]
            label = csv_filename.strip()
        else:
            target_paths = [
                candidate
                for name in sorted(SUPPORTED_CSV_FILENAMES)
                if (candidate := (self.logs_dir / name)).is_file()
            ]
            if not target_paths:
                raise CsvInvestigationError(
                    f"No supported CSV event files found in: {self.logs_dir}"
                )
            label = "all_csv_events"

        token_pattern = re.compile(rf"(?<![A-Za-z0-9_.-]){re.escape(token)}(?![A-Za-z0-9_.-])", re.IGNORECASE)
        matched: list[tuple[Evidence, dict[str, Any]]] = []
        for path in target_paths:
            for ev in self._load_csv_evidences(path):
                if _evidence_matches_exact_token(ev, token, token_pattern):
                    matched.append((ev, _evidence_to_record(ev)))

        return _build_result(
            query_name="csv_events_by_entity",
            filename=label,
            matched_pairs=matched,
            count_fields=("filename", "item_type", "status", "error_code", "creator_id"),
            limit=effective_limit,
        )

    def _resolve_supported_file(self, filename: object) -> Path:
        if not isinstance(filename, str) or not filename.strip():
            raise CsvInvestigationError("CSV filename must be a non-empty string.")
        cleaned = filename.strip()
        if cleaned != Path(cleaned).name or cleaned not in SUPPORTED_CSV_FILENAMES:
            raise CsvInvestigationError(
                f"Unsupported CSV filename '{filename}'. "
                f"Supported files: {', '.join(sorted(SUPPORTED_CSV_FILENAMES))}."
            )
        resolved = (self.logs_dir / cleaned).resolve()
        if not resolved.exists() or not resolved.is_file():
            raise CsvInvestigationError(f"Required CSV file does not exist: {resolved}")
        return resolved

    def _load_csv_evidences(self, file_path: Path) -> list[Evidence]:
        try:
            return load_csv_file(file_path, dataset_dir=self.dataset_dir)
        except CsvLoadError as exc:
            raise CsvInvestigationError(str(exc)) from None


def _validate_and_clamp_limit(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CsvInvestigationError("limit must be a positive integer.")
    return min(value, MAX_CSV_LIMIT)


def _normalize_optional_filter(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise CsvInvestigationError(f"{name} must be a non-empty string when provided.")
    return value.strip()


def _evidence_matches_exact_token(
    ev: Evidence,
    token: str,
    pattern: re.Pattern[str],
) -> bool:
    meta = ev.metadata
    for value in meta.values():
        if isinstance(value, str) and value.strip().lower() == token.lower():
            return True
    return bool(pattern.search(ev.content))


def _evidence_to_record(ev: Evidence) -> dict[str, Any]:
    meta = dict(ev.metadata)
    amt_decimal = meta.get("amount_inr_decimal")
    return {
        **{k: v for k, v in meta.items() if k not in {"amount_inr_decimal", "viewer_created_at_utc"}},
        "amount_inr_decimal": str(amt_decimal) if amt_decimal is not None else meta.get("amount_inr"),
        "citation": ev.citation,
    }


def _build_result(
    *,
    query_name: str,
    filename: str,
    matched_pairs: Sequence[tuple[Evidence, dict[str, Any]]],
    count_fields: tuple[str, ...],
    limit: int,
) -> CsvQueryResult:
    total_amount = Decimal("0.00")
    counters: dict[str, Counter[str]] = {field: Counter() for field in count_fields}
    seen_ids: set[str] = set()
    sliced_records: list[dict[str, Any]] = []
    sliced_evidences: list[Evidence] = []

    for ev, rec in matched_pairs:
        amt = ev.metadata.get("amount_inr_decimal")
        if isinstance(amt, Decimal):
            total_amount += amt
        for field in count_fields:
            raw_val = rec.get(field)
            if isinstance(raw_val, str) and raw_val.strip():
                counters[field][raw_val.strip()] += 1
        if ev.evidence_id not in seen_ids and len(sliced_evidences) < limit:
            seen_ids.add(ev.evidence_id)
            sliced_records.append(rec)
            sliced_evidences.append(ev)

    counts_by_key = {
        field: dict(counter.most_common())
        for field, counter in counters.items()
        if counter
    }
    return CsvQueryResult(
        query_name=query_name,
        filename=filename,
        total_matches=len(matched_pairs),
        total_amount_inr=f"{total_amount:.2f}",
        counts_by_key=counts_by_key,
        records=tuple(sliced_records),
        evidences=tuple(sliced_evidences),
    )
