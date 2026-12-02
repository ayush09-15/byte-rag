from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.ingestion.loaders.logs import LogLoadError, load_log_file
from app.schemas.evidence import Evidence, SourceType

DEFAULT_LOGS_SUBDIR = Path("logs")
CLOUD_ACL_AUDIT_FILENAME = "cloud_acl_audit.json"
SUPPORTED_AUDIT_LOG_FILENAMES: frozenset[str] = frozenset(
    {
        "cloud_acl_audit.json",
        "auth_access.log",
        "moderation_audit.log",
        "rtmp_ingest.log",
    }
)
DEFAULT_LOG_LIMIT = 100
MAX_LOG_LIMIT = 100


class LogInvestigationError(Exception):
    """Raised when log investigation validation, file resolution, or log loading fails."""


@dataclass(frozen=True)
class LogQueryResult:
    """Structured records, full-scan aggregates, and LOG Evidence for deterministic queries."""

    query_name: str
    total_matches: int
    counts_by_action: dict[str, int]
    counts_by_bucket: dict[str, int]
    counts_by_resource: dict[str, int]
    counts_by_object_key: dict[str, int]
    counts_by_actor_ip: dict[str, int]
    records: tuple[dict[str, Any], ...]
    evidences: tuple[Evidence, ...]


@dataclass(frozen=True)
class BucketExposureResult:
    """Structured summary for S3 bucket public ACL exposure and anonymous downloads."""

    query_name: str
    target_bucket: str | None
    exposure_events: tuple[dict[str, Any], ...]
    remediation_events: tuple[dict[str, Any], ...]
    anonymous_download_count: int
    total_matches: int
    counts_by_action: dict[str, int]
    counts_by_bucket: dict[str, int]
    counts_by_resource: dict[str, int]
    counts_by_object_key: dict[str, int]
    counts_by_actor_ip: dict[str, int]
    records: tuple[dict[str, Any], ...]
    evidences: tuple[Evidence, ...]


class LogInvestigator:
    """Deterministic log retriever delegating parsing to BYTE's log loader."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        logs_dir: Path | str | None = None,
        default_limit: int = DEFAULT_LOG_LIMIT,
    ) -> None:
        self.default_limit = _validate_and_clamp_limit(default_limit)
        resolved_settings = settings if settings is not None else get_settings()

        if logs_dir is not None:
            if isinstance(logs_dir, str) and not logs_dir.strip():
                raise LogInvestigationError("logs_dir must not be empty or whitespace-only.")
            resolved_logs_dir = Path(logs_dir).resolve()
            resolved_dataset_dir = resolved_logs_dir.parent
        else:
            resolved_dataset_dir = resolved_settings.resolved_dataset_dir
            resolved_logs_dir = (resolved_dataset_dir / DEFAULT_LOGS_SUBDIR).resolve()

        if not resolved_logs_dir.exists():
            raise LogInvestigationError(f"Logs directory does not exist: {resolved_logs_dir}")
        if not resolved_logs_dir.is_dir():
            raise LogInvestigationError(f"Logs path is not a directory: {resolved_logs_dir}")

        self.dataset_dir = resolved_dataset_dir
        self.logs_dir = resolved_logs_dir

    def public_bucket_exposure_summary(
        self,
        bucket: str | None = None,
        *,
        limit: int | None = None,
    ) -> BucketExposureResult:
        """Analyze cloud_acl_audit.json for public-read ACL exposure, anonymous GET_OBJECTs, and remediation."""
        effective_limit = (
            _validate_and_clamp_limit(limit) if limit is not None else self.default_limit
        )
        normalized_bucket = _normalize_bucket_filter(bucket)

        acl_path = self._resolve_supported_file(CLOUD_ACL_AUDIT_FILENAME)
        loaded_evidences = self._load_log_evidences(acl_path)

        paired = [(ev, _evidence_to_log_record(ev)) for ev in loaded_evidences]
        if normalized_bucket is not None:
            paired = [(ev, rec) for ev, rec in paired if rec["bucket"] == normalized_bucket]

        raw_exposures = [(ev, rec) for ev, rec in paired if _is_public_acl_exposure(rec)]
        raw_downloads = [(ev, rec) for ev, rec in paired if _is_anonymous_get_object(rec)]

        if normalized_bucket is not None:
            target_buckets = {normalized_bucket}
            target_bucket: str | None = f"s3://{normalized_bucket}"
        else:
            bucket_download_counts: Counter[str] = Counter(
                rec["bucket"] for _, rec in raw_downloads if rec["bucket"] is not None
            )
            exposed_bucket_set = {
                rec["bucket"]
                for _, rec in (*raw_exposures, *raw_downloads)
                if rec["bucket"] is not None
            }
            if bucket_download_counts:
                primary_bucket = bucket_download_counts.most_common(1)[0][0]
                target_bucket = f"s3://{primary_bucket}"
            elif exposed_bucket_set:
                target_bucket = f"s3://{sorted(exposed_bucket_set)[0]}"
            else:
                target_bucket = None
            target_buckets = exposed_bucket_set

        matched_pairs: list[tuple[Evidence, dict[str, Any]]] = []
        exposure_events: list[dict[str, Any]] = []
        remediation_events: list[dict[str, Any]] = []
        download_count = 0

        for ev, rec in paired:
            if target_buckets and rec["bucket"] not in target_buckets:
                continue
            if _is_public_acl_exposure(rec):
                exposure_events.append(rec)
                matched_pairs.append((ev, rec))
            elif _is_anonymous_get_object(rec):
                download_count += 1
                matched_pairs.append((ev, rec))
            elif _is_acl_remediation(rec):
                remediation_events.append(rec)
                matched_pairs.append((ev, rec))

        aggregates = _compute_aggregates([rec for _, rec in matched_pairs])
        limited_records, limited_evidences = _slice_and_dedupe(
            matched_pairs,
            limit=effective_limit,
        )

        return BucketExposureResult(
            query_name="public_bucket_exposure_summary",
            target_bucket=target_bucket,
            exposure_events=tuple(exposure_events),
            remediation_events=tuple(remediation_events),
            anonymous_download_count=download_count,
            total_matches=len(matched_pairs),
            counts_by_action=aggregates["counts_by_action"],
            counts_by_bucket=aggregates["counts_by_bucket"],
            counts_by_resource=aggregates["counts_by_resource"],
            counts_by_object_key=aggregates["counts_by_object_key"],
            counts_by_actor_ip=aggregates["counts_by_actor_ip"],
            records=limited_records,
            evidences=limited_evidences,
        )

    def cloud_acl_events(
        self,
        *,
        action: str | None = None,
        bucket: str | None = None,
        anonymous_only: bool = False,
        actor_ip: str | None = None,
        limit: int | None = None,
    ) -> LogQueryResult:
        """Query cloud_acl_audit.json using deterministic exact filters with full aggregates."""
        if not isinstance(anonymous_only, bool):
            raise LogInvestigationError("anonymous_only must be a boolean.")
        effective_limit = (
            _validate_and_clamp_limit(limit) if limit is not None else self.default_limit
        )
        normalized_action = _normalize_optional_filter(action, "action")
        normalized_bucket = _normalize_bucket_filter(bucket)
        normalized_ip = _normalize_optional_filter(actor_ip, "actor_ip")

        acl_path = self._resolve_supported_file(CLOUD_ACL_AUDIT_FILENAME)
        loaded_evidences = self._load_log_evidences(acl_path)

        matched_pairs: list[tuple[Evidence, dict[str, Any]]] = []
        for ev in loaded_evidences:
            rec = _evidence_to_log_record(ev)
            if normalized_action is not None and rec["action"] != normalized_action:
                continue
            if normalized_bucket is not None and rec["bucket"] != normalized_bucket:
                continue
            if normalized_ip is not None and rec["actor_ip"] != normalized_ip:
                continue
            if anonymous_only and not _is_anonymous_transfer(rec):
                continue
            matched_pairs.append((ev, rec))

        aggregates = _compute_aggregates([rec for _, rec in matched_pairs])
        limited_records, limited_evidences = _slice_and_dedupe(
            matched_pairs,
            limit=effective_limit,
        )

        return LogQueryResult(
            query_name="cloud_acl_events",
            total_matches=len(matched_pairs),
            counts_by_action=aggregates["counts_by_action"],
            counts_by_bucket=aggregates["counts_by_bucket"],
            counts_by_resource=aggregates["counts_by_resource"],
            counts_by_object_key=aggregates["counts_by_object_key"],
            counts_by_actor_ip=aggregates["counts_by_actor_ip"],
            records=limited_records,
            evidences=limited_evidences,
        )

    def log_events_by_entity(
        self,
        entity_or_ip: str,
        *,
        log_filename: str | None = None,
        limit: int | None = None,
    ) -> LogQueryResult:
        """Exact-token lookup across supported audit logs preserving filenames and line numbers."""
        token = _normalize_optional_filter(entity_or_ip, "entity_or_ip")
        if token is None:
            raise LogInvestigationError("entity_or_ip must be a non-empty string.")
        if any(ch.isspace() for ch in token):
            raise LogInvestigationError("entity_or_ip must be a single non-whitespace token.")

        effective_limit = (
            _validate_and_clamp_limit(limit) if limit is not None else self.default_limit
        )

        if log_filename is not None:
            target_paths = [self._resolve_supported_file(log_filename)]
        else:
            target_paths = [
                candidate
                for name in sorted(SUPPORTED_AUDIT_LOG_FILENAMES)
                if (candidate := (self.logs_dir / name)).is_file()
            ]
            if not target_paths:
                raise LogInvestigationError(
                    f"No supported audit log files found in: {self.logs_dir}"
                )

        token_pattern = re.compile(rf"(?<![A-Za-z0-9_.-]){re.escape(token)}(?![A-Za-z0-9_.-])")
        matched_pairs: list[tuple[Evidence, dict[str, Any]]] = []

        for file_path in target_paths:
            for ev in self._load_log_evidences(file_path):
                if _evidence_matches_exact_token(ev, token, token_pattern):
                    matched_pairs.append((ev, _evidence_to_log_record(ev)))

        aggregates = _compute_aggregates([rec for _, rec in matched_pairs])
        limited_records, limited_evidences = _slice_and_dedupe(
            matched_pairs,
            limit=effective_limit,
        )

        return LogQueryResult(
            query_name="log_events_by_entity",
            total_matches=len(matched_pairs),
            counts_by_action=aggregates["counts_by_action"],
            counts_by_bucket=aggregates["counts_by_bucket"],
            counts_by_resource=aggregates["counts_by_resource"],
            counts_by_object_key=aggregates["counts_by_object_key"],
            counts_by_actor_ip=aggregates["counts_by_actor_ip"],
            records=limited_records,
            evidences=limited_evidences,
        )

    def _resolve_supported_file(self, filename: object) -> Path:
        if not isinstance(filename, str) or not filename.strip():
            raise LogInvestigationError("Log filename must be a non-empty string.")
        cleaned = filename.strip()
        if cleaned != Path(cleaned).name or cleaned not in SUPPORTED_AUDIT_LOG_FILENAMES:
            raise LogInvestigationError(
                f"Unsupported audit log filename '{filename}'. "
                f"Supported files: {', '.join(sorted(SUPPORTED_AUDIT_LOG_FILENAMES))}."
            )
        resolved = (self.logs_dir / cleaned).resolve()
        if not resolved.exists() or not resolved.is_file():
            raise LogInvestigationError(f"Required log file does not exist: {resolved}")
        return resolved

    def _load_log_evidences(self, file_path: Path) -> list[Evidence]:
        try:
            return load_log_file(file_path, dataset_dir=self.dataset_dir)
        except LogLoadError as exc:
            raise LogInvestigationError(str(exc)) from None


def _validate_and_clamp_limit(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise LogInvestigationError("limit must be a positive integer.")
    return min(value, MAX_LOG_LIMIT)


def _normalize_optional_filter(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise LogInvestigationError(f"{name} must be a non-empty string when provided.")
    return value.strip()


def _normalize_bucket_filter(bucket: object) -> str | None:
    if bucket is None:
        return None
    if not isinstance(bucket, str) or not bucket.strip():
        raise LogInvestigationError("bucket must be a non-empty string when provided.")
    cleaned = bucket.strip()
    if cleaned.lower().startswith("s3://"):
        cleaned = cleaned[5:]
    cleaned = cleaned.strip("/")
    if not cleaned or "/" in cleaned:
        raise LogInvestigationError(
            f"Invalid S3 bucket filter {bucket!r}; expected bucket name or 's3://<bucket>'."
        )
    return cleaned


def _parse_s3_resource(resource: object) -> tuple[str | None, str | None]:
    if not isinstance(resource, str):
        return None, None
    text = resource.strip()
    if not text.lower().startswith("s3://"):
        return None, None
    remainder = text[5:].strip("/")
    if not remainder:
        return None, None
    if "/" not in remainder:
        return remainder, None
    bucket, object_key = remainder.split("/", 1)
    return (bucket or None), (object_key or None)


def _evidence_to_log_record(ev: Evidence) -> dict[str, Any]:
    meta = ev.metadata
    raw_record = meta.get("record") if isinstance(meta.get("record"), dict) else {}
    raw_fields = meta.get("fields") if isinstance(meta.get("fields"), dict) else {}

    action = raw_record.get("action") or raw_fields.get("action") or meta.get("tag")
    status = raw_record.get("status") or raw_fields.get("status")
    resource = raw_record.get("resource") or raw_fields.get("target")
    actor_ip = raw_record.get("actor_ip") or raw_fields.get("ip")
    details = raw_record.get("details") or meta.get("raw_line") or ev.content

    bucket, object_key = _parse_s3_resource(resource)
    timestamp = (
        ev.timestamp_utc.isoformat().replace("+00:00", "Z")
        if ev.timestamp_utc is not None
        else None
    )

    return {
        "filename": meta.get("filename"),
        "line_number": meta.get("line_number"),
        "timestamp": timestamp,
        "action": action,
        "status": status,
        "resource": resource,
        "bucket": bucket,
        "object_key": object_key,
        "actor_ip": actor_ip,
        "details": details,
        "citation": ev.citation,
    }


def _is_public_acl_exposure(rec: dict[str, Any]) -> bool:
    if rec.get("action") != "PUT_BUCKET_ACL" or rec.get("status") != "SUCCESS":
        return False
    details = (rec.get("details") or "").lower()
    return "public-read" in details


def _is_acl_remediation(rec: dict[str, Any]) -> bool:
    if rec.get("action") != "PUT_BUCKET_ACL" or rec.get("status") != "SUCCESS":
        return False
    details = (rec.get("details") or "").lower()
    if "public-read" in details:
        return False
    return "restored to private" in details or "to private" in details or "acl set to private" in details


def _is_anonymous_transfer(rec: dict[str, Any]) -> bool:
    details = (rec.get("details") or "").lower()
    return "anonymous" in details


def _is_anonymous_get_object(rec: dict[str, Any]) -> bool:
    return (
        rec.get("action") == "GET_OBJECT"
        and rec.get("status") == "SUCCESS"
        and _is_anonymous_transfer(rec)
    )


def _evidence_matches_exact_token(
    ev: Evidence,
    token: str,
    token_pattern: re.Pattern[str],
) -> bool:
    entity_ids = ev.metadata.get("entity_ids")
    if isinstance(entity_ids, Sequence) and not isinstance(entity_ids, (str, bytes)):
        if token in entity_ids:
            return True

    if token_pattern.search(ev.content):
        return True

    raw_line = ev.metadata.get("raw_line")
    if isinstance(raw_line, str) and token_pattern.search(raw_line):
        return True

    return False


def _compute_aggregates(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts_by_action: Counter[str] = Counter()
    counts_by_bucket: Counter[str] = Counter()
    counts_by_resource: Counter[str] = Counter()
    counts_by_object_key: Counter[str] = Counter()
    counts_by_actor_ip: Counter[str] = Counter()

    for rec in records:
        if rec.get("action"):
            counts_by_action[str(rec["action"])] += 1
        if rec.get("bucket"):
            counts_by_bucket[str(rec["bucket"])] += 1
        if rec.get("resource"):
            counts_by_resource[str(rec["resource"])] += 1
        if rec.get("object_key"):
            counts_by_object_key[str(rec["object_key"])] += 1
        if rec.get("actor_ip"):
            counts_by_actor_ip[str(rec["actor_ip"])] += 1

    return {
        "counts_by_action": dict(counts_by_action),
        "counts_by_bucket": dict(counts_by_bucket),
        "counts_by_resource": dict(counts_by_resource),
        "counts_by_object_key": dict(counts_by_object_key),
        "counts_by_actor_ip": dict(counts_by_actor_ip),
    }


def _slice_and_dedupe(
    pairs: Sequence[tuple[Evidence, dict[str, Any]]],
    *,
    limit: int,
) -> tuple[tuple[dict[str, Any], ...], tuple[Evidence, ...]]:
    records: list[dict[str, Any]] = []
    evidences_by_id: dict[str, Evidence] = {}

    for ev, rec in pairs:
        if ev.evidence_id in evidences_by_id:
            continue
        evidences_by_id[ev.evidence_id] = ev
        records.append(rec)
        if len(records) >= limit:
            break

    return tuple(records), tuple(evidences_by_id.values())
