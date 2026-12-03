from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.schemas.evidence import Evidence, SourceType

DEFAULT_DB_SUBPATH = Path("database") / "mwi_enterprise.db"
SQL_SOURCE_FILE = "database/mwi_enterprise.db"
DEFAULT_SQL_TIMEOUT_SECONDS = 5.0
DEFAULT_SQL_LIMIT = 25
MAX_SQL_LIMIT = 100
_PROGRESS_HANDLER_STEP = 1000

ALLOWED_SQL_OPERATIONS: frozenset[str] = frozenset(
    {
        "unverified_paid_payouts",
        "payout_detail",
        "creator_overview",
        "creator_by_handle",
        "creator_payouts",
        "fraud_overrides_by_creator",
        "employee_profile",
        "employee_by_ip",
        "employee_by_name",
        "agency_detail",
        "agencies_list",
        "incident_detail",
        "incidents_list",
        "dmca_strike_detail",
        "dmca_strikes_by_creator",
        "dmca_strikes_list",
        "transaction_detail",
        "transactions_by_creator",
        "transactions_by_viewer",
        "project_detail",
        "projects_list",
        "role_permission_detail",
        "role_permissions_by_employee",
    }
)


class SQLiteInvestigationError(Exception):
    """Raised when read-only SQLite validation, allowlist checks, or execution fail."""


@dataclass(frozen=True)
class SQLQueryResult:
    """Structured rows and deduplicated SQL Evidence records from an allowlisted query."""

    query_name: str
    rows: tuple[dict[str, Any], ...]
    evidences: tuple[Evidence, ...]


@dataclass(frozen=True)
class _OperationSpec:
    sql: str
    param_keys: frozenset[str]
    supports_limit: bool
    prepare_params: Callable[[Mapping[str, Any], int], tuple[Any, ...]]
    emit_evidences: Callable[[Mapping[str, Any], dict[str, Evidence]], None]


class SQLiteReadOnlyInvestigator:
    """Allowlisted, parameterized, strictly read-only SQLite investigator for MWI."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        db_path: Path | str | None = None,
        timeout_seconds: float = DEFAULT_SQL_TIMEOUT_SECONDS,
        default_limit: int = DEFAULT_SQL_LIMIT,
    ) -> None:
        self.timeout_seconds = _validate_positive_timeout(timeout_seconds)
        self.default_limit = _validate_and_clamp_limit(default_limit)

        resolved_path = _resolve_db_path(settings=settings, db_path=db_path)
        if not resolved_path.exists():
            raise SQLiteInvestigationError(
                f"SQLite database does not exist: {resolved_path}"
            )
        if not resolved_path.is_file():
            raise SQLiteInvestigationError(
                f"SQLite database path is not a file: {resolved_path}"
            )
        self.db_path = resolved_path

    def run_query(
        self,
        operation: str,
        *,
        limit: int | None = None,
        **params: Any,
    ) -> SQLQueryResult:
        """Execute an allowlisted read-only investigation operation and return rows + Evidence."""
        if not isinstance(operation, str) or not operation.strip():
            raise SQLiteInvestigationError("SQL operation name must be a non-empty string.")
        op_name = operation.strip()
        spec = _OPERATIONS.get(op_name)
        if spec is None:
            raise SQLiteInvestigationError(
                f"Unsupported SQL operation '{operation}'. "
                f"Allowed operations: {', '.join(sorted(ALLOWED_SQL_OPERATIONS))}."
            )

        unexpected_keys = sorted(set(params) - spec.param_keys)
        if unexpected_keys:
            raise SQLiteInvestigationError(
                f"Unexpected parameter(s) for '{op_name}': {', '.join(unexpected_keys)}."
            )

        if limit is not None and not spec.supports_limit:
            raise SQLiteInvestigationError(
                f"Operation '{op_name}' does not accept a 'limit' parameter."
            )
        effective_limit = (
            _validate_and_clamp_limit(limit) if limit is not None else self.default_limit
        )

        bound_params = spec.prepare_params(params, effective_limit)
        raw_rows = self._execute_read_only(spec.sql, bound_params)

        rows: list[dict[str, Any]] = []
        evidence_by_id: dict[str, Evidence] = {}
        for row in raw_rows:
            row_dict = dict(row)
            rows.append(row_dict)
            spec.emit_evidences(row_dict, evidence_by_id)

        return SQLQueryResult(
            query_name=op_name,
            rows=tuple(rows),
            evidences=tuple(evidence_by_id.values()),
        )

    def unverified_paid_payouts(
        self,
        *,
        min_net_inr: float | None = None,
        start_utc: datetime | str | None = None,
        end_utc: datetime | str | None = None,
        limit: int | None = None,
    ) -> SQLQueryResult:
        """Find PAID payouts for creators whose KYC status is not VERIFIED."""
        return self.run_query(
            "unverified_paid_payouts",
            min_net_inr=min_net_inr,
            start_utc=start_utc,
            end_utc=end_utc,
            limit=limit,
        )

    def payout_detail(self, payout_id: str) -> SQLQueryResult:
        """Look up a single payout joined with creator, approver, and optional agency details."""
        return self.run_query("payout_detail", payout_id=payout_id)

    def creator_overview(self, creator_id: str) -> SQLQueryResult:
        """Look up creator profile, channel status, optional agency, and payout/override counts."""
        return self.run_query("creator_overview", creator_id=creator_id)

    def creator_payouts(
        self,
        creator_id: str,
        *,
        limit: int | None = None,
    ) -> SQLQueryResult:
        """List payouts for a creator ordered by payment timestamp and payout ID."""
        return self.run_query("creator_payouts", creator_id=creator_id, limit=limit)

    def fraud_overrides_by_creator(
        self,
        creator_id: str,
        *,
        limit: int | None = None,
    ) -> SQLQueryResult:
        """List fraud overrides recorded for a creator."""
        return self.run_query(
            "fraud_overrides_by_creator",
            creator_id=creator_id,
            limit=limit,
        )

    def employee_profile(self, emp_id: str) -> SQLQueryResult:
        """Look up an employee record by employee ID."""
        return self.run_query("employee_profile", emp_id=emp_id)

    def employee_by_ip(self, workstation_ip: str) -> SQLQueryResult:
        """Look up employee records matching a workstation IPv4 address."""
        return self.run_query("employee_by_ip", workstation_ip=workstation_ip)

    def employee_by_name(self, name: str, *, limit: int | None = None) -> SQLQueryResult:
        """Look up employee records matching a partial or full employee name."""
        return self.run_query("employee_by_name", name=name, limit=limit)

    def creator_by_handle(self, handle: str) -> SQLQueryResult:
        """Look up a creator record by case-insensitive handle."""
        return self.run_query("creator_by_handle", handle=handle)

    def agency_detail(self, agency_id: str) -> SQLQueryResult:
        """Look up an agency record by agency ID."""
        return self.run_query("agency_detail", agency_id=agency_id)

    def agencies_list(self, *, limit: int | None = None) -> SQLQueryResult:
        """List all agencies with commission rates and contact emails."""
        return self.run_query("agencies_list", limit=limit)

    def incident_detail(self, incident_id: str) -> SQLQueryResult:
        """Look up a security/operational incident and its owner employee."""
        return self.run_query("incident_detail", incident_id=incident_id)

    def incidents_list(
        self,
        *,
        severity: str | None = None,
        limit: int | None = None,
    ) -> SQLQueryResult:
        """List incidents ordered by detection timestamp."""
        return self.run_query("incidents_list", severity=severity, limit=limit)

    def dmca_strike_detail(self, strike_id: str) -> SQLQueryResult:
        """Look up a single DMCA strike and associated creator."""
        return self.run_query("dmca_strike_detail", strike_id=strike_id)

    def dmca_strikes_by_creator(
        self,
        creator_id: str,
        *,
        limit: int | None = None,
    ) -> SQLQueryResult:
        """List DMCA strikes filed against a creator."""
        return self.run_query("dmca_strikes_by_creator", creator_id=creator_id, limit=limit)

    def dmca_strikes_list(
        self,
        *,
        status: str | None = None,
        limit: int | None = None,
    ) -> SQLQueryResult:
        """List DMCA strikes ordered by issue date."""
        return self.run_query("dmca_strikes_list", status=status, limit=limit)

    def transaction_detail(self, txn_id: str) -> SQLQueryResult:
        """Look up a single gifting/subscription transaction and creator."""
        return self.run_query("transaction_detail", txn_id=txn_id)

    def transactions_by_creator(
        self,
        creator_id: str,
        *,
        limit: int | None = None,
    ) -> SQLQueryResult:
        """List transactions credited to a creator."""
        return self.run_query("transactions_by_creator", creator_id=creator_id, limit=limit)

    def transactions_by_viewer(
        self,
        viewer_id: str,
        *,
        limit: int | None = None,
    ) -> SQLQueryResult:
        """List transactions initiated by a viewer."""
        return self.run_query("transactions_by_viewer", viewer_id=viewer_id, limit=limit)

    def project_detail(self, project_id: str) -> SQLQueryResult:
        """Look up a project record and its lead employee."""
        return self.run_query("project_detail", project_id=project_id)

    def projects_list(
        self,
        *,
        status: str | None = None,
        limit: int | None = None,
    ) -> SQLQueryResult:
        """List internal engineering/ops projects and lead employees."""
        return self.run_query("projects_list", status=status, limit=limit)

    def role_permission_detail(self, perm_id: str) -> SQLQueryResult:
        """Look up a single role permission grant and associated employee."""
        return self.run_query("role_permission_detail", perm_id=perm_id)

    def role_permissions_by_employee(
        self,
        emp_id: str,
        *,
        limit: int | None = None,
    ) -> SQLQueryResult:
        """List role permission grants/revocations for an employee."""
        return self.run_query(
            "role_permissions_by_employee",
            emp_id=emp_id,
            limit=limit,
        )

    def has_table(self, table_name: str) -> bool:
        """Return whether a table exists in the attached read-only SQLite database."""
        cleaned = _require_non_blank_id(table_name, "table_name")
        rows = self._execute_read_only(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
            (cleaned,),
        )
        return bool(rows)

    def _execute_read_only(
        self,
        sql: str,
        params: tuple[Any, ...],
    ) -> list[sqlite3.Row]:
        uri = f"{self.db_path.as_uri()}?mode=ro"
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON;")

            deadline = time.monotonic() + self.timeout_seconds
            conn.set_progress_handler(
                lambda: 1 if time.monotonic() > deadline else 0,
                _PROGRESS_HANDLER_STEP,
            )

            cursor = conn.execute(sql, params)
            return cursor.fetchall()
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "interrupted" in msg:
                raise SQLiteInvestigationError(
                    f"SQLite read-only query exceeded timeout ({self.timeout_seconds:g}s)."
                ) from None
            raise SQLiteInvestigationError(
                f"SQLite read-only query failed ({type(exc).__name__}): {exc}"
            ) from None
        except sqlite3.Error as exc:
            raise SQLiteInvestigationError(
                f"SQLite read-only database error ({type(exc).__name__}): {exc}"
            ) from None
        finally:
            if conn is not None:
                try:
                    conn.set_progress_handler(None, 0)
                finally:
                    conn.close()


def _resolve_db_path(*, settings: Settings | None, db_path: Path | str | None) -> Path:
    if db_path is not None:
        if isinstance(db_path, str) and not db_path.strip():
            raise SQLiteInvestigationError("db_path must not be empty or whitespace-only.")
        return Path(db_path).resolve()

    resolved_settings = settings if settings is not None else get_settings()
    return (resolved_settings.resolved_dataset_dir / DEFAULT_DB_SUBPATH).resolve()


def _validate_positive_timeout(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise SQLiteInvestigationError("timeout_seconds must be a finite positive number.")
    return float(value)


def _validate_and_clamp_limit(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SQLiteInvestigationError("limit must be a positive integer.")
    return min(value, MAX_SQL_LIMIT)


def _require_non_blank_id(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SQLiteInvestigationError(f"{name} must be a non-empty string.")
    return value.strip()


def _validate_optional_non_negative_number(value: object, name: str) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise SQLiteInvestigationError(f"{name} must be a finite non-negative number.")
    return float(value)


def _normalize_optional_utc_iso(value: object, name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise SQLiteInvestigationError(f"{name} datetime must be timezone-aware.")
        return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise SQLiteInvestigationError(f"{name} must not be empty or whitespace-only.")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise SQLiteInvestigationError(
                f"{name} must be a timezone-aware ISO 8601 timestamp."
            ) from exc
        if parsed.tzinfo is None:
            raise SQLiteInvestigationError(
                f"{name} must include a timezone offset (for example 'Z')."
            )
        return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raise SQLiteInvestigationError(f"{name} must be a datetime or ISO 8601 string.")


def _format_inr(amount: object) -> str:
    if isinstance(amount, (int, float)) and not isinstance(amount, bool) and math.isfinite(amount):
        return f"INR {amount:,.2f}"
    return f"INR {amount}"


def _add_evidence(evidence_by_id: dict[str, Evidence], evidence: Evidence) -> None:
    if evidence.evidence_id not in evidence_by_id:
        evidence_by_id[evidence.evidence_id] = evidence


def _emit_creator_evidence(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    creator_id = row["creator_id"]
    content = (
        f"Creator {creator_id} ({row['creator_handle']}): tier={row['creator_tier']}, "
        f"kyc_status={row['kyc_status']}, watch_hours_q3={row['watch_hours_q3']}, "
        f"ad_split_pct={row['ad_split_pct']}, agency_id={row['agency_id'] or 'none'}."
    )
    _add_evidence(
        out,
        Evidence(
            evidence_id=f"sql:creators:{creator_id}",
            source_type=SourceType.SQL,
            source_file=SQL_SOURCE_FILE,
            source_record_id=creator_id,
            content=content,
            timestamp_utc=None,
            citation=f"[SQL: creators:{creator_id}]",
            metadata={
                "table": "creators",
                "primary_key": "creator_id",
                "record_id": creator_id,
                "creator_id": creator_id,
                "handle": row["creator_handle"],
                "tier": row["creator_tier"],
                "watch_hours_q3": row["watch_hours_q3"],
                "kyc_status": row["kyc_status"],
                "agency_id": row["agency_id"],
                "ad_split_pct": row["ad_split_pct"],
            },
        ),
    )


def _emit_payout_evidence(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    payout_id = row["payout_id"]
    paid_at = row["paid_at"]
    approver = row["approved_by"] or "none"
    content = (
        f"Payout {payout_id} for creator {row['creator_id']}: status={row['payout_status']}, "
        f"gross={_format_inr(row['gross_inr'])}, "
        f"platform_fee={_format_inr(row['platform_fee_inr'])}, "
        f"net={_format_inr(row['net_inr'])}, "
        f"approved_by={approver}, paid_at={paid_at or 'unpaid'}."
    )
    _add_evidence(
        out,
        Evidence(
            evidence_id=f"sql:payouts:{payout_id}",
            source_type=SourceType.SQL,
            source_file=SQL_SOURCE_FILE,
            source_record_id=payout_id,
            content=content,
            timestamp_utc=paid_at,
            citation=f"[SQL: payouts:{payout_id}]",
            metadata={
                "table": "payouts",
                "primary_key": "payout_id",
                "record_id": payout_id,
                "payout_id": payout_id,
                "creator_id": row["creator_id"],
                "gross_inr": row["gross_inr"],
                "platform_fee_inr": row["platform_fee_inr"],
                "net_inr": row["net_inr"],
                "status": row["payout_status"],
                "approved_by": row["approved_by"],
                "paid_at": paid_at,
            },
        ),
    )


def _emit_employee_evidence(
    row: Mapping[str, Any],
    out: dict[str, Evidence],
    *,
    prefix: str = "approver_",
) -> None:
    emp_id = row.get(f"{prefix}emp_id")
    if not emp_id:
        return
    manager_id = row.get(f"{prefix}manager_id")
    content = (
        f"Employee {emp_id} ({row[f'{prefix}name']}): role={row[f'{prefix}role']}, "
        f"department={row[f'{prefix}department']}, email={row[f'{prefix}email']}, "
        f"workstation_ip={row[f'{prefix}workstation_ip']}, manager_id={manager_id or 'none'}."
    )
    _add_evidence(
        out,
        Evidence(
            evidence_id=f"sql:employees:{emp_id}",
            source_type=SourceType.SQL,
            source_file=SQL_SOURCE_FILE,
            source_record_id=emp_id,
            content=content,
            timestamp_utc=None,
            citation=f"[SQL: employees:{emp_id}]",
            metadata={
                "table": "employees",
                "primary_key": "emp_id",
                "record_id": emp_id,
                "emp_id": emp_id,
                "name": row[f"{prefix}name"],
                "role": row[f"{prefix}role"],
                "department": row[f"{prefix}department"],
                "email": row[f"{prefix}email"],
                "manager_id": manager_id,
                "workstation_ip": row[f"{prefix}workstation_ip"],
            },
        ),
    )


def _emit_agency_evidence(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    agency_id = row.get("agency_id")
    agency_name = row.get("agency_name")
    if not agency_id or agency_name is None:
        return
    created_at = row.get("agency_created_at")
    content = (
        f"Agency {agency_id} ({agency_name}): "
        f"commission_pct={row['agency_commission_pct']}, "
        f"contact_email={row['agency_contact_email']}."
    )
    _add_evidence(
        out,
        Evidence(
            evidence_id=f"sql:agencies:{agency_id}",
            source_type=SourceType.SQL,
            source_file=SQL_SOURCE_FILE,
            source_record_id=agency_id,
            content=content,
            timestamp_utc=created_at,
            citation=f"[SQL: agencies:{agency_id}]",
            metadata={
                "table": "agencies",
                "primary_key": "agency_id",
                "record_id": agency_id,
                "agency_id": agency_id,
                "name": agency_name,
                "contact_email": row["agency_contact_email"],
                "commission_pct": row["agency_commission_pct"],
                "created_at": created_at,
            },
        ),
    )


def _emit_payout_bundle(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    _emit_creator_evidence(row, out)
    _emit_payout_evidence(row, out)
    _emit_employee_evidence(row, out, prefix="approver_")
    _emit_agency_evidence(row, out)


def _emit_creator_overview_bundle(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    _emit_creator_evidence(row, out)
    creator_id = row["creator_id"]
    if row.get("channel_status_creator_id"):
        _add_evidence(
            out,
            Evidence(
                evidence_id=f"sql:channel_status:{creator_id}",
                source_type=SourceType.SQL,
                source_file=SQL_SOURCE_FILE,
                source_record_id=creator_id,
                content=(
                    f"Channel status for {creator_id}: is_live={bool(row['is_live'])}, "
                    f"strike_count={row['strike_count']}, "
                    f"discovery_throttle_flag={bool(row['discovery_throttle_flag'])}, "
                    f"updated_by={row['channel_updated_by'] or 'none'}."
                ),
                timestamp_utc=row["channel_updated_at"],
                citation=f"[SQL: channel_status:{creator_id}]",
                metadata={
                    "table": "channel_status",
                    "primary_key": "creator_id",
                    "record_id": creator_id,
                    "creator_id": creator_id,
                    "is_live": row["is_live"],
                    "strike_count": row["strike_count"],
                    "discovery_throttle_flag": row["discovery_throttle_flag"],
                    "updated_by": row["channel_updated_by"],
                    "updated_at": row["channel_updated_at"],
                },
            ),
        )
    _emit_agency_evidence(row, out)


def _emit_fraud_override_bundle(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    override_id = row["override_id"]
    _add_evidence(
        out,
        Evidence(
            evidence_id=f"sql:fraud_overrides:{override_id}",
            source_type=SourceType.SQL,
            source_file=SQL_SOURCE_FILE,
            source_record_id=override_id,
            content=(
                f"Fraud override {override_id} for creator {row['creator_id']} "
                f"by analyst {row['analyst_id']}: {row['reason']}."
            ),
            timestamp_utc=row["override_created_at"],
            citation=f"[SQL: fraud_overrides:{override_id}]",
            metadata={
                "table": "fraud_overrides",
                "primary_key": "override_id",
                "record_id": override_id,
                "override_id": override_id,
                "creator_id": row["creator_id"],
                "analyst_id": row["analyst_id"],
                "reason": row["reason"],
                "created_at": row["override_created_at"],
            },
        ),
    )
    _emit_creator_evidence(row, out)
    _emit_employee_evidence(row, out, prefix="analyst_")


def _emit_employee_only_bundle(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    _emit_employee_evidence(row, out, prefix="")


def _emit_agency_only_bundle(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    _emit_agency_evidence(row, out)


def _emit_incident_bundle(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    incident_id = row["incident_id"]
    _add_evidence(
        out,
        Evidence(
            evidence_id=f"sql:incidents:{incident_id}",
            source_type=SourceType.SQL,
            source_file=SQL_SOURCE_FILE,
            source_record_id=incident_id,
            content=(
                f"Incident {incident_id} ({row['severity']}): {row['title']}; "
                f"detected_at={row['detected_at']}, "
                f"notified_at={row['notified_at'] or 'unnotified'}, "
                f"owner_id={row['owner_id']}."
            ),
            timestamp_utc=row["detected_at"],
            citation=f"[SQL: incidents:{incident_id}]",
            metadata={
                "table": "incidents",
                "primary_key": "incident_id",
                "record_id": incident_id,
                "incident_id": incident_id,
                "title": row["title"],
                "severity": row["severity"],
                "detected_at": row["detected_at"],
                "notified_at": row["notified_at"],
                "owner_id": row["owner_id"],
            },
        ),
    )
    _emit_employee_evidence(row, out, prefix="owner_")


def _emit_dmca_strike_bundle(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    strike_id = row["strike_id"]
    _add_evidence(
        out,
        Evidence(
            evidence_id=f"sql:dmca_strikes:{strike_id}",
            source_type=SourceType.SQL,
            source_file=SQL_SOURCE_FILE,
            source_record_id=strike_id,
            content=(
                f"DMCA strike {strike_id} on creator {row['creator_id']}: "
                f"claimant={row['claimant']}, status={row['strike_status']}, "
                f"content_reference={row['content_reference']}, issued_at={row['issued_at']}."
            ),
            timestamp_utc=row["issued_at"],
            citation=f"[SQL: dmca_strikes:{strike_id}]",
            metadata={
                "table": "dmca_strikes",
                "primary_key": "strike_id",
                "record_id": strike_id,
                "strike_id": strike_id,
                "creator_id": row["creator_id"],
                "claimant": row["claimant"],
                "content_reference": row["content_reference"],
                "issued_at": row["issued_at"],
                "status": row["strike_status"],
            },
        ),
    )
    _emit_creator_evidence(row, out)


def _emit_transaction_bundle(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    txn_id = row["txn_id"]
    _add_evidence(
        out,
        Evidence(
            evidence_id=f"sql:transactions:{txn_id}",
            source_type=SourceType.SQL,
            source_file=SQL_SOURCE_FILE,
            source_record_id=txn_id,
            content=(
                f"Transaction {txn_id} ({row['txn_status']}): "
                f"viewer_id={row['viewer_id']} -> creator_id={row['creator_id']}, "
                f"item_type={row['item_type']}, amount={_format_inr(row['amount_inr'])}, "
                f"created_at={row['txn_created_at']}."
            ),
            timestamp_utc=row["txn_created_at"],
            citation=f"[SQL: transactions:{txn_id}]",
            metadata={
                "table": "transactions",
                "primary_key": "txn_id",
                "record_id": txn_id,
                "txn_id": txn_id,
                "viewer_id": row["viewer_id"],
                "creator_id": row["creator_id"],
                "item_type": row["item_type"],
                "amount_inr": row["amount_inr"],
                "status": row["txn_status"],
                "created_at": row["txn_created_at"],
            },
        ),
    )
    _emit_creator_evidence(row, out)


def _emit_project_bundle(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    project_id = row["project_id"]
    _add_evidence(
        out,
        Evidence(
            evidence_id=f"sql:projects:{project_id}",
            source_type=SourceType.SQL,
            source_file=SQL_SOURCE_FILE,
            source_record_id=project_id,
            content=(
                f"Project {project_id} ({row['project_name']}): "
                f"department={row['project_department']}, status={row['project_status']}, "
                f"lead_emp_id={row['lead_emp_id']}, target_date={row['target_date']}."
            ),
            timestamp_utc=row["target_date"],
            citation=f"[SQL: projects:{project_id}]",
            metadata={
                "table": "projects",
                "primary_key": "project_id",
                "record_id": project_id,
                "project_id": project_id,
                "name": row["project_name"],
                "lead_emp_id": row["lead_emp_id"],
                "department": row["project_department"],
                "status": row["project_status"],
                "target_date": row["target_date"],
            },
        ),
    )
    _emit_employee_evidence(row, out, prefix="lead_")


def _emit_role_permission_bundle(row: Mapping[str, Any], out: dict[str, Evidence]) -> None:
    perm_id = row["perm_id"]
    revoked_at = row.get("revoked_at")
    _add_evidence(
        out,
        Evidence(
            evidence_id=f"sql:role_permissions:{perm_id}",
            source_type=SourceType.SQL,
            source_file=SQL_SOURCE_FILE,
            source_record_id=perm_id,
            content=(
                f"Role permission {perm_id} for {row['emp_id']}: "
                f"scope={row['permission_scope']}, granted_at={row['granted_at']}, "
                f"revoked_at={revoked_at or 'active'}."
            ),
            timestamp_utc=row["granted_at"],
            citation=f"[SQL: role_permissions:{perm_id}]",
            metadata={
                "table": "role_permissions",
                "primary_key": "perm_id",
                "record_id": perm_id,
                "perm_id": perm_id,
                "emp_id": row["emp_id"],
                "permission_scope": row["permission_scope"],
                "granted_at": row["granted_at"],
                "revoked_at": revoked_at,
            },
        ),
    )
    _emit_employee_evidence(row, out, prefix="perm_")


_PAYOUT_JOIN_SELECT = """
SELECT
    p.payout_id,
    p.creator_id,
    p.gross_inr,
    p.platform_fee_inr,
    p.net_inr,
    p.status AS payout_status,
    p.approved_by,
    p.paid_at,
    c.handle AS creator_handle,
    c.tier AS creator_tier,
    c.watch_hours_q3,
    c.kyc_status,
    c.agency_id,
    c.ad_split_pct,
    e.emp_id AS approver_emp_id,
    e.name AS approver_name,
    e.role AS approver_role,
    e.department AS approver_department,
    e.email AS approver_email,
    e.manager_id AS approver_manager_id,
    e.workstation_ip AS approver_workstation_ip,
    a.name AS agency_name,
    a.contact_email AS agency_contact_email,
    a.commission_pct AS agency_commission_pct,
    a.created_at AS agency_created_at
FROM payouts AS p
INNER JOIN creators AS c ON p.creator_id = c.creator_id
LEFT JOIN employees AS e ON p.approved_by = e.emp_id
LEFT JOIN agencies AS a ON c.agency_id = a.agency_id
"""


_CREATOR_OVERVIEW_SELECT = """
SELECT
    c.creator_id,
    c.handle AS creator_handle,
    c.tier AS creator_tier,
    c.watch_hours_q3,
    c.kyc_status,
    c.agency_id,
    c.ad_split_pct,
    cs.creator_id AS channel_status_creator_id,
    cs.is_live,
    cs.strike_count,
    cs.discovery_throttle_flag,
    cs.updated_by AS channel_updated_by,
    cs.updated_at AS channel_updated_at,
    a.name AS agency_name,
    a.contact_email AS agency_contact_email,
    a.commission_pct AS agency_commission_pct,
    a.created_at AS agency_created_at,
    COALESCE(ps.total_payout_count, 0) AS total_payout_count,
    COALESCE(ps.paid_payout_count, 0) AS paid_payout_count,
    COALESCE(ps.frozen_payout_count, 0) AS frozen_payout_count,
    COALESCE(ps.pending_payout_count, 0) AS pending_payout_count,
    COALESCE(ps.total_paid_net_inr, 0.0) AS total_paid_net_inr,
    COALESCE(fo.fraud_override_count, 0) AS fraud_override_count
FROM creators AS c
LEFT JOIN channel_status AS cs ON c.creator_id = cs.creator_id
LEFT JOIN agencies AS a ON c.agency_id = a.agency_id
LEFT JOIN (
    SELECT
        creator_id,
        COUNT(*) AS total_payout_count,
        SUM(CASE WHEN UPPER(status) = 'PAID' THEN 1 ELSE 0 END) AS paid_payout_count,
        SUM(CASE WHEN UPPER(status) = 'FROZEN' THEN 1 ELSE 0 END) AS frozen_payout_count,
        SUM(CASE WHEN UPPER(status) = 'PENDING' THEN 1 ELSE 0 END) AS pending_payout_count,
        COALESCE(SUM(CASE WHEN UPPER(status) = 'PAID' THEN net_inr ELSE 0.0 END), 0.0) AS total_paid_net_inr
    FROM payouts
    GROUP BY creator_id
) AS ps ON c.creator_id = ps.creator_id
LEFT JOIN (
    SELECT creator_id, COUNT(*) AS fraud_override_count
    FROM fraud_overrides
    GROUP BY creator_id
) AS fo ON c.creator_id = fo.creator_id
"""

_EMPLOYEE_SELECT = """
SELECT
    emp_id,
    name,
    role,
    department,
    email,
    manager_id,
    workstation_ip
FROM employees
"""

_AGENCY_SELECT = """
SELECT
    agency_id,
    name AS agency_name,
    contact_email AS agency_contact_email,
    commission_pct AS agency_commission_pct,
    created_at AS agency_created_at
FROM agencies
"""

_INCIDENT_JOIN_SELECT = """
SELECT
    i.incident_id,
    i.title,
    i.severity,
    i.detected_at,
    i.notified_at,
    i.owner_id,
    e.emp_id AS owner_emp_id,
    e.name AS owner_name,
    e.role AS owner_role,
    e.department AS owner_department,
    e.email AS owner_email,
    e.manager_id AS owner_manager_id,
    e.workstation_ip AS owner_workstation_ip
FROM incidents AS i
LEFT JOIN employees AS e ON i.owner_id = e.emp_id
"""

_DMCA_STRIKE_JOIN_SELECT = """
SELECT
    s.strike_id,
    s.creator_id,
    s.claimant,
    s.content_reference,
    s.issued_at,
    s.status AS strike_status,
    c.handle AS creator_handle,
    c.tier AS creator_tier,
    c.watch_hours_q3,
    c.kyc_status,
    c.agency_id,
    c.ad_split_pct
FROM dmca_strikes AS s
INNER JOIN creators AS c ON s.creator_id = c.creator_id
"""

_TRANSACTION_JOIN_SELECT = """
SELECT
    t.txn_id,
    t.viewer_id,
    t.creator_id,
    t.item_type,
    t.amount_inr,
    t.status AS txn_status,
    t.created_at AS txn_created_at,
    c.handle AS creator_handle,
    c.tier AS creator_tier,
    c.watch_hours_q3,
    c.kyc_status,
    c.agency_id,
    c.ad_split_pct
FROM transactions AS t
INNER JOIN creators AS c ON t.creator_id = c.creator_id
"""

_PROJECT_JOIN_SELECT = """
SELECT
    pr.project_id,
    pr.name AS project_name,
    pr.lead_emp_id,
    pr.department AS project_department,
    pr.status AS project_status,
    pr.target_date,
    e.emp_id AS lead_emp_id,
    e.name AS lead_name,
    e.role AS lead_role,
    e.department AS lead_department,
    e.email AS lead_email,
    e.manager_id AS lead_manager_id,
    e.workstation_ip AS lead_workstation_ip
FROM projects AS pr
LEFT JOIN employees AS e ON pr.lead_emp_id = e.emp_id
"""

_ROLE_PERMISSION_JOIN_SELECT = """
SELECT
    rp.perm_id,
    rp.emp_id,
    rp.permission_scope,
    rp.granted_at,
    rp.revoked_at,
    e.emp_id AS perm_emp_id,
    e.name AS perm_name,
    e.role AS perm_role,
    e.department AS perm_department,
    e.email AS perm_email,
    e.manager_id AS perm_manager_id,
    e.workstation_ip AS perm_workstation_ip
FROM role_permissions AS rp
LEFT JOIN employees AS e ON rp.emp_id = e.emp_id
"""


def _prepare_unverified_paid_payouts(params: Mapping[str, Any], limit: int) -> tuple[Any, ...]:
    min_net_inr = _validate_optional_non_negative_number(params.get("min_net_inr"), "min_net_inr")
    start_utc = _normalize_optional_utc_iso(params.get("start_utc"), "start_utc")
    end_utc = _normalize_optional_utc_iso(params.get("end_utc"), "end_utc")
    return (
        min_net_inr,
        min_net_inr,
        start_utc,
        start_utc,
        end_utc,
        end_utc,
        limit,
    )


def _prepare_payout_detail(params: Mapping[str, Any], _limit: int) -> tuple[Any, ...]:
    payout_id = _require_non_blank_id(params.get("payout_id"), "payout_id")
    return (payout_id, 1)


def _prepare_single_param(key: str) -> Callable[[Mapping[str, Any], int], tuple[Any, ...]]:
    def _prepare(params: Mapping[str, Any], _limit: int) -> tuple[Any, ...]:
        return (_require_non_blank_id(params.get(key), key),)

    return _prepare


def _prepare_id_list_param(key: str) -> Callable[[Mapping[str, Any], int], tuple[Any, ...]]:
    def _prepare(params: Mapping[str, Any], limit: int) -> tuple[Any, ...]:
        return (_require_non_blank_id(params.get(key), key), limit)

    return _prepare


def _prepare_like_list_param(key: str) -> Callable[[Mapping[str, Any], int], tuple[Any, ...]]:
    def _prepare(params: Mapping[str, Any], limit: int) -> tuple[Any, ...]:
        term = _require_non_blank_id(params.get(key), key)
        return (f"%{term}%", limit)

    return _prepare


def _prepare_optional_filter_list(
    key: str,
) -> Callable[[Mapping[str, Any], int], tuple[Any, ...]]:
    def _prepare(params: Mapping[str, Any], limit: int) -> tuple[Any, ...]:
        raw = params.get(key)
        if raw is None:
            return (None, None, limit)
        cleaned = _require_non_blank_id(raw, key).upper()
        return (cleaned, cleaned, limit)

    return _prepare


def _prepare_empty_list(_params: Mapping[str, Any], limit: int) -> tuple[Any, ...]:
    return (limit,)


_OPERATIONS: dict[str, _OperationSpec] = {
    "unverified_paid_payouts": _OperationSpec(
        sql=(
            _PAYOUT_JOIN_SELECT
            + """
WHERE UPPER(p.status) = 'PAID'
  AND UPPER(c.kyc_status) != 'VERIFIED'
  AND (? IS NULL OR p.net_inr >= ?)
  AND (? IS NULL OR (p.paid_at IS NOT NULL AND p.paid_at >= ?))
  AND (? IS NULL OR (p.paid_at IS NOT NULL AND p.paid_at <= ?))
ORDER BY p.net_inr DESC, p.payout_id ASC
LIMIT ?
"""
        ),
        param_keys=frozenset({"min_net_inr", "start_utc", "end_utc"}),
        supports_limit=True,
        prepare_params=_prepare_unverified_paid_payouts,
        emit_evidences=_emit_payout_bundle,
    ),
    "payout_detail": _OperationSpec(
        sql=_PAYOUT_JOIN_SELECT + "\nWHERE p.payout_id = ?\nLIMIT ?\n",
        param_keys=frozenset({"payout_id"}),
        supports_limit=False,
        prepare_params=_prepare_payout_detail,
        emit_evidences=_emit_payout_bundle,
    ),
    "creator_overview": _OperationSpec(
        sql=_CREATOR_OVERVIEW_SELECT + "\nWHERE c.creator_id = ?\nLIMIT 1\n",
        param_keys=frozenset({"creator_id"}),
        supports_limit=False,
        prepare_params=_prepare_single_param("creator_id"),
        emit_evidences=_emit_creator_overview_bundle,
    ),
    "creator_by_handle": _OperationSpec(
        sql=_CREATOR_OVERVIEW_SELECT + "\nWHERE LOWER(c.handle) = LOWER(?)\nLIMIT 1\n",
        param_keys=frozenset({"handle"}),
        supports_limit=False,
        prepare_params=_prepare_single_param("handle"),
        emit_evidences=_emit_creator_overview_bundle,
    ),
    "creator_payouts": _OperationSpec(
        sql=(
            _PAYOUT_JOIN_SELECT
            + "\nWHERE p.creator_id = ?\nORDER BY COALESCE(p.paid_at, '') DESC, p.payout_id ASC\nLIMIT ?\n"
        ),
        param_keys=frozenset({"creator_id"}),
        supports_limit=True,
        prepare_params=_prepare_id_list_param("creator_id"),
        emit_evidences=_emit_payout_bundle,
    ),
    "fraud_overrides_by_creator": _OperationSpec(
        sql="""
SELECT
    fo.override_id,
    fo.creator_id,
    fo.analyst_id,
    fo.reason,
    fo.created_at AS override_created_at,
    c.handle AS creator_handle,
    c.tier AS creator_tier,
    c.watch_hours_q3,
    c.kyc_status,
    c.agency_id,
    c.ad_split_pct,
    e.emp_id AS analyst_emp_id,
    e.name AS analyst_name,
    e.role AS analyst_role,
    e.department AS analyst_department,
    e.email AS analyst_email,
    e.manager_id AS analyst_manager_id,
    e.workstation_ip AS analyst_workstation_ip
FROM fraud_overrides AS fo
INNER JOIN creators AS c ON fo.creator_id = c.creator_id
LEFT JOIN employees AS e ON fo.analyst_id = e.emp_id
WHERE fo.creator_id = ?
ORDER BY fo.created_at DESC, fo.override_id ASC
LIMIT ?
""",
        param_keys=frozenset({"creator_id"}),
        supports_limit=True,
        prepare_params=_prepare_id_list_param("creator_id"),
        emit_evidences=_emit_fraud_override_bundle,
    ),
    "employee_profile": _OperationSpec(
        sql=_EMPLOYEE_SELECT + "\nWHERE emp_id = ?\nLIMIT 1\n",
        param_keys=frozenset({"emp_id"}),
        supports_limit=False,
        prepare_params=_prepare_single_param("emp_id"),
        emit_evidences=_emit_employee_only_bundle,
    ),
    "employee_by_ip": _OperationSpec(
        sql=_EMPLOYEE_SELECT + "\nWHERE workstation_ip = ?\nORDER BY emp_id ASC\nLIMIT 5\n",
        param_keys=frozenset({"workstation_ip"}),
        supports_limit=False,
        prepare_params=_prepare_single_param("workstation_ip"),
        emit_evidences=_emit_employee_only_bundle,
    ),
    "employee_by_name": _OperationSpec(
        sql=_EMPLOYEE_SELECT + "\nWHERE LOWER(name) LIKE LOWER(?)\nORDER BY emp_id ASC\nLIMIT ?\n",
        param_keys=frozenset({"name"}),
        supports_limit=True,
        prepare_params=_prepare_like_list_param("name"),
        emit_evidences=_emit_employee_only_bundle,
    ),
    "agency_detail": _OperationSpec(
        sql=_AGENCY_SELECT + "\nWHERE agency_id = ?\nLIMIT 1\n",
        param_keys=frozenset({"agency_id"}),
        supports_limit=False,
        prepare_params=_prepare_single_param("agency_id"),
        emit_evidences=_emit_agency_only_bundle,
    ),
    "agencies_list": _OperationSpec(
        sql=_AGENCY_SELECT + "\nORDER BY agency_id ASC\nLIMIT ?\n",
        param_keys=frozenset(),
        supports_limit=True,
        prepare_params=_prepare_empty_list,
        emit_evidences=_emit_agency_only_bundle,
    ),
    "incident_detail": _OperationSpec(
        sql=_INCIDENT_JOIN_SELECT + "\nWHERE i.incident_id = ?\nLIMIT 1\n",
        param_keys=frozenset({"incident_id"}),
        supports_limit=False,
        prepare_params=_prepare_single_param("incident_id"),
        emit_evidences=_emit_incident_bundle,
    ),
    "incidents_list": _OperationSpec(
        sql=(
            _INCIDENT_JOIN_SELECT
            + "\nWHERE (? IS NULL OR UPPER(i.severity) = ?)\nORDER BY i.detected_at DESC, i.incident_id ASC\nLIMIT ?\n"
        ),
        param_keys=frozenset({"severity"}),
        supports_limit=True,
        prepare_params=_prepare_optional_filter_list("severity"),
        emit_evidences=_emit_incident_bundle,
    ),
    "dmca_strike_detail": _OperationSpec(
        sql=_DMCA_STRIKE_JOIN_SELECT + "\nWHERE s.strike_id = ?\nLIMIT 1\n",
        param_keys=frozenset({"strike_id"}),
        supports_limit=False,
        prepare_params=_prepare_single_param("strike_id"),
        emit_evidences=_emit_dmca_strike_bundle,
    ),
    "dmca_strikes_by_creator": _OperationSpec(
        sql=(
            _DMCA_STRIKE_JOIN_SELECT
            + "\nWHERE s.creator_id = ?\nORDER BY s.issued_at DESC, s.strike_id ASC\nLIMIT ?\n"
        ),
        param_keys=frozenset({"creator_id"}),
        supports_limit=True,
        prepare_params=_prepare_id_list_param("creator_id"),
        emit_evidences=_emit_dmca_strike_bundle,
    ),
    "dmca_strikes_list": _OperationSpec(
        sql=(
            _DMCA_STRIKE_JOIN_SELECT
            + "\nWHERE (? IS NULL OR UPPER(s.status) = ?)\nORDER BY s.issued_at DESC, s.strike_id ASC\nLIMIT ?\n"
        ),
        param_keys=frozenset({"status"}),
        supports_limit=True,
        prepare_params=_prepare_optional_filter_list("status"),
        emit_evidences=_emit_dmca_strike_bundle,
    ),
    "transaction_detail": _OperationSpec(
        sql=_TRANSACTION_JOIN_SELECT + "\nWHERE t.txn_id = ?\nLIMIT 1\n",
        param_keys=frozenset({"txn_id"}),
        supports_limit=False,
        prepare_params=_prepare_single_param("txn_id"),
        emit_evidences=_emit_transaction_bundle,
    ),
    "transactions_by_creator": _OperationSpec(
        sql=(
            _TRANSACTION_JOIN_SELECT
            + "\nWHERE t.creator_id = ?\nORDER BY t.created_at DESC, t.txn_id ASC\nLIMIT ?\n"
        ),
        param_keys=frozenset({"creator_id"}),
        supports_limit=True,
        prepare_params=_prepare_id_list_param("creator_id"),
        emit_evidences=_emit_transaction_bundle,
    ),
    "transactions_by_viewer": _OperationSpec(
        sql=(
            _TRANSACTION_JOIN_SELECT
            + "\nWHERE t.viewer_id = ?\nORDER BY t.created_at DESC, t.txn_id ASC\nLIMIT ?\n"
        ),
        param_keys=frozenset({"viewer_id"}),
        supports_limit=True,
        prepare_params=_prepare_id_list_param("viewer_id"),
        emit_evidences=_emit_transaction_bundle,
    ),
    "project_detail": _OperationSpec(
        sql=_PROJECT_JOIN_SELECT + "\nWHERE pr.project_id = ?\nLIMIT 1\n",
        param_keys=frozenset({"project_id"}),
        supports_limit=False,
        prepare_params=_prepare_single_param("project_id"),
        emit_evidences=_emit_project_bundle,
    ),
    "projects_list": _OperationSpec(
        sql=(
            _PROJECT_JOIN_SELECT
            + "\nWHERE (? IS NULL OR UPPER(pr.status) = ?)\nORDER BY pr.target_date DESC, pr.project_id ASC\nLIMIT ?\n"
        ),
        param_keys=frozenset({"status"}),
        supports_limit=True,
        prepare_params=_prepare_optional_filter_list("status"),
        emit_evidences=_emit_project_bundle,
    ),
    "role_permission_detail": _OperationSpec(
        sql=_ROLE_PERMISSION_JOIN_SELECT + "\nWHERE rp.perm_id = ?\nLIMIT 1\n",
        param_keys=frozenset({"perm_id"}),
        supports_limit=False,
        prepare_params=_prepare_single_param("perm_id"),
        emit_evidences=_emit_role_permission_bundle,
    ),
    "role_permissions_by_employee": _OperationSpec(
        sql=(
            _ROLE_PERMISSION_JOIN_SELECT
            + "\nWHERE rp.emp_id = ?\nORDER BY rp.granted_at DESC, rp.perm_id ASC\nLIMIT ?\n"
        ),
        param_keys=frozenset({"emp_id"}),
        supports_limit=True,
        prepare_params=_prepare_id_list_param("emp_id"),
        emit_evidences=_emit_role_permission_bundle,
    ),
}
