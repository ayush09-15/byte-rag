from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from app.core.config import Settings, get_settings
from app.retrieval.log_search import (
    BucketExposureResult,
    LogInvestigationError,
    LogInvestigator,
    LogQueryResult,
)
from app.retrieval.semantic_search import (
    DEFAULT_SEMANTIC_TOP_K,
    MAX_SEMANTIC_TOP_K,
    SemanticRetriever,
    SemanticSearchError,
    SemanticSearchResult,
)
from app.retrieval.sqlite_store import (
    SQLiteInvestigationError,
    SQLiteReadOnlyInvestigator,
    SQLQueryResult,
)
from app.schemas.evidence import Evidence, SourceType

_T = TypeVar("_T")

DEFAULT_ORCHESTRATOR_SOURCE_TOP_K = 3
_REQUIRED_SEMANTIC_COVERAGE_TYPES: tuple[SourceType, ...] = (
    SourceType.DOCUMENT,
    SourceType.EMAIL,
    SourceType.SLACK,
)

_PAYOUT_PRIMARY_RE = re.compile(
    r"\b(?:payouts?|kyc|unverified\s+(?:kyc|creator)|platform\s+fee|net\s+inr|gross|"
    r"fraud\s+overrides?|mandatory\s+onboarding|onboarding\s+requirements|"
    r"failing\s+onboarding|creator\s+onboarding)\b",
    re.IGNORECASE,
)
_CREATOR_PAYOUT_CONTEXT_RE = re.compile(
    r"\bcreator\b.*\b(?:paid|payout|kyc|onboarding|fee|approv(?:ed|er|als?)|monetization)\b|"
    r"\b(?:paid|payout|kyc|onboarding|fee|approv(?:ed|er|als?))\b.*\bcreator\b",
    re.IGNORECASE,
)
_S3_EXPOSURE_RE = re.compile(
    r"(?:s3://|\b(?:s3|buckets?|acl|put_bucket_acl|get_object|public[- ]read|"
    r"publicly\s+exposed|anonymous\s+downloads?|cloud_acl_audit)\b)",
    re.IGNORECASE,
)

_CREATOR_ID_RE = re.compile(r"\bCR-\d+\b", re.IGNORECASE)
_PAYOUT_ID_RE = re.compile(r"\bPAY-\d+\b", re.IGNORECASE)
_EMP_ID_RE = re.compile(r"\bEMP-\d+\b", re.IGNORECASE)
_INCIDENT_ID_RE = re.compile(r"\bINC-\d{4}-\d+\b", re.IGNORECASE)
_IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_S3_BUCKET_RE = re.compile(r"\bs3://([a-z0-9][a-z0-9._-]{1,61}[a-z0-9])\b", re.IGNORECASE)


class InvestigationError(Exception):
    """Raised when investigation input or orchestrator configuration fails validation."""


@dataclass(frozen=True)
class SourceOutcome:
    """Execution status for a single retriever operation within an investigation."""

    source: str
    operation: str
    ok: bool
    evidence_count: int
    error: str | None = None


@dataclass(frozen=True)
class InvestigationResult:
    """Aggregated multi-source evidence, citations, and per-source diagnostics."""

    question: str
    route: str
    selected_sources: tuple[str, ...]
    evidences: tuple[Evidence, ...]
    citations: tuple[str, ...]
    sql_results: tuple[SQLQueryResult, ...]
    semantic_results: tuple[SemanticSearchResult, ...]
    log_results: tuple[LogQueryResult | BucketExposureResult, ...]
    source_outcomes: tuple[SourceOutcome, ...]
    source_errors: dict[str, str]


@dataclass(frozen=True)
class _ExtractedEntities:
    creator_ids: tuple[str, ...]
    payout_ids: tuple[str, ...]
    emp_ids: tuple[str, ...]
    incident_ids: tuple[str, ...]
    ip_addresses: tuple[str, ...]
    bucket: str | None

    @property
    def has_structured_entities(self) -> bool:
        return bool(
            self.creator_ids
            or self.payout_ids
            or self.emp_ids
            or self.incident_ids
            or self.ip_addresses
            or self.bucket
        )


class InvestigationOrchestrator:
    """Deterministic multi-source investigation coordinator over SQL, semantic, and log retrievers."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        sql_investigator: SQLiteReadOnlyInvestigator | None = None,
        semantic_retriever: SemanticRetriever | None = None,
        log_investigator: LogInvestigator | None = None,
        default_semantic_top_k: int = DEFAULT_SEMANTIC_TOP_K,
        default_source_top_k: int = DEFAULT_ORCHESTRATOR_SOURCE_TOP_K,
    ) -> None:
        self.default_semantic_top_k = _validate_top_k(
            default_semantic_top_k,
            name="default_semantic_top_k",
        )
        self.default_source_top_k = _validate_top_k(
            default_source_top_k,
            name="default_source_top_k",
        )
        self._settings = settings
        self._sql_investigator = sql_investigator
        self._semantic_retriever = semantic_retriever
        self._log_investigator = log_investigator

    def investigate(
        self,
        question: str,
        *,
        semantic_top_k: int | None = None,
        limit: int | None = None,
    ) -> InvestigationResult:
        """Route a natural-language question deterministically across BYTE retrievers."""
        if not isinstance(question, str) or not question.strip():
            raise InvestigationError("question must be a non-empty string.")
        normalized_question = question.strip()

        effective_top_k = (
            _validate_top_k(semantic_top_k, name="semantic_top_k")
            if semantic_top_k is not None
            else self.default_semantic_top_k
        )
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
            raise InvestigationError("limit must be a positive integer when provided.")

        entities = _extract_entities(normalized_question)
        route, run_payout, run_s3, run_sql, run_log = _classify_route(
            normalized_question,
            entities,
        )

        selected_sources_list: list[str] = []
        if run_sql:
            selected_sources_list.append("sql")
        if run_log:
            selected_sources_list.append("log")
        selected_sources_list.append("semantic")
        selected_sources = tuple(selected_sources_list)

        sql_results: list[SQLQueryResult] = []
        semantic_results: list[SemanticSearchResult] = []
        log_results: list[LogQueryResult | BucketExposureResult] = []
        outcomes: list[SourceOutcome] = []
        errors_by_source: dict[str, list[str]] = {}

        if "sql" in selected_sources:
            self._run_sql_steps(
                run_payout=run_payout,
                entities=entities,
                limit=limit,
                sql_results=sql_results,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )

        if "log" in selected_sources:
            self._run_log_steps(
                run_s3=run_s3,
                entities=entities,
                limit=limit,
                log_results=log_results,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )

        self._run_semantic_steps(
            question=normalized_question,
            top_k=effective_top_k,
            ensure_modality_coverage=(route != "semantic"),
            semantic_results=semantic_results,
            outcomes=outcomes,
            errors_by_source=errors_by_source,
        )

        evidence_by_id: dict[str, Evidence] = {}
        for sql_res in sql_results:
            _collect_evidences(evidence_by_id, sql_res.evidences)
        for log_res in log_results:
            _collect_evidences(evidence_by_id, log_res.evidences)
        for sem_res in semantic_results:
            _collect_evidences(evidence_by_id, sem_res.evidences)

        evidences = tuple(evidence_by_id.values())
        citations = tuple(dict.fromkeys(ev.citation for ev in evidences))
        source_errors = {src: "; ".join(msgs) for src, msgs in errors_by_source.items()}

        return InvestigationResult(
            question=normalized_question,
            route=route,
            selected_sources=selected_sources,
            evidences=evidences,
            citations=citations,
            sql_results=tuple(sql_results),
            semantic_results=tuple(semantic_results),
            log_results=tuple(log_results),
            source_outcomes=tuple(outcomes),
            source_errors=source_errors,
        )

    def _resolve_settings(self) -> Settings:
        if self._settings is None:
            self._settings = get_settings()
        return self._settings

    def _get_sql_investigator(self) -> SQLiteReadOnlyInvestigator:
        if self._sql_investigator is None:
            self._sql_investigator = SQLiteReadOnlyInvestigator(settings=self._resolve_settings())
        return self._sql_investigator

    def _get_semantic_retriever(self) -> SemanticRetriever:
        if self._semantic_retriever is None:
            self._semantic_retriever = SemanticRetriever(settings=self._resolve_settings())
        return self._semantic_retriever

    def _get_log_investigator(self) -> LogInvestigator:
        if self._log_investigator is None:
            self._log_investigator = LogInvestigator(settings=self._resolve_settings())
        return self._log_investigator

    def _execute_source_call(
        self,
        *,
        source: str,
        operation: str,
        fn: Callable[[], _T],
        expected_error_type: type[Exception],
        outcomes: list[SourceOutcome],
        errors_by_source: dict[str, list[str]],
    ) -> _T | None:
        try:
            result = fn()
        except expected_error_type as exc:
            msg = str(exc)
            outcomes.append(
                SourceOutcome(
                    source=source,
                    operation=operation,
                    ok=False,
                    evidence_count=0,
                    error=msg,
                )
            )
            errors_by_source.setdefault(source, []).append(msg)
            return None
        except Exception as exc:  # noqa: BLE001
            msg = f"Unexpected {source} failure ({type(exc).__name__})."
            outcomes.append(
                SourceOutcome(
                    source=source,
                    operation=operation,
                    ok=False,
                    evidence_count=0,
                    error=msg,
                )
            )
            errors_by_source.setdefault(source, []).append(msg)
            return None

        ev_count = len(getattr(result, "evidences", ()))
        outcomes.append(
            SourceOutcome(
                source=source,
                operation=operation,
                ok=True,
                evidence_count=ev_count,
                error=None,
            )
        )
        return result

    def _run_sql_steps(
        self,
        *,
        run_payout: bool,
        entities: _ExtractedEntities,
        limit: int | None,
        sql_results: list[SQLQueryResult],
        outcomes: list[SourceOutcome],
        errors_by_source: dict[str, list[str]],
    ) -> None:
        sql = self._execute_source_call(
            source="sql",
            operation="init",
            fn=self._get_sql_investigator,
            expected_error_type=SQLiteInvestigationError,
            outcomes=outcomes,
            errors_by_source=errors_by_source,
        )
        if sql is None:
            return
        # Remove successful init outcome so outcomes reflect actual executed operations.
        outcomes.pop()

        if run_payout:
            res = self._execute_source_call(
                source="sql",
                operation="unverified_paid_payouts",
                fn=lambda: sql.unverified_paid_payouts(limit=limit),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if res is not None:
                sql_results.append(res)

        for payout_id in entities.payout_ids:
            res = self._execute_source_call(
                source="sql",
                operation=f"payout_detail:{payout_id}",
                fn=lambda pid=payout_id: sql.payout_detail(pid),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if res is not None:
                sql_results.append(res)

        for creator_id in entities.creator_ids:
            overview = self._execute_source_call(
                source="sql",
                operation=f"creator_overview:{creator_id}",
                fn=lambda cid=creator_id: sql.creator_overview(cid),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if overview is not None:
                sql_results.append(overview)

            payouts = self._execute_source_call(
                source="sql",
                operation=f"creator_payouts:{creator_id}",
                fn=lambda cid=creator_id: sql.creator_payouts(cid, limit=limit),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if payouts is not None:
                sql_results.append(payouts)

            overrides = self._execute_source_call(
                source="sql",
                operation=f"fraud_overrides_by_creator:{creator_id}",
                fn=lambda cid=creator_id: sql.fraud_overrides_by_creator(cid, limit=limit),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if overrides is not None:
                sql_results.append(overrides)

        for emp_id in entities.emp_ids:
            emp = self._execute_source_call(
                source="sql",
                operation=f"employee_profile:{emp_id}",
                fn=lambda eid=emp_id: sql.employee_profile(eid),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if emp is not None:
                sql_results.append(emp)

    def _run_log_steps(
        self,
        *,
        run_s3: bool,
        entities: _ExtractedEntities,
        limit: int | None,
        log_results: list[LogQueryResult | BucketExposureResult],
        outcomes: list[SourceOutcome],
        errors_by_source: dict[str, list[str]],
    ) -> None:
        logs = self._execute_source_call(
            source="log",
            operation="init",
            fn=self._get_log_investigator,
            expected_error_type=LogInvestigationError,
            outcomes=outcomes,
            errors_by_source=errors_by_source,
        )
        if logs is None:
            return
        outcomes.pop()

        if run_s3:
            summary = self._execute_source_call(
                source="log",
                operation="public_bucket_exposure_summary",
                fn=lambda: logs.public_bucket_exposure_summary(
                    bucket=entities.bucket,
                    limit=limit,
                ),
                expected_error_type=LogInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if summary is not None:
                log_results.append(summary)

        entity_tokens = (
            *entities.emp_ids,
            *entities.ip_addresses,
            *entities.incident_ids,
            *(entities.creator_ids if not run_s3 else ()),
        )
        for token in dict.fromkeys(entity_tokens):
            res = self._execute_source_call(
                source="log",
                operation=f"log_events_by_entity:{token}",
                fn=lambda tok=token: logs.log_events_by_entity(tok, limit=limit),
                expected_error_type=LogInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if res is not None:
                log_results.append(res)

    def _run_semantic_steps(
        self,
        *,
        question: str,
        top_k: int,
        ensure_modality_coverage: bool,
        semantic_results: list[SemanticSearchResult],
        outcomes: list[SourceOutcome],
        errors_by_source: dict[str, list[str]],
    ) -> None:
        semantic = self._execute_source_call(
            source="semantic",
            operation="init",
            fn=self._get_semantic_retriever,
            expected_error_type=SemanticSearchError,
            outcomes=outcomes,
            errors_by_source=errors_by_source,
        )
        if semantic is None:
            return
        outcomes.pop()

        primary = self._execute_source_call(
            source="semantic",
            operation="search",
            fn=lambda: semantic.search(question, top_k=top_k),
            expected_error_type=SemanticSearchError,
            outcomes=outcomes,
            errors_by_source=errors_by_source,
        )
        if primary is None or not ensure_modality_coverage:
            if primary is not None:
                semantic_results.append(primary)
            return

        semantic_results.append(primary)
        represented_types = {ev.source_type for ev in primary.evidences}
        missing_types = [
            st for st in _REQUIRED_SEMANTIC_COVERAGE_TYPES if st not in represented_types
        ]
        supplement_top_k = min(self.default_source_top_k, top_k)

        for source_type in missing_types:
            supp = self._execute_source_call(
                source="semantic",
                operation=f"search[{source_type.value}]",
                fn=lambda st=source_type: semantic.search(
                    question,
                    top_k=supplement_top_k,
                    source_types=[st],
                ),
                expected_error_type=SemanticSearchError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if supp is not None:
                semantic_results.append(supp)


def _validate_top_k(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= MAX_SEMANTIC_TOP_K):
        raise InvestigationError(
            f"{name} must be an integer between 1 and {MAX_SEMANTIC_TOP_K}."
        )
    return value


def _extract_entities(question: str) -> _ExtractedEntities:
    creator_ids = tuple(dict.fromkeys(m.upper() for m in _CREATOR_ID_RE.findall(question)))
    payout_ids = tuple(dict.fromkeys(m.upper() for m in _PAYOUT_ID_RE.findall(question)))
    emp_ids = tuple(dict.fromkeys(m.upper() for m in _EMP_ID_RE.findall(question)))
    incident_ids = tuple(dict.fromkeys(m.upper() for m in _INCIDENT_ID_RE.findall(question)))
    ip_addresses = tuple(dict.fromkeys(_IPV4_RE.findall(question)))
    bucket_match = _S3_BUCKET_RE.search(question)
    bucket = bucket_match.group(1).lower() if bucket_match else None
    return _ExtractedEntities(
        creator_ids=creator_ids,
        payout_ids=payout_ids,
        emp_ids=emp_ids,
        incident_ids=incident_ids,
        ip_addresses=ip_addresses,
        bucket=bucket,
    )


def _classify_route(
    question: str,
    entities: _ExtractedEntities,
) -> tuple[str, bool, bool, bool, bool]:
    """Return (route, run_payout, run_s3, run_sql, run_log) deterministically."""
    is_payout = bool(
        _PAYOUT_PRIMARY_RE.search(question) or _CREATOR_PAYOUT_CONTEXT_RE.search(question)
    )
    is_s3 = bool(_S3_EXPOSURE_RE.search(question))

    if is_payout and is_s3:
        return "hybrid_fallback", True, True, True, True
    if is_payout:
        return "payout_kyc", True, False, True, False
    if is_s3:
        return "s3_exposure", False, True, False, True
    if entities.has_structured_entities:
        run_sql = bool(entities.creator_ids or entities.payout_ids or entities.emp_ids)
        run_log = bool(
            entities.emp_ids
            or entities.ip_addresses
            or entities.incident_ids
            or entities.creator_ids
            or entities.bucket
        )
        run_s3_from_bucket = bool(entities.bucket)
        return "hybrid_fallback", False, run_s3_from_bucket, run_sql, run_log
    return "semantic", False, False, False, False


def _collect_evidences(
    out: dict[str, Evidence],
    evidences: tuple[Evidence, ...],
) -> None:
    for ev in evidences:
        if ev.evidence_id not in out:
            out[ev.evidence_id] = ev
