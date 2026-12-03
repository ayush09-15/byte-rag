from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from app.core.config import Settings, get_settings
from app.retrieval.csv_search import (
    CsvEventInvestigator,
    CsvInvestigationError,
    CsvQueryResult,
)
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
    SemanticSearchHit,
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
DEFAULT_MIN_MEANINGFUL_SEMANTIC_SCORE = 0.60
_REQUIRED_SEMANTIC_COVERAGE_TYPES: tuple[SourceType, ...] = (
    SourceType.DOCUMENT,
    SourceType.EMAIL,
    SourceType.SLACK,
)
_TOPICAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "all",
        "and",
        "any",
        "are",
        "can",
        "could",
        "despite",
        "did",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "into",
        "many",
        "much",
        "our",
        "should",
        "still",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "those",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
    }
)
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")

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
_TXN_ID_RE = re.compile(r"\bTXN-\d+\b", re.IGNORECASE)
_VIEWER_ID_RE = re.compile(r"\bVWR-\d+\b", re.IGNORECASE)
_GATEWAY_REF_RE = re.compile(r"\bPGW-\d+\b", re.IGNORECASE)
_STRIKE_ID_RE = re.compile(r"\bSTR-\d+\b", re.IGNORECASE)
_PROJECT_ID_RE = re.compile(r"\bPRJ-\d+\b", re.IGNORECASE)
_PERM_ID_RE = re.compile(r"\bPERM-\d+\b", re.IGNORECASE)
_AGENCY_ID_RE = re.compile(r"\bAG-\d+\b", re.IGNORECASE)
_IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_S3_BUCKET_RE = re.compile(r"\bs3://([a-z0-9][a-z0-9._-]{1,61}[a-z0-9])\b", re.IGNORECASE)
_GIFTING_CSV_RE = re.compile(
    r"\b(?:gifting|gifts?|super[_ ]?crowns?|star[_ ]?badges?|viewers?|gifting_events)\b",
    re.IGNORECASE,
)
_GATEWAY_CSV_RE = re.compile(
    r"\b(?:payment[_ ]?gateway|gateway[_ ]?ref|chargebacks?|declined|error[_ ]?code|payment_gateway)\b",
    re.IGNORECASE,
)
_DMCA_SQL_RE = re.compile(r"\b(?:dmca|copyright|strikes?)\b", re.IGNORECASE)
_INCIDENT_SQL_RE = re.compile(r"\b(?:incidents?|sev[- ]?[123]|sla)\b", re.IGNORECASE)
_PROJECT_SQL_RE = re.compile(r"\bprojects?\b", re.IGNORECASE)
_AGENCY_SQL_RE = re.compile(r"\bagenc(?:y|ies)\b", re.IGNORECASE)
_PERMISSION_SQL_RE = re.compile(
    r"\b(?:role[_ ]?permissions?|permissions?|rbac|prod-sec-admin)\b",
    re.IGNORECASE,
)
_TRANSACTION_SQL_RE = re.compile(r"\btransactions?\b", re.IGNORECASE)
_INTERNAL_ACTOR_IP_RE = re.compile(
    r"^10\.\d{1,3}\.\d{1,3}\.\d{1,3}$"
)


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
    csv_results: tuple[CsvQueryResult, ...] = ()


@dataclass(frozen=True)
class _ExtractedEntities:
    creator_ids: tuple[str, ...]
    payout_ids: tuple[str, ...]
    emp_ids: tuple[str, ...]
    incident_ids: tuple[str, ...]
    ip_addresses: tuple[str, ...]
    bucket: str | None
    txn_ids: tuple[str, ...] = ()
    viewer_ids: tuple[str, ...] = ()
    gateway_refs: tuple[str, ...] = ()
    strike_ids: tuple[str, ...] = ()
    project_ids: tuple[str, ...] = ()
    perm_ids: tuple[str, ...] = ()
    agency_ids: tuple[str, ...] = ()

    @property
    def has_structured_entities(self) -> bool:
        return bool(
            self.creator_ids
            or self.payout_ids
            or self.emp_ids
            or self.incident_ids
            or self.ip_addresses
            or self.bucket
            or self.txn_ids
            or self.viewer_ids
            or self.gateway_refs
            or self.strike_ids
            or self.project_ids
            or self.perm_ids
            or self.agency_ids
        )


class InvestigationOrchestrator:
    """Deterministic multi-source investigation coordinator over SQL, semantic, log, and CSV retrievers."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        sql_investigator: SQLiteReadOnlyInvestigator | None = None,
        semantic_retriever: SemanticRetriever | None = None,
        log_investigator: LogInvestigator | None = None,
        csv_investigator: CsvEventInvestigator | None = None,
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
        self._csv_investigator = csv_investigator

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
        route, run_payout, run_s3, run_sql, run_log, run_gifting_csv, run_gateway_csv = _classify_route(
            normalized_question,
            entities,
        )

        selected_sources_list: list[str] = []
        if run_sql:
            selected_sources_list.append("sql")
        if run_log:
            selected_sources_list.append("log")
        if run_gifting_csv or run_gateway_csv:
            selected_sources_list.append("csv")
        selected_sources_list.append("semantic")
        selected_sources = tuple(selected_sources_list)

        targeted_sql_results: list[SQLQueryResult] = []
        broad_sql_results: list[SQLQueryResult] = []
        semantic_results: list[SemanticSearchResult] = []
        log_results: list[LogQueryResult | BucketExposureResult] = []
        csv_results: list[CsvQueryResult] = []
        outcomes: list[SourceOutcome] = []
        errors_by_source: dict[str, list[str]] = {}
        sql_investigator: SQLiteReadOnlyInvestigator | None = None
        sql_init_attempted = False
        log_investigator: LogInvestigator | None = None

        if "sql" in selected_sources:
            sql_init_attempted = True
            sql_investigator = self._run_sql_steps(
                question=normalized_question,
                run_payout=run_payout,
                entities=entities,
                limit=limit,
                targeted_sql_results=targeted_sql_results,
                broad_sql_results=broad_sql_results,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )

        if "log" in selected_sources:
            log_investigator = self._run_log_steps(
                run_s3=run_s3,
                entities=entities,
                limit=limit,
                log_results=log_results,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )

        if "csv" in selected_sources:
            self._run_csv_steps(
                question=normalized_question,
                run_gifting=run_gifting_csv,
                run_gateway=run_gateway_csv,
                entities=entities,
                limit=limit,
                csv_results=csv_results,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )

        self._run_semantic_steps(
            question=normalized_question,
            entities=entities,
            top_k=effective_top_k,
            ensure_modality_coverage=(route != "semantic"),
            semantic_results=semantic_results,
            outcomes=outcomes,
            errors_by_source=errors_by_source,
        )

        if route != "s3_exposure":
            discovered_ips = _extract_discovered_internal_ips(
                entities=entities,
                log_results=log_results,
                semantic_results=semantic_results,
            )
            emitted_sql_ids = _collect_sql_evidence_ids(
                [*targeted_sql_results, *broad_sql_results]
            )
            discovered_sql = _extract_discovered_sql_entities(
                entities=entities,
                targeted_sql_results=targeted_sql_results,
                broad_sql_results=broad_sql_results,
                semantic_results=semantic_results,
                emitted_ids=emitted_sql_ids,
            )
            has_discovered_sql = discovered_sql.any_found or bool(discovered_ips)
            if sql_investigator is None and not sql_init_attempted and has_discovered_sql:
                sql_init_attempted = True
                try:
                    sql_investigator = self._get_sql_investigator()
                except SQLiteInvestigationError:
                    sql_investigator = None

            if discovered_ips:
                self._run_ip_followups(
                    discovered_ips=discovered_ips,
                    sql=sql_investigator,
                    logs=log_investigator,
                    limit=limit,
                    targeted_sql_results=targeted_sql_results,
                    log_results=log_results,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )

            if sql_investigator is not None and discovered_sql.any_found:
                self._run_discovered_sql_followups(
                    sql=sql_investigator,
                    discovered=discovered_sql,
                    limit=limit,
                    targeted_sql_results=targeted_sql_results,
                    emitted_ids=emitted_sql_ids,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )

        sql_results = (
            [*targeted_sql_results, *broad_sql_results]
            if entities.has_structured_entities
            else [*broad_sql_results, *targeted_sql_results]
        )

        evidence_by_id: dict[str, Evidence] = {}
        for sql_res in sql_results:
            _collect_evidences(evidence_by_id, sql_res.evidences)
        for log_res in log_results:
            _collect_evidences(evidence_by_id, log_res.evidences)
        for csv_res in csv_results:
            _collect_evidences(evidence_by_id, csv_res.evidences)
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
            csv_results=tuple(csv_results),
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

    def _get_csv_investigator(self) -> CsvEventInvestigator:
        if self._csv_investigator is None:
            self._csv_investigator = CsvEventInvestigator(settings=self._resolve_settings())
        return self._csv_investigator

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
        question: str,
        run_payout: bool,
        entities: _ExtractedEntities,
        limit: int | None,
        targeted_sql_results: list[SQLQueryResult],
        broad_sql_results: list[SQLQueryResult],
        outcomes: list[SourceOutcome],
        errors_by_source: dict[str, list[str]],
    ) -> SQLiteReadOnlyInvestigator | None:
        sql = self._execute_source_call(
            source="sql",
            operation="init",
            fn=self._get_sql_investigator,
            expected_error_type=SQLiteInvestigationError,
            outcomes=outcomes,
            errors_by_source=errors_by_source,
        )
        if sql is None:
            return None
        # Remove successful init outcome so outcomes reflect actual executed operations.
        outcomes.pop()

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
                targeted_sql_results.append(res)

        discovered_from_payouts = tuple(
            dict.fromkeys(
                str(row["creator_id"]).upper()
                for sql_res in targeted_sql_results
                for row in sql_res.rows
                if row.get("creator_id")
            )
        )
        all_target_creators = tuple(dict.fromkeys((*entities.creator_ids, *discovered_from_payouts)))
        has_dmca_table = _safe_has_table(sql, "dmca_strikes")
        has_perm_table = _safe_has_table(sql, "role_permissions")

        for creator_id in all_target_creators:
            for op_name, fn in (
                (f"creator_overview:{creator_id}", lambda cid=creator_id: sql.creator_overview(cid)),
                (f"creator_payouts:{creator_id}", lambda cid=creator_id: sql.creator_payouts(cid, limit=limit)),
                (
                    f"fraud_overrides_by_creator:{creator_id}",
                    lambda cid=creator_id: sql.fraud_overrides_by_creator(cid, limit=limit),
                ),
            ):
                res = self._execute_source_call(
                    source="sql",
                    operation=op_name,
                    fn=fn,
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)

            if has_dmca_table:
                strikes = self._execute_source_call(
                    source="sql",
                    operation=f"dmca_strikes_by_creator:{creator_id}",
                    fn=lambda cid=creator_id: sql.dmca_strikes_by_creator(cid, limit=limit),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if strikes is not None:
                    targeted_sql_results.append(strikes)

        emitted_ids = _collect_sql_evidence_ids(targeted_sql_results)
        for emp_id in entities.emp_ids:
            if f"sql:employees:{emp_id}" not in emitted_ids:
                emp = self._execute_source_call(
                    source="sql",
                    operation=f"employee_profile:{emp_id}",
                    fn=lambda eid=emp_id: sql.employee_profile(eid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if emp is not None:
                    targeted_sql_results.append(emp)
                    emitted_ids.update(ev.evidence_id for ev in emp.evidences)
            if has_perm_table:
                perms = self._execute_source_call(
                    source="sql",
                    operation=f"role_permissions_by_employee:{emp_id}",
                    fn=lambda eid=emp_id: sql.role_permissions_by_employee(eid, limit=limit),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if perms is not None:
                    targeted_sql_results.append(perms)
                    emitted_ids.update(ev.evidence_id for ev in perms.evidences)

        for ip_addr in entities.ip_addresses:
            res = self._execute_source_call(
                source="sql",
                operation=f"employee_by_ip:{ip_addr}",
                fn=lambda ip=ip_addr: sql.employee_by_ip(ip),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if res is not None:
                targeted_sql_results.append(res)

        if entities.incident_ids and _safe_has_table(sql, "incidents"):
            for inc_id in entities.incident_ids:
                res = self._execute_source_call(
                    source="sql",
                    operation=f"incident_detail:{inc_id}",
                    fn=lambda iid=inc_id: sql.incident_detail(iid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)

        if entities.strike_ids and has_dmca_table:
            for str_id in entities.strike_ids:
                res = self._execute_source_call(
                    source="sql",
                    operation=f"dmca_strike_detail:{str_id}",
                    fn=lambda sid=str_id: sql.dmca_strike_detail(sid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)

        if (entities.txn_ids or entities.viewer_ids) and _safe_has_table(sql, "transactions"):
            for txn_id in entities.txn_ids:
                res = self._execute_source_call(
                    source="sql",
                    operation=f"transaction_detail:{txn_id}",
                    fn=lambda tid=txn_id: sql.transaction_detail(tid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)
            for viewer_id in entities.viewer_ids:
                res = self._execute_source_call(
                    source="sql",
                    operation=f"transactions_by_viewer:{viewer_id}",
                    fn=lambda vid=viewer_id: sql.transactions_by_viewer(vid, limit=limit),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)

        if entities.project_ids and _safe_has_table(sql, "projects"):
            for prj_id in entities.project_ids:
                res = self._execute_source_call(
                    source="sql",
                    operation=f"project_detail:{prj_id}",
                    fn=lambda pid=prj_id: sql.project_detail(pid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)

        if entities.perm_ids and has_perm_table:
            for perm_id in entities.perm_ids:
                res = self._execute_source_call(
                    source="sql",
                    operation=f"role_permission_detail:{perm_id}",
                    fn=lambda pid=perm_id: sql.role_permission_detail(pid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)

        if entities.agency_ids:
            for agency_id in entities.agency_ids:
                res = self._execute_source_call(
                    source="sql",
                    operation=f"agency_detail:{agency_id}",
                    fn=lambda aid=agency_id: sql.agency_detail(aid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)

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
                broad_sql_results.append(res)

        if _INCIDENT_SQL_RE.search(question) and not entities.incident_ids and _safe_has_table(sql, "incidents"):
            res = self._execute_source_call(
                source="sql",
                operation="incidents_list",
                fn=lambda: sql.incidents_list(limit=limit),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if res is not None:
                broad_sql_results.append(res)

        if (
            _DMCA_SQL_RE.search(question)
            and not entities.strike_ids
            and not all_target_creators
            and has_dmca_table
        ):
            res = self._execute_source_call(
                source="sql",
                operation="dmca_strikes_list",
                fn=lambda: sql.dmca_strikes_list(limit=limit),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if res is not None:
                broad_sql_results.append(res)

        if _PROJECT_SQL_RE.search(question) and not entities.project_ids and _safe_has_table(sql, "projects"):
            res = self._execute_source_call(
                source="sql",
                operation="projects_list",
                fn=lambda: sql.projects_list(limit=limit),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if res is not None:
                broad_sql_results.append(res)

        if _AGENCY_SQL_RE.search(question) and not entities.agency_ids:
            res = self._execute_source_call(
                source="sql",
                operation="agencies_list",
                fn=lambda: sql.agencies_list(limit=limit),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if res is not None:
                broad_sql_results.append(res)

        return sql

    def _run_discovered_sql_followups(
        self,
        *,
        sql: SQLiteReadOnlyInvestigator,
        discovered: _DiscoveredSqlEntities,
        limit: int | None,
        targeted_sql_results: list[SQLQueryResult],
        emitted_ids: set[str],
        outcomes: list[SourceOutcome],
        errors_by_source: dict[str, list[str]],
    ) -> None:
        has_dmca_table = _safe_has_table(sql, "dmca_strikes")
        has_perm_table = _safe_has_table(sql, "role_permissions")

        for payout_id in discovered.payouts[:5]:
            if f"sql:payouts:{payout_id}" in emitted_ids:
                continue
            res = self._execute_source_call(
                source="sql",
                operation=f"payout_detail:{payout_id}",
                fn=lambda pid=payout_id: sql.payout_detail(pid),
                expected_error_type=SQLiteInvestigationError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if res is not None:
                targeted_sql_results.append(res)
                emitted_ids.update(ev.evidence_id for ev in res.evidences)

        for creator_id in discovered.creators[:5]:
            if f"sql:creators:{creator_id}" in emitted_ids:
                continue
            ops: list[tuple[str, Callable[[], SQLQueryResult]]] = [
                (f"creator_overview:{creator_id}", lambda cid=creator_id: sql.creator_overview(cid)),
                (
                    f"creator_payouts:{creator_id}",
                    lambda cid=creator_id: sql.creator_payouts(cid, limit=limit),
                ),
                (
                    f"fraud_overrides_by_creator:{creator_id}",
                    lambda cid=creator_id: sql.fraud_overrides_by_creator(cid, limit=limit),
                ),
            ]
            if has_dmca_table:
                ops.append(
                    (
                        f"dmca_strikes_by_creator:{creator_id}",
                        lambda cid=creator_id: sql.dmca_strikes_by_creator(cid, limit=limit),
                    )
                )
            for op_name, fn in ops:
                res = self._execute_source_call(
                    source="sql",
                    operation=op_name,
                    fn=fn,
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)
                    emitted_ids.update(ev.evidence_id for ev in res.evidences)

        for emp_id in discovered.employees[:5]:
            if f"sql:employees:{emp_id}" not in emitted_ids:
                emp = self._execute_source_call(
                    source="sql",
                    operation=f"employee_profile:{emp_id}",
                    fn=lambda eid=emp_id: sql.employee_profile(eid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if emp is not None:
                    targeted_sql_results.append(emp)
                    emitted_ids.update(ev.evidence_id for ev in emp.evidences)
            if has_perm_table and not any(f":{emp_id}" in op.operation and "role_permissions" in op.operation for op in outcomes):
                perms = self._execute_source_call(
                    source="sql",
                    operation=f"role_permissions_by_employee:{emp_id}",
                    fn=lambda eid=emp_id: sql.role_permissions_by_employee(eid, limit=limit),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if perms is not None:
                    targeted_sql_results.append(perms)
                    emitted_ids.update(ev.evidence_id for ev in perms.evidences)

        if discovered.incidents and _safe_has_table(sql, "incidents"):
            for inc_id in discovered.incidents[:3]:
                if f"sql:incidents:{inc_id}" in emitted_ids:
                    continue
                res = self._execute_source_call(
                    source="sql",
                    operation=f"incident_detail:{inc_id}",
                    fn=lambda iid=inc_id: sql.incident_detail(iid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)
                    emitted_ids.update(ev.evidence_id for ev in res.evidences)

        if discovered.strikes and has_dmca_table:
            for str_id in discovered.strikes[:5]:
                if f"sql:dmca_strikes:{str_id}" in emitted_ids:
                    continue
                res = self._execute_source_call(
                    source="sql",
                    operation=f"dmca_strike_detail:{str_id}",
                    fn=lambda sid=str_id: sql.dmca_strike_detail(sid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)
                    emitted_ids.update(ev.evidence_id for ev in res.evidences)

        if discovered.txns and _safe_has_table(sql, "transactions"):
            for txn_id in discovered.txns[:5]:
                if f"sql:transactions:{txn_id}" in emitted_ids:
                    continue
                res = self._execute_source_call(
                    source="sql",
                    operation=f"transaction_detail:{txn_id}",
                    fn=lambda tid=txn_id: sql.transaction_detail(tid),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    targeted_sql_results.append(res)
                    emitted_ids.update(ev.evidence_id for ev in res.evidences)

    def _run_ip_followups(
        self,
        *,
        discovered_ips: tuple[str, ...],
        sql: SQLiteReadOnlyInvestigator | None,
        logs: LogInvestigator | None,
        limit: int | None,
        targeted_sql_results: list[SQLQueryResult],
        log_results: list[LogQueryResult | BucketExposureResult],
        outcomes: list[SourceOutcome],
        errors_by_source: dict[str, list[str]],
    ) -> None:
        resolved_logs = logs
        if resolved_logs is None:
            try:
                resolved_logs = self._get_log_investigator()
            except LogInvestigationError:
                resolved_logs = None

        has_perm_table = _safe_has_table(sql, "role_permissions") if sql is not None else False
        for ip_addr in discovered_ips[:3]:
            if sql is not None:
                emp = self._execute_source_call(
                    source="sql",
                    operation=f"employee_by_ip:{ip_addr}",
                    fn=lambda ip=ip_addr: sql.employee_by_ip(ip),
                    expected_error_type=SQLiteInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if emp is not None:
                    targeted_sql_results.append(emp)
                    if has_perm_table:
                        for row in emp.rows:
                            eid = row.get("emp_id")
                            if isinstance(eid, str) and eid.strip():
                                perms = self._execute_source_call(
                                    source="sql",
                                    operation=f"role_permissions_by_employee:{eid}",
                                    fn=lambda emp_id=eid: sql.role_permissions_by_employee(
                                        emp_id, limit=limit
                                    ),
                                    expected_error_type=SQLiteInvestigationError,
                                    outcomes=outcomes,
                                    errors_by_source=errors_by_source,
                                )
                                if perms is not None:
                                    targeted_sql_results.append(perms)
            if resolved_logs is not None:
                log_res = self._execute_source_call(
                    source="log",
                    operation=f"log_events_by_entity:{ip_addr}",
                    fn=lambda ip=ip_addr: resolved_logs.log_events_by_entity(ip, limit=limit),
                    expected_error_type=LogInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if log_res is not None:
                    log_results.append(log_res)

    def _run_log_steps(
        self,
        *,
        run_s3: bool,
        entities: _ExtractedEntities,
        limit: int | None,
        log_results: list[LogQueryResult | BucketExposureResult],
        outcomes: list[SourceOutcome],
        errors_by_source: dict[str, list[str]],
    ) -> LogInvestigator | None:
        logs = self._execute_source_call(
            source="log",
            operation="init",
            fn=self._get_log_investigator,
            expected_error_type=LogInvestigationError,
            outcomes=outcomes,
            errors_by_source=errors_by_source,
        )
        if logs is None:
            return None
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
        return logs

    def _run_csv_steps(
        self,
        *,
        question: str,
        run_gifting: bool,
        run_gateway: bool,
        entities: _ExtractedEntities,
        limit: int | None,
        csv_results: list[CsvQueryResult],
        outcomes: list[SourceOutcome],
        errors_by_source: dict[str, list[str]],
    ) -> None:
        csv = self._execute_source_call(
            source="csv",
            operation="init",
            fn=self._get_csv_investigator,
            expected_error_type=CsvInvestigationError,
            outcomes=outcomes,
            errors_by_source=errors_by_source,
        )
        if csv is None:
            return
        outcomes.pop()

        if run_gifting:
            queried_gifting = False
            for cid in entities.creator_ids:
                queried_gifting = True
                res = self._execute_source_call(
                    source="csv",
                    operation=f"gifting_events:creator:{cid}",
                    fn=lambda c=cid: csv.gifting_events(creator_id=c, limit=limit),
                    expected_error_type=CsvInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    csv_results.append(res)
            for vid in entities.viewer_ids:
                queried_gifting = True
                res = self._execute_source_call(
                    source="csv",
                    operation=f"gifting_events:viewer:{vid}",
                    fn=lambda v=vid: csv.gifting_events(viewer_id=v, limit=limit),
                    expected_error_type=CsvInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    csv_results.append(res)
            for ip in entities.ip_addresses:
                queried_gifting = True
                res = self._execute_source_call(
                    source="csv",
                    operation=f"gifting_events:ip:{ip}",
                    fn=lambda addr=ip: csv.gifting_events(viewer_ip=addr, limit=limit),
                    expected_error_type=CsvInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    csv_results.append(res)
            if not queried_gifting:
                res = self._execute_source_call(
                    source="csv",
                    operation="gifting_events",
                    fn=lambda: csv.gifting_events(limit=limit),
                    expected_error_type=CsvInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    csv_results.append(res)

        if run_gateway:
            queried_gateway = False
            for tid in entities.txn_ids:
                queried_gateway = True
                res = self._execute_source_call(
                    source="csv",
                    operation=f"payment_gateway_events:txn:{tid}",
                    fn=lambda t=tid: csv.payment_gateway_events(txn_id=t, limit=limit),
                    expected_error_type=CsvInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    csv_results.append(res)
            for ref in entities.gateway_refs:
                queried_gateway = True
                res = self._execute_source_call(
                    source="csv",
                    operation=f"payment_gateway_events:ref:{ref}",
                    fn=lambda r=ref: csv.payment_gateway_events(gateway_ref=r, limit=limit),
                    expected_error_type=CsvInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    csv_results.append(res)
            if not queried_gateway:
                lower_q = question.lower()
                failed_only = "FAILED" if any(k in lower_q for k in ("fail", "declin", "error")) else None
                res = self._execute_source_call(
                    source="csv",
                    operation="payment_gateway_events",
                    fn=lambda: csv.payment_gateway_events(status=failed_only, limit=limit),
                    expected_error_type=CsvInvestigationError,
                    outcomes=outcomes,
                    errors_by_source=errors_by_source,
                )
                if res is not None:
                    csv_results.append(res)

    def _run_semantic_steps(
        self,
        *,
        question: str,
        entities: _ExtractedEntities,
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

        supports_vector_reuse = callable(getattr(semantic, "embed_query", None)) and callable(
            getattr(semantic, "search_with_vector", None)
        )
        query_vector: list[float] | None = None

        if supports_vector_reuse:
            query_vector = self._execute_source_call(
                source="semantic",
                operation="embed_query",
                fn=lambda: semantic.embed_query(question),
                expected_error_type=SemanticSearchError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
            if query_vector is None:
                return
            outcomes.pop()
            primary = self._execute_source_call(
                source="semantic",
                operation="search",
                fn=lambda vec=query_vector: semantic.search_with_vector(
                    question,
                    vec,
                    top_k=top_k,
                ),
                expected_error_type=SemanticSearchError,
                outcomes=outcomes,
                errors_by_source=errors_by_source,
            )
        else:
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
        uncovered_types = [
            st
            for st in _REQUIRED_SEMANTIC_COVERAGE_TYPES
            if not _has_meaningful_modality_coverage(
                primary.hits,
                source_type=st,
                question=question,
                entities=entities,
            )
        ]
        supplement_top_k = min(self.default_source_top_k, top_k)

        for source_type in uncovered_types:
            if supports_vector_reuse and query_vector is not None:
                search_fn = lambda st=source_type, vec=query_vector: semantic.search_with_vector(
                    question,
                    vec,
                    top_k=supplement_top_k,
                    source_types=[st],
                )
            else:
                search_fn = lambda st=source_type: semantic.search(
                    question,
                    top_k=supplement_top_k,
                    source_types=[st],
                )
            supp = self._execute_source_call(
                source="semantic",
                operation=f"search[{source_type.value}]",
                fn=search_fn,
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
    txn_ids = tuple(dict.fromkeys(m.upper() for m in _TXN_ID_RE.findall(question)))
    viewer_ids = tuple(dict.fromkeys(m.upper() for m in _VIEWER_ID_RE.findall(question)))
    gateway_refs = tuple(dict.fromkeys(m.upper() for m in _GATEWAY_REF_RE.findall(question)))
    strike_ids = tuple(dict.fromkeys(m.upper() for m in _STRIKE_ID_RE.findall(question)))
    project_ids = tuple(dict.fromkeys(m.upper() for m in _PROJECT_ID_RE.findall(question)))
    perm_ids = tuple(dict.fromkeys(m.upper() for m in _PERM_ID_RE.findall(question)))
    agency_ids = tuple(dict.fromkeys(m.upper() for m in _AGENCY_ID_RE.findall(question)))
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
        txn_ids=txn_ids,
        viewer_ids=viewer_ids,
        gateway_refs=gateway_refs,
        strike_ids=strike_ids,
        project_ids=project_ids,
        perm_ids=perm_ids,
        agency_ids=agency_ids,
    )


def _classify_route(
    question: str,
    entities: _ExtractedEntities,
) -> tuple[str, bool, bool, bool, bool, bool, bool]:
    """Return (route, run_payout, run_s3, run_sql, run_log, run_gifting_csv, run_gateway_csv) deterministically."""
    is_payout = bool(
        _PAYOUT_PRIMARY_RE.search(question) or _CREATOR_PAYOUT_CONTEXT_RE.search(question)
    )
    is_s3 = bool(_S3_EXPOSURE_RE.search(question))
    run_gifting_csv = bool(entities.viewer_ids or _GIFTING_CSV_RE.search(question))
    run_gateway_csv = bool(
        entities.txn_ids or entities.gateway_refs or _GATEWAY_CSV_RE.search(question)
    )
    has_domain_sql_keyword = bool(
        _DMCA_SQL_RE.search(question)
        or _INCIDENT_SQL_RE.search(question)
        or _PROJECT_SQL_RE.search(question)
        or _AGENCY_SQL_RE.search(question)
        or _PERMISSION_SQL_RE.search(question)
        or _TRANSACTION_SQL_RE.search(question)
    )
    has_s3_sql_context = bool(
        entities.incident_ids
        or entities.emp_ids
        or entities.ip_addresses
        or entities.creator_ids
        or entities.payout_ids
    )

    if is_payout and is_s3:
        return "hybrid_fallback", True, True, True, True, run_gifting_csv, run_gateway_csv
    if is_s3 and has_s3_sql_context:
        return "hybrid_fallback", False, True, True, True, run_gifting_csv, run_gateway_csv
    if is_payout:
        return "payout_kyc", True, False, True, False, run_gifting_csv, run_gateway_csv
    if is_s3:
        return "s3_exposure", False, True, False, True, run_gifting_csv, run_gateway_csv
    if entities.has_structured_entities or run_gifting_csv or run_gateway_csv or has_domain_sql_keyword:
        run_sql = bool(
            entities.creator_ids
            or entities.payout_ids
            or entities.emp_ids
            or entities.incident_ids
            or entities.ip_addresses
            or entities.txn_ids
            or entities.viewer_ids
            or entities.strike_ids
            or entities.project_ids
            or entities.perm_ids
            or entities.agency_ids
            or has_domain_sql_keyword
        )
        run_log = bool(
            entities.emp_ids
            or entities.ip_addresses
            or entities.incident_ids
            or entities.creator_ids
            or entities.bucket
        )
        run_s3_from_bucket = bool(entities.bucket)
        return (
            "hybrid_fallback",
            False,
            run_s3_from_bucket,
            run_sql,
            run_log,
            run_gifting_csv,
            run_gateway_csv,
        )
    return "semantic", False, False, False, False, False, False


def _collect_evidences(
    out: dict[str, Evidence],
    evidences: tuple[Evidence, ...],
) -> None:
    for ev in evidences:
        if ev.evidence_id not in out:
            out[ev.evidence_id] = ev


def _collect_sql_evidence_ids(sql_results: list[SQLQueryResult]) -> set[str]:
    return {ev.evidence_id for res in sql_results for ev in res.evidences}


def _safe_has_table(sql: SQLiteReadOnlyInvestigator, table_name: str) -> bool:
    try:
        return sql.has_table(table_name)
    except SQLiteInvestigationError:
        return False


@dataclass(frozen=True)
class _DiscoveredSqlEntities:
    creators: tuple[str, ...] = ()
    payouts: tuple[str, ...] = ()
    employees: tuple[str, ...] = ()
    incidents: tuple[str, ...] = ()
    strikes: tuple[str, ...] = ()
    txns: tuple[str, ...] = ()

    @property
    def any_found(self) -> bool:
        return bool(
            self.creators
            or self.payouts
            or self.employees
            or self.incidents
            or self.strikes
            or self.txns
        )


def _extract_discovered_internal_ips(
    *,
    entities: _ExtractedEntities,
    log_results: list[LogQueryResult | BucketExposureResult],
    semantic_results: list[SemanticSearchResult],
) -> tuple[str, ...]:
    already = set(entities.ip_addresses)
    discovered: list[str] = []

    def _add_ip(candidate: object) -> None:
        if not isinstance(candidate, str):
            return
        ip = candidate.strip()
        if _INTERNAL_ACTOR_IP_RE.fullmatch(ip) and ip != "10.0.0.1" and ip not in already and ip not in discovered:
            discovered.append(ip)

    for log_res in log_results:
        records = getattr(log_res, "records", ())
        for rec in records:
            if isinstance(rec, Mapping):
                _add_ip(rec.get("actor_ip"))
                _add_ip(rec.get("ip"))
        exposure_evs = getattr(log_res, "exposure_evidences", ())
        for ev in exposure_evs:
            for ip in _IPV4_RE.findall(ev.content):
                _add_ip(ip)

    for sem_res in semantic_results:
        for ev in sem_res.evidences:
            for ip in _IPV4_RE.findall(ev.content):
                _add_ip(ip)

    return tuple(discovered)


def _extract_discovered_sql_entities(
    *,
    entities: _ExtractedEntities,
    targeted_sql_results: list[SQLQueryResult],
    broad_sql_results: list[SQLQueryResult] = (),  # type: ignore[assignment]
    semantic_results: list[SemanticSearchResult],
    emitted_ids: set[str],
) -> _DiscoveredSqlEntities:
    discovered_creators: list[str] = []
    discovered_payouts: list[str] = []
    discovered_employees: list[str] = []
    discovered_incidents: list[str] = []
    discovered_strikes: list[str] = []
    discovered_txns: list[str] = []

    def _add_creator(cid: str) -> None:
        normalized = cid.upper()
        if f"sql:creators:{normalized}" not in emitted_ids and normalized not in discovered_creators:
            discovered_creators.append(normalized)

    def _add_payout(pid: str) -> None:
        normalized = pid.upper()
        if f"sql:payouts:{normalized}" not in emitted_ids and normalized not in discovered_payouts:
            discovered_payouts.append(normalized)

    def _add_emp(eid: str) -> None:
        normalized = eid.upper()
        if f"sql:employees:{normalized}" not in emitted_ids and normalized not in discovered_employees:
            discovered_employees.append(normalized)

    def _add_incident(iid: str) -> None:
        normalized = iid.upper()
        if f"sql:incidents:{normalized}" not in emitted_ids and normalized not in discovered_incidents:
            discovered_incidents.append(normalized)

    def _add_strike(sid: str) -> None:
        normalized = sid.upper()
        if f"sql:dmca_strikes:{normalized}" not in emitted_ids and normalized not in discovered_strikes:
            discovered_strikes.append(normalized)

    def _add_txn(tid: str) -> None:
        normalized = tid.upper()
        if f"sql:transactions:{normalized}" not in emitted_ids and normalized not in discovered_txns:
            discovered_txns.append(normalized)

    for sql_res in (*targeted_sql_results, *broad_sql_results):
        for row in sql_res.rows:
            for key in (
                "approver_manager_id",
                "analyst_manager_id",
                "owner_manager_id",
                "lead_manager_id",
                "manager_id",
                "channel_updated_by",
                "owner_id",
                "lead_emp_id",
            ):
                val = row.get(key)
                if isinstance(val, str) and _EMP_ID_RE.fullmatch(val.strip()):
                    _add_emp(val.strip())

    focus_tokens: list[str] = [
        *entities.creator_ids,
        *entities.payout_ids,
        *entities.emp_ids,
        *entities.incident_ids,
    ]
    if not focus_tokens:
        for sql_res in broad_sql_results:
            for row in sql_res.rows:
                for key in ("creator_id", "payout_id", "incident_id", "emp_id"):
                    val = row.get(key)
                    if isinstance(val, str) and val.strip():
                        focus_tokens.append(val.strip().upper())

    target_patterns = tuple(
        re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE)
        for tok in dict.fromkeys(focus_tokens)
    )
    for sem_res in semantic_results:
        for ev in sem_res.evidences:
            if target_patterns and not any(pat.search(ev.content) for pat in target_patterns):
                continue
            for cid in _CREATOR_ID_RE.findall(ev.content):
                _add_creator(cid)
            for pid in _PAYOUT_ID_RE.findall(ev.content):
                _add_payout(pid)
            for eid in _EMP_ID_RE.findall(ev.content):
                _add_emp(eid)
            for iid in _INCIDENT_ID_RE.findall(ev.content):
                _add_incident(iid)
            for sid in _STRIKE_ID_RE.findall(ev.content):
                _add_strike(sid)
            for tid in _TXN_ID_RE.findall(ev.content):
                _add_txn(tid)

    return _DiscoveredSqlEntities(
        creators=tuple(discovered_creators),
        payouts=tuple(discovered_payouts),
        employees=tuple(discovered_employees),
        incidents=tuple(discovered_incidents),
        strikes=tuple(discovered_strikes),
        txns=tuple(discovered_txns),
    )


def _iter_metadata_text(value: object) -> list[str]:
    texts: list[str] = []
    if isinstance(value, str):
        texts.append(value)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                texts.append(key)
            texts.extend(_iter_metadata_text(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            texts.extend(_iter_metadata_text(item))
    return texts


def _build_question_entity_patterns(entities: _ExtractedEntities) -> tuple[re.Pattern[str], ...]:
    tokens: list[str] = [
        *entities.creator_ids,
        *entities.payout_ids,
        *entities.emp_ids,
        *entities.incident_ids,
        *entities.txn_ids,
        *entities.viewer_ids,
        *entities.gateway_refs,
        *entities.strike_ids,
        *entities.project_ids,
        *entities.perm_ids,
        *entities.agency_ids,
        *entities.ip_addresses,
    ]
    if entities.bucket:
        tokens.append(f"s3://{entities.bucket}")
        tokens.append(entities.bucket)
    return tuple(
        re.compile(
            rf"(?<![A-Za-z0-9_-])(?<![A-Za-z0-9_-]\.){re.escape(tok)}(?![A-Za-z0-9_-]|\.[A-Za-z0-9_-])",
            re.IGNORECASE,
        )
        for tok in dict.fromkeys(tokens)
    )


def _normalize_topical_token(token: str) -> str:
    lowered = token.lower()
    if len(lowered) < 4:
        return lowered
    if lowered.endswith("ies") and len(lowered) >= 5:
        return lowered[:-3] + "y"
    if lowered.endswith("ied") and len(lowered) >= 5:
        return lowered[:-3] + "y"
    if lowered.endswith("ing") and len(lowered) >= 7:
        return lowered[:-3]
    if lowered.endswith("ure") and len(lowered) >= 7:
        return lowered[:-3]
    if lowered.endswith("ed") and len(lowered) >= 6:
        return lowered[:-2]
    if lowered.endswith("ly") and len(lowered) >= 6:
        return lowered[:-2]
    if lowered.endswith("es") and len(lowered) >= 5:
        return lowered[:-2]
    if lowered.endswith("s") and not lowered.endswith("ss"):
        return lowered[:-1]
    return lowered


def _extract_topical_tokens(
    text: str,
    *,
    excluded_tokens: frozenset[str] = frozenset(),
) -> frozenset[str]:
    normalized: set[str] = set()
    for raw in _WORD_TOKEN_RE.findall(text.lower()):
        if len(raw) < 2 or raw.isdigit():
            continue
        if raw in _TOPICAL_STOPWORDS or raw in excluded_tokens:
            continue
        stem = _normalize_topical_token(raw)
        if stem in _TOPICAL_STOPWORDS or stem in excluded_tokens:
            continue
        normalized.add(stem)
    return frozenset(normalized)


def _hit_has_meaningful_relevance(
    hit: SemanticSearchHit,
    *,
    entity_patterns: Sequence[re.Pattern[str]],
    topical_tokens: frozenset[str],
    min_score: float = DEFAULT_MIN_MEANINGFUL_SEMANTIC_SCORE,
) -> bool:
    ev = hit.evidence
    parts = [ev.content, ev.citation, ev.source_file, ev.source_record_id or ""]
    parts.extend(_iter_metadata_text(ev.metadata))
    haystack = " ".join(parts)

    if entity_patterns and any(pat.search(haystack) for pat in entity_patterns):
        return True

    if hit.score < min_score or not topical_tokens:
        return False

    hit_tokens = _extract_topical_tokens(haystack)
    return bool(topical_tokens & hit_tokens)


def _has_meaningful_modality_coverage(
    hits: Sequence[SemanticSearchHit],
    *,
    source_type: SourceType,
    question: str,
    entities: _ExtractedEntities,
    min_score: float = DEFAULT_MIN_MEANINGFUL_SEMANTIC_SCORE,
) -> bool:
    type_hits = [hit for hit in hits if hit.source_type == source_type]
    if not type_hits:
        return False

    entity_patterns = _build_question_entity_patterns(entities)
    excluded: set[str] = set()
    for tok in (*entities.creator_ids, *entities.payout_ids, *entities.emp_ids, *entities.incident_ids):
        for piece in _WORD_TOKEN_RE.findall(tok.lower()):
            excluded.add(piece)
    topical_tokens = _extract_topical_tokens(question, excluded_tokens=frozenset(excluded))

    return any(
        _hit_has_meaningful_relevance(
            hit,
            entity_patterns=entity_patterns,
            topical_tokens=topical_tokens,
            min_score=min_score,
        )
        for hit in type_hits
    )
