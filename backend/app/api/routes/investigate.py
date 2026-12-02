from __future__ import annotations

from functools import lru_cache
import re

from fastapi import APIRouter, Depends, HTTPException, status

from app.generation import AnswerGenerationError, ChatProviderError
from app.retrieval import InvestigationError
from app.schemas.investigate import (
    InvestigateRequest,
    InvestigateResponse,
    SourceOutcomeResponse,
)
from app.services import InvestigationService, InvestigationServiceResult

router = APIRouter(tags=["investigation"])

_SAFE_SOURCE_ERROR_MESSAGES: dict[str, str] = {
    "sql": "SQL retrieval failed.",
    "semantic": "Semantic retrieval failed.",
    "log": "Log retrieval failed.",
    "csv": "CSV retrieval failed.",
}
_DEFAULT_SAFE_SOURCE_ERROR_MESSAGE = "Retrieval source failed."
_SOURCE_ERROR_GAP_RE = re.compile(r"^Source\s+'([^']+)'\s+reported an error:\s*.*$", re.DOTALL)


def _sanitize_source_error(source: str) -> str:
    normalized = source.strip().lower()
    return _SAFE_SOURCE_ERROR_MESSAGES.get(normalized, _DEFAULT_SAFE_SOURCE_ERROR_MESSAGE)


def _sanitize_conflicts_or_gaps(gaps: list[str] | tuple[str, ...]) -> list[str]:
    sanitized: list[str] = []
    for gap in gaps:
        match = _SOURCE_ERROR_GAP_RE.match(gap.strip())
        if match is not None:
            sanitized.append(_sanitize_source_error(match.group(1)))
        else:
            sanitized.append(gap)
    return list(dict.fromkeys(sanitized))


@lru_cache(maxsize=1)
def get_investigation_service() -> InvestigationService:
    """Return a cached lazy InvestigationService instance shared across requests."""
    return InvestigationService()


@router.post(
    "/investigate",
    response_model=InvestigateResponse,
    summary="Run multi-source enterprise investigation",
)
def investigate_question(
    payload: InvestigateRequest,
    service: InvestigationService = Depends(get_investigation_service),
) -> InvestigateResponse:
    """Retrieve evidence across enterprise sources and return a grounded answer."""
    try:
        result: InvestigationServiceResult = service.investigate(
            payload.question,
            semantic_top_k=payload.semantic_top_k,
            limit=payload.limit,
        )
    except InvestigationError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Investigation request failed validation.",
        ) from None
    except (ChatProviderError, AnswerGenerationError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Answer generation service is currently unavailable.",
        ) from None

    return InvestigateResponse(
        question=result.question,
        status=result.answer.status,
        answer=result.answer.answer,
        supported_facts=list(result.answer.supported_facts),
        inferences=list(result.answer.inferences),
        conflicts_or_gaps=_sanitize_conflicts_or_gaps(result.answer.conflicts_or_gaps),
        citations=list(result.answer.citations),
        route=result.investigation.route,
        selected_sources=list(result.investigation.selected_sources),
        source_outcomes=[
            SourceOutcomeResponse(
                source=outcome.source,
                operation=outcome.operation,
                ok=outcome.ok,
                evidence_count=outcome.evidence_count,
                error=(
                    _sanitize_source_error(outcome.source)
                    if (not outcome.ok or outcome.error is not None)
                    else None
                ),
            )
            for outcome in result.investigation.source_outcomes
        ],
        source_errors={
            source: _sanitize_source_error(source)
            for source in result.investigation.source_errors
        },
    )
