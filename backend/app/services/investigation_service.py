from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.generation import (
    AnswerGenerationError,
    AnswerGenerator,
    ChatProvider,
    ChatProviderError,
    GeminiChatProvider,
    GeneratedAnswer,
    create_chat_provider,
)
from app.generation.answer_generator import DEFAULT_MAX_EVIDENCES_IN_PROMPT
from app.generation.gemini_provider import DEFAULT_GEMINI_MAX_EVIDENCES_IN_PROMPT
from app.retrieval import (
    InvestigationError,
    InvestigationOrchestrator,
    InvestigationResult,
)


@dataclass(frozen=True)
class InvestigationServiceResult:
    """Combined multi-source retrieval evidence and grounded answer result."""

    question: str
    answer: GeneratedAnswer
    investigation: InvestigationResult


class InvestigationService:
    """Thin service coordinating multi-source evidence retrieval and grounded answer generation."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        orchestrator: InvestigationOrchestrator | None = None,
        chat_provider: ChatProvider | None = None,
        answer_generator: AnswerGenerator | None = None,
    ) -> None:
        if settings is not None and not isinstance(settings, Settings):
            raise InvestigationError(
                f"Expected Settings instance or None, got {type(settings).__name__}."
            )
        if orchestrator is not None and not callable(getattr(orchestrator, "investigate", None)):
            raise InvestigationError("Injected orchestrator must implement investigate().")
        if chat_provider is not None and not callable(getattr(chat_provider, "generate_text", None)):
            raise ChatProviderError("Injected chat_provider must implement generate_text().")
        if answer_generator is not None and not callable(
            getattr(answer_generator, "generate_from_investigation", None)
        ):
            raise AnswerGenerationError(
                "Injected answer_generator must implement generate_from_investigation()."
            )
        if (
            chat_provider is not None
            and answer_generator is not None
            and getattr(answer_generator, "chat_provider", None) is not chat_provider
        ):
            raise AnswerGenerationError(
                "Provide either answer_generator or a distinct chat_provider, not conflicting instances."
            )

        self._settings = settings
        self._orchestrator = orchestrator
        self._chat_provider = chat_provider
        self._answer_generator = answer_generator

    def investigate(
        self,
        question: str,
        *,
        semantic_top_k: int | None = None,
        limit: int | None = None,
    ) -> InvestigationServiceResult:
        """Execute multi-source retrieval and grounded answer synthesis for a question."""
        if not isinstance(question, str) or not question.strip():
            raise InvestigationError("question must be a non-empty string.")

        investigation = self._get_orchestrator().investigate(
            question,
            semantic_top_k=semantic_top_k,
            limit=limit,
        )
        if not isinstance(investigation, InvestigationResult):
            raise InvestigationError(
                f"Expected InvestigationResult from orchestrator, got {type(investigation).__name__}."
            )

        answer = self._get_answer_generator().generate_from_investigation(investigation)
        return InvestigationServiceResult(
            question=investigation.question,
            answer=answer,
            investigation=investigation,
        )

    def _resolve_settings(self) -> Settings:
        if self._settings is None:
            self._settings = get_settings()
        return self._settings

    def _get_orchestrator(self) -> InvestigationOrchestrator:
        if self._orchestrator is None:
            self._orchestrator = InvestigationOrchestrator(settings=self._resolve_settings())
        return self._orchestrator

    def _get_chat_provider(self) -> ChatProvider:
        if self._chat_provider is None:
            self._chat_provider = create_chat_provider(self._resolve_settings())
        return self._chat_provider

    def _get_answer_generator(self) -> AnswerGenerator:
        if self._answer_generator is None:
            chat_provider = self._get_chat_provider()
            self._answer_generator = AnswerGenerator(
                chat_provider,
                max_evidences=self._resolve_max_evidences(chat_provider),
            )
        return self._answer_generator

    def _resolve_max_evidences(self, chat_provider: ChatProvider) -> int:
        if self._settings is not None:
            return self._settings.max_evidences_in_prompt
        if isinstance(chat_provider, GeminiChatProvider):
            return DEFAULT_GEMINI_MAX_EVIDENCES_IN_PROMPT
        return DEFAULT_MAX_EVIDENCES_IN_PROMPT
