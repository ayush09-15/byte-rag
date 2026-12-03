"""Provider-independent answer generation grounded in BYTE Evidence."""

from app.generation.answer_generator import (
    DEFAULT_MAX_EVIDENCES_IN_PROMPT,
    AnswerGenerationError,
    AnswerGenerator,
)
from app.generation.cohere_provider import DEFAULT_COHERE_CHAT_MODEL, CohereChatProvider
from app.generation.factory import SUPPORTED_CHAT_PROVIDERS, create_chat_provider
from app.generation.gemini_provider import DEFAULT_GEMINI_CHAT_MODEL, GeminiChatProvider
from app.generation.models import AnswerStatus, CitedClaim, GeneratedAnswer
from app.generation.provider import ChatProvider, ChatProviderError

__all__ = [
    "AnswerGenerationError",
    "AnswerGenerator",
    "AnswerStatus",
    "ChatProvider",
    "ChatProviderError",
    "CitedClaim",
    "CohereChatProvider",
    "DEFAULT_COHERE_CHAT_MODEL",
    "DEFAULT_GEMINI_CHAT_MODEL",
    "DEFAULT_MAX_EVIDENCES_IN_PROMPT",
    "GeminiChatProvider",
    "GeneratedAnswer",
    "SUPPORTED_CHAT_PROVIDERS",
    "create_chat_provider",
]
