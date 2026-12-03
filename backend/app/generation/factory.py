from __future__ import annotations

from app.core.config import Settings, get_settings
from app.generation.cohere_provider import CohereChatProvider
from app.generation.gemini_provider import GeminiChatProvider
from app.generation.provider import ChatProvider, ChatProviderError

SUPPORTED_CHAT_PROVIDERS: tuple[str, ...] = ("cohere", "gemini")


def create_chat_provider(settings: Settings | None = None) -> ChatProvider:
    """Create a configured ChatProvider instance from application Settings."""
    if settings is not None and not isinstance(settings, Settings):
        raise ChatProviderError(
            f"Expected Settings instance or None, got {type(settings).__name__}."
        )

    resolved_settings = settings if settings is not None else get_settings()
    raw_provider = getattr(resolved_settings, "chat_provider", None)
    if not isinstance(raw_provider, str) or not raw_provider.strip():
        raise ChatProviderError("Configured chat_provider must be a non-empty string.")

    provider_name = raw_provider.strip().lower()
    if provider_name == "cohere":
        return CohereChatProvider(settings=resolved_settings)
    if provider_name == "gemini":
        return GeminiChatProvider(settings=resolved_settings)

    supported = ", ".join(SUPPORTED_CHAT_PROVIDERS)
    raise ChatProviderError(
        f"Unsupported chat provider: {provider_name!r}. Supported providers: {supported}."
    )
