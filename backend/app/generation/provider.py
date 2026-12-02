from __future__ import annotations

from typing import Protocol, runtime_checkable


class ChatProviderError(Exception):
    """Raised when an underlying chat/LLM provider call fails."""


@runtime_checkable
class ChatProvider(Protocol):
    """Provider-independent interface for text/JSON generation from system and user prompts."""

    def generate_text(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        json_mode: bool = True,
    ) -> str:
        """Generate a text response for a system instruction and user prompt."""
        ...
