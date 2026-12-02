from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import cohere
from cohere.core.api_error import ApiError
from cohere.core.request_options import RequestOptions
from cohere.types.chat_message_v2 import SystemChatMessageV2, UserChatMessageV2
from cohere.types.response_format_v2 import (
    JsonObjectResponseFormatV2,
    TextResponseFormatV2,
)
import httpx

from app.core.config import Settings, get_settings
from app.generation.provider import ChatProviderError

DEFAULT_COHERE_CHAT_MODEL = "command-a-03-2025"
DEFAULT_COHERE_CHAT_TIMEOUT_SECONDS = 45.0
DEFAULT_COHERE_CHAT_MAX_TOKENS = 2048
DEFAULT_COHERE_CHAT_TEMPERATURE = 0.0

_DISALLOWED_FINISH_REASONS: frozenset[str] = frozenset(
    {"ERROR", "TIMEOUT", "MAX_TOKENS", "TOOL_CALL"}
)


class CohereChatProvider:
    """ChatProvider implementation backed by Cohere ClientV2.chat."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        client: cohere.ClientV2 | None = None,
    ) -> None:
        resolved_settings = settings if settings is not None else get_settings()

        raw_model = model if model is not None else resolved_settings.cohere_chat_model
        raw_temperature = (
            temperature
            if temperature is not None
            else resolved_settings.cohere_chat_temperature
        )
        raw_max_tokens = (
            max_tokens if max_tokens is not None else resolved_settings.cohere_chat_max_tokens
        )
        raw_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else resolved_settings.cohere_chat_timeout_seconds
        )

        self.model = _validate_non_blank_str(raw_model, field_name="model")
        self.temperature = _validate_non_negative_float(
            raw_temperature, field_name="temperature"
        )
        self.max_tokens = _validate_positive_int(raw_max_tokens, field_name="max_tokens")
        self.timeout_seconds = _validate_positive_float(
            raw_timeout, field_name="timeout_seconds"
        )

        if client is not None:
            if not callable(getattr(client, "chat", None)):
                raise ChatProviderError("Injected Cohere client must implement chat().")
            self._client = client
            return

        if resolved_settings.cohere_api_key is None:
            raise ChatProviderError("COHERE_API_KEY is not configured.")

        api_key = resolved_settings.cohere_api_key.get_secret_value().strip()
        if not api_key:
            raise ChatProviderError("COHERE_API_KEY is empty.")

        # Explicit timeout overrides ClientV2's 300-second default.
        self._client = cohere.ClientV2(api_key=api_key, timeout=self.timeout_seconds)

    def generate_text(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        json_mode: bool = True,
    ) -> str:
        """Call Cohere ClientV2.chat and extract validated text response."""
        normalized_system = _validate_non_blank_str(
            system_instruction, field_name="system_instruction"
        )
        normalized_prompt = _validate_non_blank_str(
            user_prompt, field_name="user_prompt"
        )
        if not isinstance(json_mode, bool):
            raise ChatProviderError("json_mode must be a boolean.")

        messages = [
            SystemChatMessageV2(content=normalized_system),
            UserChatMessageV2(content=normalized_prompt),
        ]
        response_format = (
            JsonObjectResponseFormatV2(type="json_object")
            if json_mode
            else TextResponseFormatV2(type="text")
        )

        request_options: RequestOptions = {
            "max_retries": 0,
            "timeout_in_seconds": max(1, math.ceil(self.timeout_seconds)),
        }

        try:
            response = self._client.chat(
                model=self.model,
                messages=messages,
                response_format=response_format,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                request_options=request_options,
            )
        except ChatProviderError:
            raise
        except ApiError as exc:
            status_code = _extract_cohere_status_code(exc)
            raise ChatProviderError(
                f"Cohere chat request failed ({type(exc).__name__}, status={status_code})."
            ) from None
        except (TimeoutError, ConnectionError, httpx.TransportError) as exc:
            raise ChatProviderError(
                f"Transient network error during Cohere chat request ({type(exc).__name__})."
            ) from None
        except Exception as exc:  # noqa: BLE001
            raise ChatProviderError(
                f"Unexpected error during Cohere chat request ({type(exc).__name__})."
            ) from None

        return _extract_chat_response_text(response)


def _extract_chat_response_text(response: object) -> str:
    if response is None:
        raise ChatProviderError("Cohere chat returned an empty response.")

    finish_reason = getattr(response, "finish_reason", None)
    if isinstance(finish_reason, str):
        normalized_reason = finish_reason.strip().upper()
        if normalized_reason in _DISALLOWED_FINISH_REASONS:
            raise ChatProviderError(
                f"Cohere chat response terminated abnormally (finish_reason={normalized_reason})."
            )

    message = getattr(response, "message", None)
    content_items = getattr(message, "content", None)
    if (
        content_items is None
        or isinstance(content_items, (str, bytes))
        or not isinstance(content_items, Sequence)
        or not content_items
    ):
        raise ChatProviderError("Cohere chat response contained no message content items.")

    text_parts: list[str] = []
    for item in content_items:
        item_type = item.get("type") if isinstance(item, Mapping) else getattr(item, "type", None)
        if item_type != "text":
            continue
        raw_text = item.get("text") if isinstance(item, Mapping) else getattr(item, "text", None)
        if isinstance(raw_text, str) and raw_text:
            text_parts.append(raw_text)

    combined = "".join(text_parts).strip()
    if not combined:
        raise ChatProviderError("Cohere chat response contained no non-blank text content.")
    return combined


def _extract_cohere_status_code(exc: ApiError) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int) and not isinstance(code, bool) and code > 0:
        return code
    return None


def _validate_non_blank_str(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChatProviderError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _validate_positive_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ChatProviderError(f"{field_name} must be a positive integer.")
    return value


def _validate_positive_float(value: object, *, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ChatProviderError(f"{field_name} must be a finite number > 0.")
    return float(value)


def _validate_non_negative_float(value: object, *, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ChatProviderError(f"{field_name} must be a finite number >= 0.")
    return float(value)
