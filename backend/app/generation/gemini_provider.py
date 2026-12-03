from __future__ import annotations

import math
from google import genai
from google.genai import errors, types
import httpx

from app.core.config import Settings, get_settings
from app.generation.provider import ChatProviderError

DEFAULT_GEMINI_CHAT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_CHAT_TIMEOUT_SECONDS = 45.0
DEFAULT_GEMINI_CHAT_MAX_TOKENS = 2048
DEFAULT_GEMINI_CHAT_TEMPERATURE = 0.0
DEFAULT_GEMINI_MAX_EVIDENCES_IN_PROMPT = 160

_DISALLOWED_FINISH_REASONS: frozenset[str] = frozenset(
    {"MAX_TOKENS", "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}
)


class GeminiChatProvider:
    """ChatProvider implementation backed by Google Gemini generate_content."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        client: genai.Client | None = None,
    ) -> None:
        resolved_settings = settings if settings is not None else get_settings()

        raw_model = model if model is not None else resolved_settings.gemini_chat_model
        raw_temperature = (
            temperature
            if temperature is not None
            else resolved_settings.gemini_chat_temperature
        )
        raw_max_tokens = (
            max_tokens if max_tokens is not None else resolved_settings.gemini_chat_max_tokens
        )
        raw_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else resolved_settings.gemini_chat_timeout_seconds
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
            models_attr = getattr(client, "models", None)
            if models_attr is None or not callable(getattr(models_attr, "generate_content", None)):
                raise ChatProviderError(
                    "Injected Gemini client must implement models.generate_content()."
                )
            self._client = client
            return

        if resolved_settings.google_api_key is None:
            raise ChatProviderError("GOOGLE_API_KEY is not configured.")

        api_key = resolved_settings.google_api_key.get_secret_value().strip()
        if not api_key:
            raise ChatProviderError("GOOGLE_API_KEY is empty.")

        timeout_ms = max(1, math.ceil(self.timeout_seconds * 1000))
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def generate_text(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        json_mode: bool = True,
    ) -> str:
        """Call Gemini models.generate_content and return validated text output."""
        normalized_system = _validate_non_blank_str(
            system_instruction, field_name="system_instruction"
        )
        normalized_prompt = _validate_non_blank_str(
            user_prompt, field_name="user_prompt"
        )
        if not isinstance(json_mode, bool):
            raise ChatProviderError("json_mode must be a boolean.")

        config = types.GenerateContentConfig(
            system_instruction=normalized_system,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
            response_mime_type="application/json" if json_mode else "text/plain",
        )

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=normalized_prompt,
                config=config,
            )
        except ChatProviderError:
            raise
        except errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            raise ChatProviderError(
                f"Gemini chat request failed ({type(exc).__name__}, status={status_code})."
            ) from None
        except (TimeoutError, ConnectionError, httpx.TransportError) as exc:
            raise ChatProviderError(
                f"Transient network error during Gemini chat request ({type(exc).__name__})."
            ) from None
        except Exception as exc:  # noqa: BLE001
            raise ChatProviderError(
                f"Unexpected error during Gemini chat request ({type(exc).__name__})."
            ) from None

        return _extract_gemini_response_text(response)


def _extract_gemini_response_text(response: object) -> str:
    if response is None:
        raise ChatProviderError("Gemini chat returned an empty response.")

    candidates = getattr(response, "candidates", None)
    if candidates:
        first = candidates[0]
        finish_reason = getattr(first, "finish_reason", None)
        if finish_reason is not None:
            reason_str = str(getattr(finish_reason, "name", finish_reason)).strip().upper()
            if "." in reason_str:
                reason_str = reason_str.split(".")[-1]
            if reason_str in _DISALLOWED_FINISH_REASONS:
                raise ChatProviderError(
                    f"Gemini chat response terminated abnormally (finish_reason={reason_str})."
                )

    raw_text = getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ChatProviderError("Gemini chat response contained no non-blank text content.")
    return raw_text.strip()


def _validate_non_blank_str(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChatProviderError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _validate_positive_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ChatProviderError(f"{field_name} must be a positive integer.")
    return value


def _validate_positive_float(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ChatProviderError(f"{field_name} must be a positive number.")
    num = float(value)
    if not math.isfinite(num) or num <= 0:
        raise ChatProviderError(f"{field_name} must be a positive finite number.")
    return num


def _validate_non_negative_float(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ChatProviderError(f"{field_name} must be a non-negative number.")
    num = float(value)
    if not math.isfinite(num) or num < 0:
        raise ChatProviderError(f"{field_name} must be a non-negative finite number.")
    return num
