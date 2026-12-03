from __future__ import annotations

from typing import Any

import cohere
from google import genai
from pydantic import SecretStr
import pytest

from app.core.config import Settings
from app.generation import (
    SUPPORTED_CHAT_PROVIDERS,
    ChatProvider,
    ChatProviderError,
    CohereChatProvider,
    GeminiChatProvider,
    create_chat_provider,
)
from app.generation import factory as generation_factory


def _patch_cohere_client(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    recorded: list[dict[str, Any]] = []

    class _RecordingClientV2:
        def __init__(self, *, api_key: str, timeout: float | None = None) -> None:
            recorded.append({"api_key": api_key, "timeout": timeout})

        def chat(self, **kwargs: Any) -> object:
            raise AssertionError("Live SDK chat() must not be invoked in factory tests.")

    monkeypatch.setattr(cohere, "ClientV2", _RecordingClientV2)
    return recorded


def _patch_gemini_client(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    recorded: list[dict[str, Any]] = []

    class _RecordingModels:
        def generate_content(self, **kwargs: Any) -> object:
            raise AssertionError("Live SDK generate_content() must not be invoked in factory tests.")

    class _RecordingGenaiClient:
        def __init__(self, *, api_key: str, http_options: Any = None) -> None:
            timeout_ms = getattr(http_options, "timeout", None)
            recorded.append({"api_key": api_key, "timeout_ms": timeout_ms})
            self.models = _RecordingModels()

    monkeypatch.setattr(genai, "Client", _RecordingGenaiClient)
    return recorded


def test_supported_providers_constant_and_cohere_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _patch_cohere_client(monkeypatch)
    settings = Settings(
        _env_file=None,
        chat_provider="cohere",
        cohere_api_key=SecretStr("factory-cohere-key"),
    )

    provider = create_chat_provider(settings)

    assert SUPPORTED_CHAT_PROVIDERS == ("cohere", "gemini")
    assert isinstance(provider, ChatProvider)
    assert isinstance(provider, CohereChatProvider)
    assert recorded == [{"api_key": "factory-cohere-key", "timeout": 45.0}]


@pytest.mark.parametrize("raw_provider", [" COHERE ", "CoHeRe", "\tcohere\n"])
def test_provider_selection_normalizes_whitespace_and_case(
    monkeypatch: pytest.MonkeyPatch,
    raw_provider: str,
) -> None:
    recorded = _patch_cohere_client(monkeypatch)
    settings = Settings(
        _env_file=None,
        chat_provider=raw_provider,
        cohere_api_key=SecretStr("factory-cohere-key"),
    )

    provider = create_chat_provider(settings)

    assert isinstance(provider, CohereChatProvider)
    assert len(recorded) == 1


def test_uses_get_settings_when_no_settings_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _patch_cohere_client(monkeypatch)
    default_settings = Settings(
        _env_file=None,
        chat_provider="cohere",
        cohere_api_key=SecretStr("resolved-via-get-settings"),
        cohere_chat_model="command-a-03-2025",
    )
    called = 0

    def _fake_get_settings() -> Settings:
        nonlocal called
        called += 1
        return default_settings

    monkeypatch.setattr(generation_factory, "get_settings", _fake_get_settings)

    provider = create_chat_provider()

    assert called == 1
    assert isinstance(provider, CohereChatProvider)
    assert recorded == [{"api_key": "resolved-via-get-settings", "timeout": 45.0}]


@pytest.mark.parametrize("unsupported", ["openai", "bedrock", "OPENAI", " anthropic "])
def test_unsupported_provider_raises_chat_provider_error(
    monkeypatch: pytest.MonkeyPatch,
    unsupported: str,
) -> None:
    recorded = _patch_cohere_client(monkeypatch)
    secret_cohere = "cohere-secret-should-not-leak"
    secret_google = "google-secret-should-not-leak"
    secret_pinecone = "pinecone-secret-should-not-leak"
    settings = Settings(
        _env_file=None,
        chat_provider=unsupported,
        cohere_api_key=SecretStr(secret_cohere),
        google_api_key=SecretStr(secret_google),
        pinecone_api_key=SecretStr(secret_pinecone),
    )

    with pytest.raises(ChatProviderError) as exc_info:
        create_chat_provider(settings)

    msg = str(exc_info.value)
    assert unsupported.strip().lower() in msg
    assert "Unsupported chat provider" in msg
    assert "cohere" in msg
    assert secret_cohere not in msg
    assert secret_google not in msg
    assert secret_pinecone not in msg
    assert recorded == []


@pytest.mark.parametrize("bad_settings", ["cohere", 123, {}, object()])
def test_invalid_settings_argument_raises_chat_provider_error(
    bad_settings: object,
) -> None:
    with pytest.raises(ChatProviderError, match="Settings"):
        create_chat_provider(bad_settings)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_key", [None, SecretStr(""), SecretStr("   \n\t  ")])
def test_missing_or_blank_cohere_api_key_raises_chat_provider_error(
    monkeypatch: pytest.MonkeyPatch,
    bad_key: SecretStr | None,
) -> None:
    recorded = _patch_cohere_client(monkeypatch)
    settings = Settings(
        _env_file=None,
        chat_provider="cohere",
        cohere_api_key=bad_key,
    )

    with pytest.raises(ChatProviderError, match="COHERE_API_KEY"):
        create_chat_provider(settings)

    assert recorded == []


def test_propagates_cohere_configuration_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _patch_cohere_client(monkeypatch)
    settings = Settings(
        _env_file=None,
        chat_provider="cohere",
        cohere_api_key=SecretStr("custom-settings-key"),
        cohere_chat_model="command-r-plus",
        cohere_chat_timeout_seconds=18.5,
        cohere_chat_max_tokens=1024,
        cohere_chat_temperature=0.25,
    )

    provider = create_chat_provider(settings)

    assert isinstance(provider, CohereChatProvider)
    assert provider.model == "command-r-plus"
    assert provider.timeout_seconds == 18.5
    assert provider.max_tokens == 1024
    assert provider.temperature == 0.25
    assert recorded == [{"api_key": "custom-settings-key", "timeout": 18.5}]


@pytest.mark.parametrize("raw_provider", ["gemini", " GEMINI ", "\tGeMiNi\n"])
def test_gemini_selection_normalizes_whitespace_and_case(
    monkeypatch: pytest.MonkeyPatch,
    raw_provider: str,
) -> None:
    recorded = _patch_gemini_client(monkeypatch)
    settings = Settings(
        _env_file=None,
        chat_provider=raw_provider,
        google_api_key=SecretStr("factory-google-key"),
    )

    provider = create_chat_provider(settings)

    assert isinstance(provider, ChatProvider)
    assert isinstance(provider, GeminiChatProvider)
    assert recorded == [{"api_key": "factory-google-key", "timeout_ms": 45000}]


@pytest.mark.parametrize("bad_key", [None, SecretStr(""), SecretStr("   \n\t  ")])
def test_missing_or_blank_google_api_key_raises_chat_provider_error(
    monkeypatch: pytest.MonkeyPatch,
    bad_key: SecretStr | None,
) -> None:
    recorded = _patch_gemini_client(monkeypatch)
    settings = Settings(
        _env_file=None,
        chat_provider="gemini",
        google_api_key=bad_key,
    )

    with pytest.raises(ChatProviderError, match="GOOGLE_API_KEY"):
        create_chat_provider(settings)

    assert recorded == []


def test_propagates_gemini_configuration_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _patch_gemini_client(monkeypatch)
    settings = Settings(
        _env_file=None,
        chat_provider="gemini",
        google_api_key=SecretStr("custom-google-key"),
        gemini_chat_model="gemini-2.5-pro",
        gemini_chat_timeout_seconds=12.5,
        gemini_chat_max_tokens=1536,
        gemini_chat_temperature=0.35,
    )

    provider = create_chat_provider(settings)

    assert isinstance(provider, GeminiChatProvider)
    assert provider.model == "gemini-2.5-pro"
    assert provider.timeout_seconds == 12.5
    assert provider.max_tokens == 1536
    assert provider.temperature == 0.35
    assert recorded == [{"api_key": "custom-google-key", "timeout_ms": 12500}]
