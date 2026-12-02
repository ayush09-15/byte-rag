from __future__ import annotations

import json
from typing import Any

import cohere
from cohere.core.api_error import ApiError
from cohere.errors import InternalServerError, TooManyRequestsError
from cohere.types.assistant_message_response import AssistantMessageResponse
from cohere.types.assistant_message_response_content_item import (
    TextAssistantMessageResponseContentItem,
    ThinkingAssistantMessageResponseContentItem,
)
from cohere.types.chat_message_v2 import SystemChatMessageV2, UserChatMessageV2
from cohere.types.response_format_v2 import (
    JsonObjectResponseFormatV2,
    TextResponseFormatV2,
)
from cohere.v2.types.v2chat_response import V2ChatResponse
import httpx
from pydantic import SecretStr, ValidationError
import pytest

from app.core.config import Settings
from app.generation import (
    DEFAULT_COHERE_CHAT_MODEL,
    AnswerGenerator,
    AnswerStatus,
    ChatProvider,
    ChatProviderError,
    CohereChatProvider,
)
from app.generation.cohere_provider import (
    DEFAULT_COHERE_CHAT_MAX_TOKENS,
    DEFAULT_COHERE_CHAT_TEMPERATURE,
    DEFAULT_COHERE_CHAT_TIMEOUT_SECONDS,
)
from app.schemas.evidence import Evidence, SourceType


_UNSET = object()


class _FakeCohereChatClient:
    def __init__(
        self,
        *,
        response: object = _UNSET,
        exc: Exception | None = None,
    ) -> None:
        self._response = response
        self._exc = exc
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        if self._exc is not None:
            raise self._exc
        if self._response is not _UNSET:
            return self._response
        return _sdk_chat_response('{"status": "ok"}')


def _sdk_chat_response(
    text: str,
    *,
    finish_reason: str = "COMPLETE",
    thinking_text: str | None = None,
) -> V2ChatResponse:
    items: list[Any] = []
    if thinking_text is not None:
        items.append(ThinkingAssistantMessageResponseContentItem(thinking=thinking_text))
    items.append(TextAssistantMessageResponseContentItem(text=text))
    return V2ChatResponse(
        id="resp-test-1",
        finish_reason=finish_reason,
        message=AssistantMessageResponse(content=items),
    )


def test_default_configuration_and_explicit_client_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_init: list[dict[str, Any]] = []

    class _RecordingClientV2:
        def __init__(self, *, api_key: str, timeout: float | None = None) -> None:
            captured_init.append({"api_key": api_key, "timeout": timeout})

        def chat(self, **kwargs: Any) -> V2ChatResponse:
            return _sdk_chat_response('{"ok": true}')

    monkeypatch.setattr(cohere, "ClientV2", _RecordingClientV2)
    settings = Settings(_env_file=None, cohere_api_key=SecretStr("test-key-123"))

    assert settings.chat_provider == "cohere"
    assert settings.cohere_chat_model == DEFAULT_COHERE_CHAT_MODEL == "command-a-03-2025"
    assert settings.cohere_chat_timeout_seconds == DEFAULT_COHERE_CHAT_TIMEOUT_SECONDS == 45.0
    assert settings.cohere_chat_max_tokens == DEFAULT_COHERE_CHAT_MAX_TOKENS == 2048
    assert settings.cohere_chat_temperature == DEFAULT_COHERE_CHAT_TEMPERATURE == 0.0

    provider = CohereChatProvider(settings=settings)
    assert provider.model == "command-a-03-2025"
    assert provider.timeout_seconds == 45.0
    assert provider.max_tokens == 2048
    assert provider.temperature == 0.0
    assert captured_init == [{"api_key": "test-key-123", "timeout": 45.0}]
    assert captured_init[0]["timeout"] != 300


def test_missing_and_blank_api_key_rejected() -> None:
    missing = Settings(_env_file=None, cohere_api_key=None)
    with pytest.raises(ChatProviderError, match="COHERE_API_KEY is not configured"):
        CohereChatProvider(settings=missing)

    for blank in ("", "   ", "\n\t"):
        blank_settings = Settings(_env_file=None, cohere_api_key=SecretStr(blank))
        with pytest.raises(ChatProviderError, match="COHERE_API_KEY is empty"):
            CohereChatProvider(settings=blank_settings)


def test_injected_client_bypasses_api_key_and_validates_interface() -> None:
    fake = _FakeCohereChatClient(response=_sdk_chat_response("hello"))
    no_key_settings = Settings(_env_file=None, cohere_api_key=None)

    provider = CohereChatProvider(
        settings=no_key_settings,
        model="command-r-plus",
        temperature=0.2,
        max_tokens=512,
        timeout_seconds=12.5,
        client=fake,  # type: ignore[arg-type]
    )
    out = provider.generate_text(
        system_instruction="Be concise.",
        user_prompt="Ping",
        json_mode=False,
    )
    assert out == "hello"
    assert provider.model == "command-r-plus"
    assert provider.temperature == 0.2
    assert provider.max_tokens == 512
    assert provider.timeout_seconds == 12.5
    assert len(fake.calls) == 1
    assert fake.calls[0]["request_options"] == {
        "max_retries": 0,
        "timeout_in_seconds": 13,
    }

    with pytest.raises(ChatProviderError, match="chat\\(\\)"):
        CohereChatProvider(settings=no_key_settings, client=object())  # type: ignore[arg-type]


def test_message_construction_and_json_mode_enabled_disabled() -> None:
    fake = _FakeCohereChatClient(response=_sdk_chat_response('{"status": "ok"}'))
    settings = Settings(_env_file=None, cohere_api_key=None)
    provider = CohereChatProvider(settings=settings, client=fake)  # type: ignore[arg-type]

    # JSON mode enabled
    res_json = provider.generate_text(
        system_instruction="Return JSON only.",
        user_prompt="Investigate CR-208.",
        json_mode=True,
    )
    assert res_json == '{"status": "ok"}'

    json_call = fake.calls[0]
    assert json_call["model"] == DEFAULT_COHERE_CHAT_MODEL
    assert json_call["temperature"] == 0.0
    assert json_call["max_tokens"] == 2048
    assert json_call["request_options"] == {
        "max_retries": 0,
        "timeout_in_seconds": 45,
    }
    assert "documents" not in json_call
    assert "tools" not in json_call
    assert isinstance(json_call["response_format"], JsonObjectResponseFormatV2)
    assert json_call["response_format"].type == "json_object"
    assert json_call["messages"] == [
        SystemChatMessageV2(content="Return JSON only."),
        UserChatMessageV2(content="Investigate CR-208."),
    ]

    # JSON mode disabled
    provider.generate_text(
        system_instruction="Plain text response.",
        user_prompt="Explain.",
        json_mode=False,
    )
    text_call = fake.calls[1]
    assert isinstance(text_call["response_format"], TextResponseFormatV2)
    assert text_call["response_format"].type == "text"
    assert text_call["request_options"] == {
        "max_retries": 0,
        "timeout_in_seconds": 45,
    }
    assert "documents" not in text_call
    assert "tools" not in text_call


def test_mixed_thinking_and_text_content_ignores_thinking() -> None:
    response = V2ChatResponse(
        id="resp-thinking",
        finish_reason="COMPLETE",
        message=AssistantMessageResponse(
            content=[
                ThinkingAssistantMessageResponseContentItem(
                    thinking="Internal chain of thought with secret notes."
                ),
                TextAssistantMessageResponseContentItem(text='{"status": '),
                ThinkingAssistantMessageResponseContentItem(thinking="More internal steps."),
                TextAssistantMessageResponseContentItem(text='"answered"}'),
            ]
        ),
    )
    fake = _FakeCohereChatClient(response=response)
    provider = CohereChatProvider(
        settings=Settings(_env_file=None),
        client=fake,  # type: ignore[arg-type]
    )

    out = provider.generate_text(
        system_instruction="sys",
        user_prompt="usr",
        json_mode=True,
    )
    assert out == '{"status": "answered"}'
    assert "Internal chain of thought" not in out


def test_empty_missing_or_thinking_only_content_rejected() -> None:
    bad_responses = [
        None,
        V2ChatResponse(
            id="resp-none",
            finish_reason="COMPLETE",
            message=AssistantMessageResponse(content=None),
        ),
        V2ChatResponse(
            id="resp-empty",
            finish_reason="COMPLETE",
            message=AssistantMessageResponse(content=[]),
        ),
        V2ChatResponse(
            id="resp-thinking-only",
            finish_reason="COMPLETE",
            message=AssistantMessageResponse(
                content=[ThinkingAssistantMessageResponseContentItem(thinking="Only thinking")]
            ),
        ),
        _sdk_chat_response("   \n\t  "),
    ]
    settings = Settings(_env_file=None)
    for bad in bad_responses:
        fake = _FakeCohereChatClient(response=bad)
        provider = CohereChatProvider(settings=settings, client=fake)  # type: ignore[arg-type]
        with pytest.raises(ChatProviderError):
            provider.generate_text(system_instruction="sys", user_prompt="usr")


@pytest.mark.parametrize("finish_reason", ["MAX_TOKENS", "ERROR", "TIMEOUT", "TOOL_CALL"])
def test_disallowed_finish_reasons_raise_chat_provider_error(finish_reason: str) -> None:
    fake = _FakeCohereChatClient(
        response=_sdk_chat_response('{"partial":', finish_reason=finish_reason)
    )
    provider = CohereChatProvider(
        settings=Settings(_env_file=None),
        client=fake,  # type: ignore[arg-type]
    )
    with pytest.raises(ChatProviderError, match=finish_reason):
        provider.generate_text(system_instruction="sys", user_prompt="usr")


def test_api_errors_are_sanitized_without_exposing_secrets() -> None:
    secret = "cohere-live-secret-token-xyz"
    errors: list[Exception] = [
        TooManyRequestsError(body={"message": f"rate limited bearer {secret}"}, headers={"Authorization": secret}),
        InternalServerError(body=f"backend trace token={secret}"),
        ApiError(status_code=401, body={"error": f"bad key {secret}"}),
    ]
    settings = Settings(_env_file=None)
    for err in errors:
        fake = _FakeCohereChatClient(exc=err)
        provider = CohereChatProvider(settings=settings, client=fake)  # type: ignore[arg-type]
        with pytest.raises(ChatProviderError) as exc_info:
            provider.generate_text(system_instruction="sys", user_prompt="usr")
        assert len(fake.calls) == 1
        msg = str(exc_info.value)
        assert type(err).__name__ in msg
        assert secret not in msg
        assert exc_info.value.__cause__ is None


@pytest.mark.parametrize("status_code", [429, 503])
def test_sdk_client_makes_at_most_one_http_request_with_max_retries_zero(
    status_code: int,
) -> None:
    recorded_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        return httpx.Response(
            status_code=status_code,
            json={"message": f"simulated error {status_code}"},
        )

    sdk_client = cohere.ClientV2(
        api_key="test-key",
        timeout=20.0,
        httpx_client=httpx.Client(transport=httpx.MockTransport(_handler), timeout=20.0),
    )
    provider = CohereChatProvider(
        settings=Settings(_env_file=None),
        timeout_seconds=20.0,
        client=sdk_client,
    )

    with pytest.raises(ChatProviderError, match=f"status={status_code}"):
        provider.generate_text(system_instruction="Return JSON.", user_prompt="Ping")

    assert len(recorded_requests) == 1
    assert recorded_requests[0].extensions["timeout"] == {
        "connect": 20,
        "read": 20,
        "write": 20,
        "pool": 20,
    }


def test_network_and_unexpected_errors_are_sanitized() -> None:
    secret = "super-sensitive-header-value"
    errors: list[Exception] = [
        TimeoutError(f"timed out auth={secret}"),
        ConnectionError(f"socket reset header={secret}"),
        httpx.ConnectTimeout(f"connect timeout key={secret}"),
        RuntimeError(f"unexpected secret={secret}"),
    ]
    settings = Settings(_env_file=None)
    for err in errors:
        fake = _FakeCohereChatClient(exc=err)
        provider = CohereChatProvider(settings=settings, client=fake)  # type: ignore[arg-type]
        with pytest.raises(ChatProviderError) as exc_info:
            provider.generate_text(system_instruction="sys", user_prompt="usr")
        msg = str(exc_info.value)
        assert type(err).__name__ in msg
        assert secret not in msg
        assert exc_info.value.__cause__ is None


def test_invalid_configuration_and_prompt_inputs_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cohere_chat_model="   ")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chat_provider="")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cohere_chat_timeout_seconds=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cohere_chat_max_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cohere_chat_temperature=-0.1)

    settings = Settings(_env_file=None)
    fake = _FakeCohereChatClient()

    for kwargs in (
        {"model": "   "},
        {"temperature": -0.5},
        {"temperature": float("nan")},
        {"temperature": True},
        {"max_tokens": 0},
        {"max_tokens": False},
        {"timeout_seconds": 0.0},
        {"timeout_seconds": float("inf")},
    ):
        with pytest.raises(ChatProviderError):
            CohereChatProvider(settings=settings, client=fake, **kwargs)  # type: ignore[arg-type]

    provider = CohereChatProvider(settings=settings, client=fake)  # type: ignore[arg-type]
    with pytest.raises(ChatProviderError):
        provider.generate_text(system_instruction="  ", user_prompt="hello")
    with pytest.raises(ChatProviderError):
        provider.generate_text(system_instruction="sys", user_prompt="\n")
    with pytest.raises(ChatProviderError):
        provider.generate_text(system_instruction="sys", user_prompt="usr", json_mode="yes")  # type: ignore[arg-type]


def test_satisfies_chat_provider_protocol() -> None:
    provider = CohereChatProvider(
        settings=Settings(_env_file=None),
        client=_FakeCohereChatClient(),  # type: ignore[arg-type]
    )
    assert isinstance(provider, ChatProvider)


def test_end_to_end_answer_generator_with_mocked_cohere_response() -> None:
    evidences = [
        Evidence(
            evidence_id="log:cloud_acl_audit.json:7108",
            source_type=SourceType.LOG,
            source_file="logs/cloud_acl_audit.json",
            content="PUT_BUCKET_ACL on s3://mwi-staging-webrtc-sdk-01 changed ACL to public-read.",
            citation="[LOG: cloud_acl_audit.json:7108]",
        ),
        Evidence(
            evidence_id="doc:Cloud_Configuration_Standard.pdf:p1:c0",
            source_type=SourceType.DOCUMENT,
            source_file="docs/Cloud_Configuration_Standard.pdf",
            content="All S3 buckets must block public ACLs.",
            citation="[DOC: Cloud_Configuration_Standard.pdf#p1]",
        ),
    ]
    payload = {
        "status": "answered",
        "answer": (
            "s3://mwi-staging-webrtc-sdk-01 was set to public-read [LOG: cloud_acl_audit.json:7108], "
            "violating standard [DOC: Cloud_Configuration_Standard.pdf#p1]."
        ),
        "supported_facts": [
            {
                "statement": "Bucket ACL was set to public-read.",
                "citations": ["[LOG: cloud_acl_audit.json:7108]"],
            },
            {
                "statement": "Security policy prohibits public S3 ACLs.",
                "citations": ["[DOC: Cloud_Configuration_Standard.pdf#p1]"],
            },
        ],
        "inferences": [],
        "conflicts_or_gaps": [],
        "citations": ["[DOC: IgnoredUnused.pdf#p9]"],
    }
    fake_client = _FakeCohereChatClient(
        response=_sdk_chat_response(
            json.dumps(payload),
            thinking_text="Cross-checking log line 7108 with policy.",
        )
    )
    chat_provider = CohereChatProvider(
        settings=Settings(_env_file=None),
        client=fake_client,  # type: ignore[arg-type]
    )
    generator = AnswerGenerator(chat_provider)

    result = generator.generate(
        "Which S3 bucket was publicly exposed and violated policy?",
        evidences,
    )

    assert result.status == AnswerStatus.ANSWERED
    assert result.citations == [
        "[LOG: cloud_acl_audit.json:7108]",
        "[DOC: Cloud_Configuration_Standard.pdf#p1]",
    ]
    assert "[DOC: IgnoredUnused.pdf#p9]" not in result.citations
    assert len(result.supported_facts) == 2
    assert isinstance(fake_client.calls[0]["response_format"], JsonObjectResponseFormatV2)
