from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from google import genai
from google.genai import errors, types
import httpx
from pydantic import SecretStr, ValidationError
import pytest

from app.core.config import Settings
from app.generation import (
    DEFAULT_GEMINI_CHAT_MODEL,
    AnswerGenerator,
    AnswerStatus,
    ChatProvider,
    ChatProviderError,
    GeminiChatProvider,
)
from app.generation.gemini_provider import (
    DEFAULT_GEMINI_CHAT_MAX_TOKENS,
    DEFAULT_GEMINI_CHAT_TEMPERATURE,
    DEFAULT_GEMINI_CHAT_TIMEOUT_SECONDS,
)
from app.schemas.evidence import Evidence, SourceType

_UNSET = object()


class _FakeModels:
    def __init__(self, *, response: object = _UNSET, exc: Exception | None = None) -> None:
        self._response = response
        self._exc = exc
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        if self._exc is not None:
            raise self._exc
        if self._response is not _UNSET:
            return self._response
        return _fake_response('{"status": "ok"}')


class _FakeGeminiClient:
    def __init__(self, *, response: object = _UNSET, exc: Exception | None = None) -> None:
        self.models = _FakeModels(response=response, exc=exc)


def _fake_response(text: object, *, finish_reason: object = "STOP") -> object:
    candidates = [SimpleNamespace(finish_reason=finish_reason)] if finish_reason is not None else []
    return SimpleNamespace(text=text, candidates=candidates)


def test_defaults_and_protocol_conformance() -> None:
    provider = GeminiChatProvider(
        settings=Settings(_env_file=None),
        client=_FakeGeminiClient(),  # type: ignore[arg-type]
    )

    assert isinstance(provider, ChatProvider)
    assert provider.model == DEFAULT_GEMINI_CHAT_MODEL == "gemini-3.5-flash-lite"
    assert provider.timeout_seconds == DEFAULT_GEMINI_CHAT_TIMEOUT_SECONDS == 45.0
    assert provider.max_tokens == DEFAULT_GEMINI_CHAT_MAX_TOKENS == 2048
    assert provider.temperature == DEFAULT_GEMINI_CHAT_TEMPERATURE == 0.0


def test_generate_text_json_and_plain_text_modes() -> None:
    fake_client = _FakeGeminiClient(response=_fake_response("  {\"ok\": true}  "))
    provider = GeminiChatProvider(
        settings=Settings(
            _env_file=None,
            gemini_chat_model="gemini-2.5-pro",
            gemini_chat_max_tokens=1024,
            gemini_chat_temperature=0.2,
        ),
        client=fake_client,  # type: ignore[arg-type]
    )

    json_result = provider.generate_text(
        system_instruction="  Return JSON only.  ",
        user_prompt="  Summarize evidence.  ",
        json_mode=True,
    )
    assert json_result == '{"ok": true}'

    fake_client_plain = _FakeGeminiClient(response=_fake_response("  Plain summary  "))
    plain_provider = GeminiChatProvider(
        settings=Settings(_env_file=None),
        client=fake_client_plain,  # type: ignore[arg-type]
    )
    plain_result = plain_provider.generate_text(
        system_instruction="Plain system",
        user_prompt="Plain prompt",
        json_mode=False,
    )
    assert plain_result == "Plain summary"

    json_call = fake_client.models.calls[0]
    assert json_call["model"] == "gemini-2.5-pro"
    assert json_call["contents"] == "Summarize evidence."
    assert isinstance(json_call["config"], types.GenerateContentConfig)
    assert json_call["config"].system_instruction == "Return JSON only."
    assert json_call["config"].temperature == 0.2
    assert json_call["config"].max_output_tokens == 1024
    assert json_call["config"].response_mime_type == "application/json"

    plain_call = fake_client_plain.models.calls[0]
    assert plain_call["config"].response_mime_type == "text/plain"


def test_client_construction_converts_timeout_to_milliseconds_and_requires_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[dict[str, Any]] = []

    class _RecordingClient:
        def __init__(self, *, api_key: str, http_options: types.HttpOptions | None = None) -> None:
            recorded.append({"api_key": api_key, "http_options": http_options})
            self.models = _FakeModels()

    monkeypatch.setattr(genai, "Client", _RecordingClient)

    provider = GeminiChatProvider(
        settings=Settings(
            _env_file=None,
            google_api_key=SecretStr("  test-google-key  "),
            gemini_chat_timeout_seconds=12.3451,
        )
    )

    assert isinstance(provider, GeminiChatProvider)
    assert len(recorded) == 1
    assert recorded[0]["api_key"] == "test-google-key"
    assert isinstance(recorded[0]["http_options"], types.HttpOptions)
    assert recorded[0]["http_options"].timeout == 12346

    for bad_key in (None, SecretStr(""), SecretStr("   \n  ")):
        with pytest.raises(ChatProviderError, match="GOOGLE_API_KEY"):
            GeminiChatProvider(settings=Settings(_env_file=None, google_api_key=bad_key))

    with pytest.raises(ChatProviderError, match="generate_content"):
        GeminiChatProvider(settings=Settings(_env_file=None), client=object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("exc", "expected_fragment"),
    [
        (
            errors.ClientError(
                429,
                {"error": {"message": "Quota exceeded for secret-token-123"}},
            ),
            "ClientError, status=429",
        ),
        (
            errors.ServerError(
                503,
                {"error": {"message": "Backend unavailable for secret-token-123"}},
            ),
            "ServerError, status=503",
        ),
        (TimeoutError("timed out secret-token-123"), "Transient network error"),
        (ConnectionError("conn reset secret-token-123"), "Transient network error"),
        (httpx.ReadTimeout("read timeout secret-token-123"), "Transient network error"),
        (RuntimeError("boom secret-token-123"), "Unexpected error"),
    ],
)
def test_api_and_network_errors_are_sanitized(
    exc: Exception,
    expected_fragment: str,
) -> None:
    provider = GeminiChatProvider(
        settings=Settings(_env_file=None),
        client=_FakeGeminiClient(exc=exc),  # type: ignore[arg-type]
    )

    with pytest.raises(ChatProviderError) as exc_info:
        provider.generate_text(system_instruction="sys", user_prompt="usr")

    message = str(exc_info.value)
    assert expected_fragment in message
    assert "secret-token-123" not in message


@pytest.mark.parametrize(
    "bad_reason",
    [
        "MAX_TOKENS",
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        SimpleNamespace(name="SAFETY"),
        "FinishReason.MAX_TOKENS",
    ],
)
def test_disallowed_finish_reasons_raise_chat_provider_error(bad_reason: object) -> None:
    provider = GeminiChatProvider(
        settings=Settings(_env_file=None),
        client=_FakeGeminiClient(
            response=_fake_response('{"status": "answered"}', finish_reason=bad_reason)
        ),  # type: ignore[arg-type]
    )

    with pytest.raises(ChatProviderError, match="finish_reason="):
        provider.generate_text(system_instruction="sys", user_prompt="usr")


@pytest.mark.parametrize(
    "bad_response",
    [
        None,
        _fake_response(None),
        _fake_response(""),
        _fake_response("   \n\t  "),
        _fake_response(123),
    ],
)
def test_empty_or_non_text_responses_raise_chat_provider_error(bad_response: object) -> None:
    provider = GeminiChatProvider(
        settings=Settings(_env_file=None),
        client=_FakeGeminiClient(response=bad_response),  # type: ignore[arg-type]
    )

    with pytest.raises(ChatProviderError):
        provider.generate_text(system_instruction="sys", user_prompt="usr")


def test_validation_guards_on_settings_init_and_generate_text() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_chat_model="   ")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_chat_timeout_seconds=0.0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_chat_max_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_chat_temperature=-0.1)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_max_evidences_in_prompt=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_max_evidences_in_prompt=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cohere_max_evidences_in_prompt=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cohere_max_evidences_in_prompt=False)  # type: ignore[arg-type]

    assert Settings(_env_file=None, chat_provider="cohere").max_evidences_in_prompt == 30
    assert Settings(_env_file=None, chat_provider=" GEMINI ").max_evidences_in_prompt == 160
    assert (
        Settings(
            _env_file=None,
            chat_provider="gemini",
            gemini_max_evidences_in_prompt=95,
        ).max_evidences_in_prompt
        == 95
    )

    settings = Settings(_env_file=None)
    fake = _FakeGeminiClient()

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
            GeminiChatProvider(settings=settings, client=fake, **kwargs)  # type: ignore[arg-type]

    provider = GeminiChatProvider(settings=settings, client=fake)  # type: ignore[arg-type]
    with pytest.raises(ChatProviderError):
        provider.generate_text(system_instruction="  ", user_prompt="hello")
    with pytest.raises(ChatProviderError):
        provider.generate_text(system_instruction="sys", user_prompt="\n")
    with pytest.raises(ChatProviderError):
        provider.generate_text(
            system_instruction="sys",
            user_prompt="usr",
            json_mode="yes",  # type: ignore[arg-type]
        )


def test_end_to_end_answer_generator_with_mocked_gemini_response() -> None:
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
    fake_client = _FakeGeminiClient(response=_fake_response(json.dumps(payload)))
    chat_provider = GeminiChatProvider(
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
    assert fake_client.models.calls[0]["config"].response_mime_type == "application/json"
