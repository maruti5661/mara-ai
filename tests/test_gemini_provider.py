import json

import httpx
import pytest

from mara_ai.core.config import Settings
from mara_ai.providers.gemini import (
    GeminiChatProvider,
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiResponseError,
)


def make_settings(api_key="test-key"):
    return Settings(
        _env_file=None,
        gemini_api_key=api_key,
        gemini_model="gemini-test-flash",
        ollama_timeout_seconds=8,
    )


@pytest.mark.anyio
async def test_chat_sends_gemini_contents_and_system_instruction():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.scheme == "https"
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.url.path.endswith("/models/gemini-test-flash:generateContent")
        assert request.headers["x-goog-api-key"] == "test-key"
        payload = json.loads(request.read())
        assert payload["contents"] == [
            {"role": "user", "parts": [{"text": "Question"}]},
            {"role": "model", "parts": [{"text": "Prior answer"}]},
        ]
        assert payload["systemInstruction"]["parts"][0]["text"] == (
            "Be concise.\n\nUse a friendly tone."
        )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "A Gemini "}, {"text": "answer."}]
                        }
                    }
                ]
            },
        )

    provider = GeminiChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(handler),
    )
    result = await provider.chat(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Prior answer"},
        ],
        system_prompt="Use a friendly tone.",
    )

    assert result.text == "A Gemini answer."
    assert result.model == "gemini-test-flash"


@pytest.mark.anyio
async def test_chat_strips_whitespace_and_quotes_from_api_key():
    settings = make_settings('  "test-key"  ')

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "test-key"
        assert request.url.path.endswith("/models/gemini-test-flash:generateContent")
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "OK"}]}}]},
        )

    provider = GeminiChatProvider(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    await provider.chat([{"role": "user", "content": "Hello"}])



@pytest.mark.anyio
async def test_stream_chat_yields_sse_text_chunks():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(
            "/models/gemini-test-flash:streamGenerateContent"
        )
        assert request.url.params["alt"] == "sse"
        assert request.headers["x-goog-api-key"] == "test-key"
        return httpx.Response(
            200,
            content=(
                b'data: {"candidates":[{"content":{"parts":[{"text":"Live"}]}}]}\n\n'
                b'data: {"candidates":[{"content":{"parts":[{"text":" answer"}]}}]}\n\n'
            ),
        )

    provider = GeminiChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(handler),
    )

    chunks = [
        chunk
        async for chunk in provider.stream_chat(
            [{"role": "user", "content": "Hello"}]
        )
    ]

    assert chunks == ["Live", " answer"]


@pytest.mark.anyio
async def test_missing_api_key_is_reported():
    provider = GeminiChatProvider(
        settings=make_settings(api_key=""),
        transport=httpx.MockTransport(
            lambda _: pytest.fail("A request should not be sent without a key")
        ),
    )

    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
        await provider.chat([{"role": "user", "content": "Hello"}])


@pytest.mark.anyio
async def test_rate_limit_has_a_specific_error():
    provider = GeminiChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                429,
                json={"error": {"message": "Quota exceeded for this project."}},
            )
        ),
    )

    with pytest.raises(
        GeminiRateLimitError,
        match="rate limit.*Quota exceeded for this project",
    ):
        await provider.chat([{"role": "user", "content": "Hello"}])


@pytest.mark.anyio
async def test_http_error_includes_gemini_error_message():
    provider = GeminiChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                400,
                json={"error": {"message": "Requested model is not supported."}},
            )
        ),
    )

    with pytest.raises(
        GeminiResponseError,
        match="Gemini returned HTTP 400.*Requested model is not supported",
    ):
        await provider.list_models()


@pytest.mark.anyio
async def test_list_models_only_returns_gemini_generation_models():
    provider = GeminiChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-fast",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/text-embedding",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                    ]
                },
            )
        ),
    )

    assert await provider.list_models() == ["gemini-fast"]


def test_settings_reads_unprefixed_gemini_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "environment-key")
    monkeypatch.setenv("MARA_GEMINI_MODEL", "gemini-configured")

    settings = Settings(_env_file=None)

    assert settings.gemini_api_key == "environment-key"
    assert settings.gemini_model == "gemini-configured"
