import httpx
import pytest

from mara_ai.core.config import Settings
from mara_ai.providers.ollama import (
    OllamaChatProvider,
    OllamaResponseError,
    OllamaUnavailableError,
)


def make_settings() -> Settings:
    return Settings(
        _env_file=None,
        ollama_base_url="http://ollama.test",
        ollama_model="llama3.2:latest",
        ollama_timeout_seconds=7,
    )


@pytest.mark.anyio
async def test_chat_posts_non_streaming_messages_and_returns_result():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url == "http://ollama.test/api/chat"
        assert request.read() == (
            b'{"model":"llama3.2:latest","messages":[{"role":"user",'
            b'"content":"Hello"}],"stream":false}'
        )
        return httpx.Response(
            200,
            json={
                "model": "llama3.2:latest",
                "message": {"role": "assistant", "content": "Hi there."},
            },
        )

    provider = OllamaChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(handler),
    )

    result = await provider.chat([{"role": "user", "content": "Hello"}])

    assert result.text == "Hi there."
    assert result.model == "llama3.2:latest"


@pytest.mark.anyio
async def test_chat_translates_timeout_to_provider_error():
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    provider = OllamaChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(OllamaUnavailableError, match="timed out"):
        await provider.chat([{"role": "user", "content": "Hello"}])


@pytest.mark.anyio
async def test_chat_translates_connection_error_to_provider_error():
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    provider = OllamaChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(OllamaUnavailableError, match="connect"):
        await provider.chat([{"role": "user", "content": "Hello"}])


@pytest.mark.anyio
async def test_chat_rejects_malformed_response():
    provider = OllamaChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"message": {}})
        ),
    )

    with pytest.raises(OllamaResponseError, match="message text"):
        await provider.chat([{"role": "user", "content": "Hello"}])


@pytest.mark.anyio
async def test_stream_chat_yields_chunks_from_ollama():
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        assert b'"stream":true' in body
        assert request.url == "http://ollama.test/api/chat"
        return httpx.Response(
            200,
            content=(
                b'{"message":{"content":"Hello"},"done":false}\n'
                b'{"message":{"content":" there"},"done":false}\n'
                b'{"message":{"content":""},"done":true}\n'
            ),
        )

    provider = OllamaChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(handler),
    )

    chunks = [
        chunk
        async for chunk in provider.stream_chat(
            [{"role": "user", "content": "Hello"}]
        )
    ]

    assert chunks == ["Hello", " there"]


@pytest.mark.anyio
async def test_stream_chat_translates_connection_errors():
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    provider = OllamaChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(OllamaUnavailableError, match="connect"):
        async for _ in provider.stream_chat([{"role": "user", "content": "Hello"}]):
            pass


@pytest.mark.anyio
async def test_stream_chat_rejects_unterminated_stream():
    provider = OllamaChatProvider(
        settings=make_settings(),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                content=b'{"message":{"content":"partial"},"done":false}\n',
            )
        ),
    )

    with pytest.raises(OllamaResponseError, match="before completion"):
        async for _ in provider.stream_chat([{"role": "user", "content": "Hello"}]):
            pass
