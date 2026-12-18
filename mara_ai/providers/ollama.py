import json
from dataclasses import dataclass
from typing import AsyncIterator, Sequence, TypedDict

import httpx

from mara_ai.core.config import Settings, get_settings


class ChatMessage(TypedDict):
    role: str
    content: str


@dataclass(frozen=True)
class ChatResult:
    text: str
    model: str


class OllamaProviderError(Exception):
    """Base error for failures communicating with Ollama."""


class OllamaUnavailableError(OllamaProviderError):
    """Ollama could not be reached or did not respond in time."""


class OllamaResponseError(OllamaProviderError):
    """Ollama returned an unsuccessful or malformed response."""


class OllamaChatProvider:
    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        model: str | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._transport = transport
        self._model = model or self._settings.ollama_model

    async def chat(self, messages: Sequence[ChatMessage]) -> ChatResult:
        url = f"{self._settings.ollama_base_url.rstrip('/')}/api/chat"
        request_body = {
            "model": self._model,
            "messages": list(messages),
            "stream": False,
        }

        try:
            async with httpx.AsyncClient(
                timeout=self._settings.ollama_timeout_seconds,
                follow_redirects=False,
                transport=self._transport,
            ) as client:
                response = await client.post(url, json=request_body)
                response.raise_for_status()
                payload = response.json()
        except httpx.TimeoutException as exc:
            raise OllamaUnavailableError("Ollama request timed out.") from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise OllamaUnavailableError("Could not connect to Ollama.") from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaResponseError(
                f"Ollama returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError("The Ollama request failed.") from exc
        except ValueError as exc:
            raise OllamaResponseError("Ollama returned invalid JSON.") from exc

        if not isinstance(payload, dict):
            raise OllamaResponseError("Ollama returned an invalid response.")

        message = payload.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise OllamaResponseError("Ollama response did not contain message text.")

        model = payload.get("model", self._model)
        if not isinstance(model, str):
            raise OllamaResponseError("Ollama response contained an invalid model name.")

        return ChatResult(text=message["content"], model=model)

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
    ) -> AsyncIterator[str]:
        url = f"{self._settings.ollama_base_url.rstrip('/')}/api/chat"
        request_body = {
            "model": self._model,
            "messages": list(messages),
            "stream": True,
        }
        saw_done = False

        try:
            async with httpx.AsyncClient(
                timeout=self._settings.ollama_timeout_seconds,
                follow_redirects=False,
                transport=self._transport,
            ) as client:
                async with client.stream("POST", url, json=request_body) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise OllamaResponseError(
                                "Ollama returned invalid streaming JSON."
                            ) from exc

                        if not isinstance(payload, dict):
                            raise OllamaResponseError(
                                "Ollama returned an invalid streaming response."
                            )
                        if payload.get("error"):
                            raise OllamaResponseError(str(payload["error"]))

                        message = payload.get("message", {})
                        if not isinstance(message, dict):
                            raise OllamaResponseError(
                                "Ollama streaming response contained an invalid message."
                            )
                        content = message.get("content", "")
                        if not isinstance(content, str):
                            raise OllamaResponseError(
                                "Ollama streaming response contained invalid content."
                            )
                        if content:
                            yield content

                        if payload.get("done") is True:
                            saw_done = True
                            break
        except httpx.TimeoutException as exc:
            raise OllamaUnavailableError("Ollama request timed out.") from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise OllamaUnavailableError("Could not connect to Ollama.") from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaResponseError(
                f"Ollama returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError("The Ollama stream failed.") from exc

        if not saw_done:
            raise OllamaResponseError("Ollama stream ended before completion.")
