import json
from typing import AsyncIterator, Sequence
from urllib.parse import quote

import httpx

from mara_ai.core.config import Settings, get_settings
from mara_ai.providers.ollama import ChatMessage, ChatResult

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProviderError(Exception):
    """Base error for Gemini API failures."""


class GeminiConfigurationError(GeminiProviderError):
    """Gemini credentials or model configuration are invalid."""


class GeminiUnavailableError(GeminiProviderError):
    """The Gemini service could not be reached."""


class GeminiRateLimitError(GeminiProviderError):
    """The Gemini API rate limit was reached."""


class GeminiResponseError(GeminiProviderError):
    """Gemini returned an unsuccessful or malformed response."""


class GeminiChatProvider:
    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        model: str | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._transport = transport
        self.model = model or self._settings.gemini_model

    def _api_key(self) -> str:
        api_key = self._settings.gemini_api_key.strip().strip("\"'").strip()
        if not api_key:
            raise GeminiConfigurationError(
                "Gemini is selected, but GEMINI_API_KEY is not configured."
            )
        return api_key

    def validate_configuration(self) -> None:
        self._api_key()

    def _url(self, action: str) -> str:
        return (
            f"{GEMINI_API_BASE}/models/{quote(self.model, safe='')}:"
            f"{action}"
        )

    @staticmethod
    def _request_body(
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
    ) -> dict[str, object]:
        system_texts = [
            item["content"] for item in messages if item["role"] == "system"
        ]
        if system_prompt:
            system_texts.append(system_prompt)

        contents = [
            {
                "role": "model" if item["role"] == "assistant" else "user",
                "parts": [{"text": item["content"]}],
            }
            for item in messages
            if item["role"] != "system"
        ]
        body: dict[str, object] = {"contents": contents}
        if system_texts:
            body["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_texts)}]
            }
        return body

    @staticmethod
    def _extract_text(payload: object) -> str:
        if not isinstance(payload, dict):
            raise GeminiResponseError("Gemini returned an invalid response.")
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise GeminiResponseError("Gemini returned no response candidates.")
        candidate = candidates[0]
        if not isinstance(candidate, dict):
            raise GeminiResponseError("Gemini returned an invalid candidate.")
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            raise GeminiResponseError("Gemini response did not contain text.")
        text_parts = [
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if not text_parts:
            raise GeminiResponseError("Gemini response did not contain text.")
        return "".join(text_parts)

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = GeminiChatProvider._error_message(response)
            if response.status_code == 429:
                raise GeminiRateLimitError(
                    f"Gemini rate limit reached. {detail or 'Try again shortly.'}"
                ) from exc
            if response.status_code in {401, 403}:
                raise GeminiConfigurationError(
                    "Gemini rejected the API key. "
                    f"{detail or 'Check GEMINI_API_KEY.'}"
                ) from exc
            if response.status_code >= 500:
                raise GeminiUnavailableError(
                    "Gemini is temporarily unavailable "
                    f"(HTTP {response.status_code}). {detail}"
                ) from exc
            raise GeminiResponseError(
                f"Gemini returned HTTP {response.status_code}."
                f"{f' {detail}' if detail else ''}"
            ) from exc

    @staticmethod
    def _error_message(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return ""
        if not isinstance(payload, dict):
            return ""
        error = payload.get("error")
        if not isinstance(error, dict):
            return ""
        message = error.get("message")
        return message.strip() if isinstance(message, str) else ""

    @staticmethod
    def _raise_for_network_error(exc: httpx.HTTPError) -> None:
        if isinstance(exc, httpx.TimeoutException):
            raise GeminiUnavailableError("Gemini request timed out.") from exc
        if isinstance(exc, (httpx.ConnectError, httpx.NetworkError)):
            raise GeminiUnavailableError("Could not connect to Gemini.") from exc
        raise GeminiUnavailableError("The Gemini request failed.") from exc

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
    ) -> ChatResult:
        api_key = self._api_key()
        try:
            async with httpx.AsyncClient(
                timeout=self._settings.ollama_timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await client.post(
                    self._url("generateContent"),
                    headers={"x-goog-api-key": api_key},
                    json=self._request_body(messages, system_prompt),
                )
            self._raise_for_status(response)
            payload = response.json()
        except GeminiProviderError:
            raise
        except httpx.HTTPError as exc:
            self._raise_for_network_error(exc)
        except ValueError as exc:
            raise GeminiResponseError("Gemini returned invalid JSON.") from exc

        return ChatResult(text=self._extract_text(payload), model=self.model)

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
    ) -> AsyncIterator[str]:
        api_key = self._api_key()
        emitted_text = False
        try:
            async with httpx.AsyncClient(
                timeout=self._settings.ollama_timeout_seconds,
                transport=self._transport,
            ) as client:
                async with client.stream(
                    "POST",
                    self._url("streamGenerateContent"),
                    params={"alt": "sse"},
                    headers={"x-goog-api-key": api_key},
                    json=self._request_body(messages, system_prompt),
                ) as response:
                    if response.is_error:
                        await response.aread()
                    self._raise_for_status(response)
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data:
                            continue
                        try:
                            payload = json.loads(data)
                        except json.JSONDecodeError as exc:
                            raise GeminiResponseError(
                                "Gemini returned invalid streaming JSON."
                            ) from exc
                        if isinstance(payload, dict) and payload.get("error"):
                            error = payload["error"]
                            detail = (
                                error.get("message", "Gemini streaming failed.")
                                if isinstance(error, dict)
                                else str(error)
                            )
                            raise GeminiResponseError(detail)
                        text = self._extract_stream_text(payload)
                        if text:
                            emitted_text = True
                            yield text
        except GeminiProviderError:
            raise
        except httpx.HTTPError as exc:
            self._raise_for_network_error(exc)

        if not emitted_text:
            raise GeminiResponseError("Gemini stream did not contain generated text.")

    async def list_models(self) -> list[str]:
        api_key = self._api_key()
        try:
            async with httpx.AsyncClient(
                timeout=self._settings.ollama_timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await client.get(
                    f"{GEMINI_API_BASE}/models",
                    headers={"x-goog-api-key": api_key},
                )
            self._raise_for_status(response)
            payload = response.json()
        except GeminiProviderError:
            raise
        except httpx.HTTPError as exc:
            self._raise_for_network_error(exc)
        except ValueError as exc:
            raise GeminiResponseError("Gemini returned invalid model data.") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            raise GeminiResponseError("Gemini returned an invalid model list.")
        model_names: set[str] = set()
        for item in payload["models"]:
            if not isinstance(item, dict):
                continue
            supported_methods = item.get("supportedGenerationMethods", [])
            name = item.get("name")
            if (
                isinstance(name, str)
                and isinstance(supported_methods, list)
                and "generateContent" in supported_methods
            ):
                model_name = name.removeprefix("models/")
                if model_name.startswith("gemini-"):
                    model_names.add(model_name)
        return sorted(model_names)

    @staticmethod
    def _extract_stream_text(payload: object) -> str:
        if not isinstance(payload, dict):
            raise GeminiResponseError("Gemini returned an invalid streaming response.")
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return ""
        candidate = candidates[0]
        content = candidate.get("content") if isinstance(candidate, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            return ""
        return "".join(
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
