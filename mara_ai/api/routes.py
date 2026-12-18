import json
import re
from typing import AsyncIterator, Literal, Sequence

import httpx
from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from mara_ai.core.conversation import (
    ChatProvider,
    ConversationEngine,
    ConversationMessage,
    ConversationNotFoundError,
    ConversationSummary,
    DocumentCitation,
)
from mara_ai.core.config import get_settings
from mara_ai.core.documents import (
    DocumentExtractionError,
    DocumentProcessor,
    DocumentTooLargeError,
    PdfSupportUnavailableError,
    UnsupportedDocumentError,
)
from mara_ai.providers.ollama import (
    OllamaChatProvider,
    OllamaProviderError,
    OllamaUnavailableError,
)
from mara_ai.providers.gemini import (
    GeminiChatProvider,
    GeminiConfigurationError,
    GeminiProviderError,
    GeminiRateLimitError,
    GeminiUnavailableError,
)
from mara_ai.providers.ollama import ChatMessage, ChatResult
from jarvis_client import try_local_command
from mara_commands import match_navigation_view

router = APIRouter()
conversation_engine: ConversationEngine | None = None


def initialize_conversation_engine() -> None:
    global conversation_engine
    if conversation_engine is None:
        conversation_engine = ConversationEngine(OllamaChatProvider())


def get_conversation_engine() -> ConversationEngine:
    initialize_conversation_engine()
    if conversation_engine is None:
        raise RuntimeError("Conversation engine failed to initialize.")
    return conversation_engine


def get_model_provider(model: str) -> ChatProvider | None:
    settings = get_settings()
    if model.startswith("gemini-"):
        gemini = GeminiChatProvider(settings=settings, model=model)
        gemini.validate_configuration()
        return GeminiOllamaFallbackProvider(
            gemini,
            OllamaChatProvider(settings=settings),
            settings.ollama_model,
        )
    if model == settings.ollama_model:
        return None
    return OllamaChatProvider(settings=settings, model=model)


class GeminiOllamaFallbackProvider:
    def __init__(
        self,
        gemini: ChatProvider,
        ollama: ChatProvider,
        ollama_model: str,
    ) -> None:
        self._gemini = gemini
        self._ollama = ollama
        self._ollama_model = ollama_model
        self.last_model = getattr(gemini, "model", "gemini")

    async def chat(self, messages: Sequence[ChatMessage]) -> ChatResult:
        try:
            result = await self._gemini.chat(messages)
            self.last_model = result.model
            return result
        except GeminiUnavailableError:
            result = await self._ollama.chat(messages)
            self.last_model = result.model or self._ollama_model
            return result

    async def stream_chat(
        self, messages: Sequence[ChatMessage]
    ) -> AsyncIterator[str]:
        emitted_token = False
        try:
            async for token in self._gemini.stream_chat(messages):
                emitted_token = True
                yield token
            self.last_model = getattr(self._gemini, "model", self.last_model)
        except GeminiUnavailableError:
            if emitted_token:
                raise
            async for token in self._ollama.stream_chat(messages):
                yield token
            self.last_model = self._ollama_model


def select_chat_provider(
    request: "ChatRequest",
) -> tuple[str, ChatProvider | None]:
    settings = get_settings()
    if request.model:
        return request.model, get_model_provider(request.model)
    if settings.gemini_api_key.strip():
        return settings.gemini_model, get_model_provider(settings.gemini_model)
    return settings.ollama_model, None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: str | None = None
    system_prompt: str | None = None
    model: str | None = None
    enable_local_commands: bool = True

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message must not be blank.")
        return value


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    response: str
    model: str
    sources: list[DocumentCitation]
    mode: Literal["local_command", "rag", "llm"]
    action: dict[str, str] | None = None


class TTSRequest(BaseModel):
    text: str
    voice: Literal["aarohi", "manohar"] = "aarohi"


class RenameConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class ConversationHistory(BaseModel):
    conversation_id: str
    messages: list[ConversationMessage]


@router.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "MARA AI"}


@router.get("/api/v1/system/telemetry")
def system_telemetry() -> dict[str, object]:
    try:
        import psutil
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="System telemetry requires the psutil package.",
        ) from exc

    try:
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"System telemetry is unavailable: {exc}",
        ) from exc

    try:
        battery_info = psutil.sensors_battery()
        battery = (
            {
                "percent": battery_info.percent,
                "power_plugged": battery_info.power_plugged,
            }
            if battery_info is not None
            else None
        )
    except Exception:
        battery = None

    return {
        "cpu_percent": cpu_percent,
        "ram_percent": memory.percent,
        "ram_used_gb": round(memory.used / (1024**3), 2),
        "ram_total_gb": round(memory.total / (1024**3), 2),
        "battery": battery,
    }


@router.get("/api/v1/info")
async def app_info() -> dict[str, str | int | float]:
    settings = get_settings()
    return {
        "name": settings.app_name,
        "environment": settings.environment,
        "llm_provider": settings.llm_provider,
        "ollama_model": settings.ollama_model,
        "max_upload_mb": settings.max_upload_mb,
    }


@router.get("/api/v1/providers/ollama/status")
async def ollama_status() -> dict[str, object]:
    settings = get_settings()
    try:
        async with httpx.AsyncClient(
            timeout=settings.ollama_timeout_seconds,
            follow_redirects=False,
        ) as client:
            response = await client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return {
            "status": "unavailable",
            "base_url": settings.ollama_base_url,
            "model": settings.ollama_model,
            "error": str(exc),
        }

    model_names = {
        model.get("name")
        for model in payload.get("models", [])
        if isinstance(model, dict) and model.get("name")
    }
    model_ready = settings.ollama_model in model_names

    return {
        "status": "ready" if model_ready else "connected_model_missing",
        "base_url": settings.ollama_base_url,
        "model": settings.ollama_model,
        "available_models": sorted(model_names),
    }


async def try_local_command_for_request(request: "ChatRequest") -> str | None:
    if not request.enable_local_commands:
        return None
    return await run_in_threadpool(try_local_command, request.message)


@router.post("/api/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    local_reply = await try_local_command_for_request(request)
    if local_reply is not None:
        conversation_id = await get_conversation_engine().record_local_command(
            request.message,
            local_reply,
            request.conversation_id,
        )
        return ChatResponse(
            conversation_id=conversation_id,
            reply=local_reply,
            response=local_reply,
            model="local",
            sources=[],
            mode="local_command",
            action=(
                {"view": view}
                if (view := match_navigation_view(request.message))
                else None
            ),
        )

    try:
        selected_model, provider = select_chat_provider(request)
        conversation_id, reply, model, sources = (
            await get_conversation_engine().send_message_with_sources(
                message=request.message,
                conversation_id=request.conversation_id,
                system_prompt=request.system_prompt,
                provider=provider,
            )
        )
    except OllamaUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except OllamaProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except GeminiConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except GeminiRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except GeminiUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except GeminiProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return ChatResponse(
        conversation_id=conversation_id,
        reply=reply,
        response=reply,
        model=model,
        sources=sources,
        mode="rag" if sources else "llm",
    )


@router.post("/api/v1/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    engine = get_conversation_engine()
    try:
        local_reply = await try_local_command_for_request(request)
        if local_reply is not None:
            conversation_id = await engine.record_local_command(
                request.message,
                local_reply,
                request.conversation_id,
            )
            async def local_events():
                view = match_navigation_view(request.message)
                for payload in (
                    {"type": "conversation_id", "conversation_id": conversation_id},
                    {"type": "token", "token": local_reply},
                    {"type": "sources", "sources": []},
                    {
                        "type": "done",
                        "model": "local",
                        "mode": "local_command",
                        "action": {"view": view} if view else None,
                    },
                ):
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            return StreamingResponse(
                local_events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        selected_model, provider = select_chat_provider(request)
    except GeminiConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    async def events():
        try:
            async for event_type, value in engine.stream_message(
                message=request.message,
                conversation_id=request.conversation_id,
                system_prompt=request.system_prompt,
                provider=provider,
            ):
                if event_type == "conversation_id":
                    payload = {"type": event_type, "conversation_id": value}
                elif event_type == "token":
                    payload = {"type": event_type, "token": value}
                elif event_type == "sources":
                    payload = {"type": event_type, "sources": value}
                else:
                    actual_model = getattr(provider, "last_model", selected_model)
                    payload = {
                        "type": "done",
                        "model": actual_model,
                        "mode": value,
                    }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except OllamaProviderError as exc:
            payload = {"type": "error", "detail": str(exc)}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except GeminiProviderError as exc:
            payload = {"type": "error", "detail": str(exc)}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def synthesize_tts(text: str, voice: str) -> bytes:
    import edge_tts

    if re.search(r"[\u0900-\u097f]", text):
        voice_id = (
            "mr-IN-ManoharNeural" if voice == "manohar" else "mr-IN-AarohiNeural"
        )
    else:
        voice_id = "en-IN-NeerjaNeural"

    audio = bytearray()
    async for chunk in edge_tts.Communicate(text, voice_id).stream():
        if chunk.get("type") == "audio":
            audio.extend(chunk.get("data", b""))
    if not audio:
        raise RuntimeError("The speech service returned no audio.")
    return bytes(audio)


@router.post("/api/v1/tts", response_class=Response)
async def text_to_speech(request: TTSRequest) -> Response:
    if not request.text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text to speak must not be empty.",
        )
    try:
        audio = await synthesize_tts(request.text, request.voice)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Text-to-speech service is unavailable.",
        ) from exc
    return Response(
        content=audio,
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/api/v1/models")
async def list_models() -> dict[str, object]:
    settings = get_settings()
    models = [{"id": settings.ollama_model, "provider": "ollama"}]
    if settings.gemini_api_key.strip():
        try:
            gemini_models = await GeminiChatProvider(settings=settings).list_models()
        except GeminiConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except GeminiRateLimitError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
            ) from exc
        except GeminiUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except GeminiProviderError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        if settings.gemini_model not in gemini_models:
            gemini_models.insert(0, settings.gemini_model)
        models.extend({"id": model, "provider": "gemini"} for model in gemini_models)
    default_model = (
        settings.gemini_model
        if settings.gemini_api_key.strip()
        else settings.ollama_model
    )
    return {"models": models, "default_model": default_model}


@router.post("/api/v1/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    conversation_id: str | None = Form(default=None),
) -> dict[str, str | int | bool]:
    settings = get_settings()
    content = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    try:
        document = DocumentProcessor(settings).process(file.filename or "", content)
    except DocumentTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except UnsupportedDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except PdfSupportUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=str(exc),
        ) from exc
    except DocumentExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    conversation_id, duplicate = await get_conversation_engine().attach_document(
        filename=document.filename,
        text=document.text,
        size_bytes=document.size_bytes,
        sha256=document.sha256,
        conversation_id=conversation_id,
    )
    if duplicate:
        document.saved_path.unlink(missing_ok=True)
    return {
        "conversation_id": conversation_id,
        "filename": document.filename,
        "size_bytes": document.size_bytes,
        "sha256": document.sha256,
        "duplicate": duplicate,
        "characters": len(document.text),
    }


@router.get(
    "/api/v1/conversations",
    response_model=list[ConversationSummary],
)
async def search_conversations(
    q: str | None = Query(default=None, max_length=200),
) -> list[ConversationSummary]:
    return await get_conversation_engine().list_conversations(q)


@router.get(
    "/api/v1/conversations/{conversation_id}/export",
    response_class=Response,
)
async def export_conversation(
    conversation_id: str,
    format: Literal["md"] = Query(default="md"),
) -> Response:
    engine = get_conversation_engine()
    try:
        summary = await engine.get_conversation_summary(conversation_id)
        messages = await engine.get_history(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        ) from exc

    title = " ".join(summary.title.splitlines()).strip() or "Conversation"
    lines = [
        f"# {title}",
        "",
        f"- Created: {summary.created_at.isoformat()}",
        f"- Updated: {summary.updated_at.isoformat()}",
        "",
    ]
    for message in messages:
        if message.role not in ("user", "assistant"):
            continue
        lines.extend(
            [
                f"## {message.role.title()} — {message.timestamp.isoformat()}",
                "",
                message.content.rstrip(),
                "",
            ]
        )
        if message.role == "assistant" and message.sources:
            lines.append("Sources:")
            for source in message.sources:
                page_label = f"p. {source.page}" if source.page is not None else "page n/a"
                lines.append(
                    f"- {source.filename} ({page_label}, Chunk {source.chunk_index})"
                )
            lines.append("")

    safe_title = re.sub(r"[^A-Za-z0-9._-]+", "-", title).strip("-.")[:60]
    filename = f"{safe_title or 'conversation'}.md"
    return Response(
        content="\n".join(lines),
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get(
    "/api/v1/conversations/{conversation_id}",
    response_model=ConversationHistory,
)
async def get_conversation(conversation_id: str) -> ConversationHistory:
    try:
        messages = await get_conversation_engine().get_history(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        ) from exc
    return ConversationHistory(conversation_id=conversation_id, messages=messages)


@router.patch(
    "/api/v1/conversations/{conversation_id}",
    response_model=ConversationSummary,
)
async def rename_conversation(
    conversation_id: str,
    request: RenameConversationRequest,
) -> ConversationSummary:
    title = request.title.strip()
    if not title:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Conversation title must not be empty.",
        )
    renamed = await get_conversation_engine().rename_conversation(
        conversation_id, title
    )
    if not renamed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return await get_conversation_engine().get_conversation_summary(conversation_id)


@router.get(
    "/api/v1/documents/{document_id}/chunks/{chunk_index}",
)
async def get_document_chunk(
    document_id: str,
    chunk_index: int,
) -> dict[str, object]:
    chunk = await get_conversation_engine().get_document_chunk(
        document_id, chunk_index
    )
    if chunk is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document chunk not found.",
        )
    return chunk


@router.delete(
    "/api/v1/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def delete_conversation(conversation_id: str) -> Response:
    deleted = await get_conversation_engine().delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)

