import json
import sys
from types import SimpleNamespace
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from mara_ai.api import routes
from mara_ai.core.config import Settings
from mara_ai.core.conversation import ConversationEngine
from mara_ai.core.database import Database
from mara_ai.providers.ollama import ChatMessage, ChatResult
from main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def disable_configured_gemini_by_default(monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: Settings(_env_file=None, gemini_api_key=""),
    )


class FakeProvider:
    async def chat(self, messages: Sequence[ChatMessage]) -> ChatResult:
        return ChatResult(text=f"Reply to: {messages[-1]['content']}", model="test-model")


class FakeGeminiProvider:
    def __init__(self, settings=None, model="gemini-test-flash"):
        self.model = model

    def validate_configuration(self) -> None:
        return None

    async def chat(self, messages: Sequence[ChatMessage]) -> ChatResult:
        return ChatResult(text="Gemini response", model=self.model)

    async def stream_chat(self, messages: Sequence[ChatMessage]):
        yield "Gemini response"

    async def list_models(self) -> list[str]:
        return ["gemini-test-flash", "gemini-test-pro"]


class StreamingFakeProvider(FakeProvider):
    async def stream_chat(self, messages: Sequence[ChatMessage]):
        yield f"Streamed: {messages[-1]['content']}"


def make_engine(database_path):
    settings = Settings(
        _env_file=None,
        gemini_api_key="",
        database_url=f"sqlite:///{database_path.as_posix()}",
    )
    return ConversationEngine(FakeProvider(), Database(settings))


def test_system_telemetry_endpoint_returns_cpu_memory_and_battery(monkeypatch):
    psutil = SimpleNamespace(
        cpu_percent=lambda interval: 12.5,
        virtual_memory=lambda: SimpleNamespace(
            percent=37.5,
            used=6 * 1024**3,
            total=16 * 1024**3,
        ),
        sensors_battery=lambda: SimpleNamespace(
            percent=81.0,
            power_plugged=True,
        ),
    )
    monkeypatch.setitem(sys.modules, "psutil", psutil)

    response = client.get("/api/v1/system/telemetry")

    assert response.status_code == 200
    assert response.json() == {
        "cpu_percent": 12.5,
        "ram_percent": 37.5,
        "ram_used_gb": 6.0,
        "ram_total_gb": 16.0,
        "battery": {"percent": 81.0, "power_plugged": True},
    }


def test_system_telemetry_returns_null_battery_when_sensor_fails(monkeypatch):
    def raise_sensor_error():
        raise OSError("Battery sensor unavailable")

    psutil = SimpleNamespace(
        cpu_percent=lambda interval: 0.0,
        virtual_memory=lambda: SimpleNamespace(
            percent=25.0,
            used=2 * 1024**3,
            total=8 * 1024**3,
        ),
        sensors_battery=raise_sensor_error,
    )
    monkeypatch.setitem(sys.modules, "psutil", psutil)

    response = client.get("/api/v1/system/telemetry")

    assert response.status_code == 200
    assert response.json()["battery"] is None


def test_chat_and_conversation_endpoints(monkeypatch, tmp_path):
    monkeypatch.setattr(
        routes,
        "conversation_engine",
        make_engine(tmp_path / "api-conversations.db"),
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "Explain gravity", "system_prompt": "Be concise."},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "Reply to: Explain gravity"
    assert body["model"] == "test-model"
    assert body["sources"] == []
    conversation_id = body["conversation_id"]

    history = client.get(f"/api/v1/conversations/{conversation_id}")
    assert history.status_code == 200
    assert [item["role"] for item in history.json()["messages"]] == [
        "system",
        "user",
        "assistant",
    ]

    deleted = client.delete(f"/api/v1/conversations/{conversation_id}")
    assert deleted.status_code == 204
    assert client.get(f"/api/v1/conversations/{conversation_id}").status_code == 404


def test_chat_executes_enabled_local_command_without_calling_model(
    monkeypatch, tmp_path
):
    engine = make_engine(tmp_path / "local-command.db")
    monkeypatch.setattr(routes, "conversation_engine", engine)
    monkeypatch.setattr(
        routes, "try_local_command", lambda text: "Opening YouTube."
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "open youtube", "enable_local_commands": True},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "Opening YouTube."
    assert body["mode"] == "local_command"
    assert body["model"] == "local"
    assert body["sources"] == []
    messages = client.get(
        f"/api/v1/conversations/{body['conversation_id']}"
    ).json()["messages"]
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
    ]
    assert messages[-1]["mode"] == "local_command"


def test_chat_can_disable_local_command_routing(monkeypatch, tmp_path):
    engine = make_engine(tmp_path / "disabled-local-command.db")
    monkeypatch.setattr(routes, "conversation_engine", engine)
    monkeypatch.setattr(
        routes, "try_local_command", lambda text: "Should not execute"
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "hello", "enable_local_commands": False},
    )

    assert response.status_code == 200
    assert response.json()["reply"] == "Reply to: hello"
    assert response.json()["mode"] == "llm"


def test_chat_uses_shared_command_registry_before_the_model(monkeypatch, tmp_path):
    class ModelMustNotRun:
        async def chat(self, messages):
            raise AssertionError("The provider must not run for a local command.")

    settings = Settings(
        _env_file=None,
        gemini_api_key="",
        database_url=f"sqlite:///{(tmp_path / 'registry-api.db').as_posix()}",
    )
    monkeypatch.setattr(
        routes,
        "conversation_engine",
        ConversationEngine(ModelMustNotRun(), Database(settings)),
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "वेळ"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reply"].startswith("The local time is ")
    assert body["response"] == body["reply"]
    assert body["mode"] == "local_command"
    assert body["sources"] == []


def test_navigation_command_includes_view_action_for_chat_and_stream(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        routes,
        "conversation_engine",
        make_engine(tmp_path / "navigation-command.db"),
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "डॅशबोर्ड उघडा"},
    )

    assert response.status_code == 200
    assert response.json()["mode"] == "local_command"
    assert response.json()["action"] == {"view": "dashboard"}

    streamed = client.post(
        "/api/v1/chat/stream",
        json={"message": "open dashboard"},
    )
    assert streamed.status_code == 200
    events = [
        json.loads(line.removeprefix("data: ").strip())
        for line in streamed.text.splitlines()
        if line.startswith("data: ")
    ]
    done_event = next(event for event in events if event["type"] == "done")
    assert done_event["action"] == {"view": "dashboard"}


def test_chat_rejects_blank_messages():
    response = client.post("/api/v1/chat", json={"message": "   "})
    assert response.status_code == 422


def test_tts_rejects_empty_text_and_returns_mocked_audio(monkeypatch):
    empty = client.post("/api/v1/tts", json={"text": "  "})
    assert empty.status_code == 400

    async def fake_synthesize(text, voice):
        assert text == "नमस्कार"
        assert voice == "manohar"
        return b"mock-mp3-data"

    monkeypatch.setattr(routes, "synthesize_tts", fake_synthesize)
    response = client.post(
        "/api/v1/tts",
        json={"text": "नमस्कार", "voice": "manohar"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
    assert response.content == b"mock-mp3-data"


def test_conversation_history_returns_404_for_unknown_id(monkeypatch, tmp_path):
    monkeypatch.setattr(
        routes, "conversation_engine", make_engine(tmp_path / "missing.db")
    )
    assert client.get("/api/v1/conversations/missing").status_code == 404


def test_conversation_list_endpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(
        routes, "conversation_engine", make_engine(tmp_path / "list.db")
    )
    created = client.post(
        "/api/v1/chat",
        json={"message": "A saved conversation"},
    )
    assert created.status_code == 200

    response = client.get("/api/v1/conversations")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["id"] == created.json()["conversation_id"]
    assert response.json()[0]["title"] == "A saved conversation"


def test_conversation_can_be_renamed(monkeypatch, tmp_path):
    monkeypatch.setattr(
        routes, "conversation_engine", make_engine(tmp_path / "rename.db")
    )
    created = client.post("/api/v1/chat", json={"message": "Original title"})
    conversation_id = created.json()["conversation_id"]

    renamed = client.patch(
        f"/api/v1/conversations/{conversation_id}",
        json={"title": "New title"},
    )

    assert renamed.status_code == 200
    assert renamed.json()["title"] == "New title"
    assert client.get("/api/v1/conversations").json()[0]["title"] == "New title"


def test_conversation_search_filters_titles_case_insensitively(monkeypatch, tmp_path):
    monkeypatch.setattr(
        routes, "conversation_engine", make_engine(tmp_path / "search.db")
    )
    client.post("/api/v1/chat", json={"message": "MARA deployment plan"})
    client.post("/api/v1/chat", json={"message": "Marathi food notes"})

    response = client.get("/api/v1/conversations", params={"q": "mArAtHi"})

    assert response.status_code == 200
    assert [item["title"] for item in response.json()] == ["Marathi food notes"]


def test_conversation_export_returns_markdown_with_timestamps(monkeypatch, tmp_path):
    monkeypatch.setattr(
        routes, "conversation_engine", make_engine(tmp_path / "export.db")
    )
    created = client.post(
        "/api/v1/chat",
        json={"message": "Export this conversation"},
    )
    conversation_id = created.json()["conversation_id"]

    response = client.get(
        f"/api/v1/conversations/{conversation_id}/export",
        params={"format": "md"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert 'attachment; filename="Export-this-conversation.md"' in response.headers[
        "content-disposition"
    ]
    assert "# Export this conversation" in response.text
    assert "- Created:" in response.text
    assert "- Updated:" in response.text
    assert "## User — " in response.text
    assert "## Assistant — " in response.text
    assert "Reply to: Export this conversation" in response.text
    assert "You are MARA AI" not in response.text


def test_chat_returns_and_persists_retrieved_document_citations(monkeypatch, tmp_path):
    database_path = tmp_path / "citation-api.db"
    engine = make_engine(database_path)
    settings = Settings(
        _env_file=None,
        gemini_api_key="",
        database_url=f"sqlite:///{database_path.as_posix()}",
        upload_dir=tmp_path / "citation-uploads",
        max_upload_mb=1,
    )
    monkeypatch.setattr(routes, "conversation_engine", engine)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)

    upload = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "notes.txt",
                b"The project access phrase is amber-orchid.",
                "text/plain",
            )
        },
    )
    assert upload.status_code == 200
    conversation_id = upload.json()["conversation_id"]
    response = client.post(
        "/api/v1/chat",
        json={
            "message": "What is the project access phrase?",
            "conversation_id": conversation_id,
        },
    )

    assert response.status_code == 200
    sources = response.json()["sources"]
    assert len(sources) == 1
    citation = sources[0]
    assert citation["document_id"] == upload.json()["sha256"]
    assert citation["filename"] == "notes.txt"
    assert citation["page"] is None
    assert citation["chunk_index"] == 1
    assert "amber-orchid" in citation["snippet"]
    assert citation["score"] > 0

    history = client.get(
        f"/api/v1/conversations/{conversation_id}"
    ).json()["messages"]
    assistant_message = next(
        message for message in reversed(history)
        if message["role"] == "assistant"
    )
    assert assistant_message["sources"] == sources

    preview = client.get(
        f"/api/v1/documents/{citation['document_id']}/chunks/"
        f"{citation['chunk_index']}"
    )
    assert preview.status_code == 200
    assert preview.json() == {
        "document_id": citation["document_id"],
        "filename": "notes.txt",
        "page": None,
        "chunk_index": 1,
        "text": "The project access phrase is amber-orchid.",
    }
    export = client.get(
        f"/api/v1/conversations/{conversation_id}/export?format=md"
    )
    assert "Sources:" in export.text
    assert "- notes.txt (page n/a, Chunk 1)" in export.text


def test_streamed_chat_emits_and_persists_document_citations(monkeypatch, tmp_path):
    database_path = tmp_path / "citation-stream.db"
    settings = Settings(
        _env_file=None,
        gemini_api_key="",
        database_url=f"sqlite:///{database_path.as_posix()}",
        upload_dir=tmp_path / "citation-stream-uploads",
        max_upload_mb=1,
    )
    engine = ConversationEngine(StreamingFakeProvider(), Database(settings))
    monkeypatch.setattr(routes, "conversation_engine", engine)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)

    upload = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "stream-notes.txt",
                b"Streaming citation keyword is cloudberry.",
                "text/plain",
            )
        },
    )
    response = client.post(
        "/api/v1/chat/stream",
        json={
            "message": "What is the streaming citation keyword?",
            "conversation_id": upload.json()["conversation_id"],
        },
    )
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    sources_event = next(event for event in events if event["type"] == "sources")

    assert response.status_code == 200
    assert sources_event["sources"][0]["filename"] == "stream-notes.txt"
    history = client.get(
        f"/api/v1/conversations/{upload.json()['conversation_id']}"
    ).json()["messages"]
    assistant_message = next(
        message for message in reversed(history)
        if message["role"] == "assistant"
    )
    assert assistant_message["sources"] == sources_event["sources"]


def test_chat_returns_empty_sources_without_matching_documents(
    monkeypatch, tmp_path
):
    database_path = tmp_path / "no-citation-api.db"
    engine = make_engine(database_path)
    settings = Settings(
        _env_file=None,
        gemini_api_key="",
        database_url=f"sqlite:///{database_path.as_posix()}",
        upload_dir=tmp_path / "no-citation-uploads",
        max_upload_mb=1,
    )
    monkeypatch.setattr(routes, "conversation_engine", engine)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"Quantum mechanics and wave functions.", "text/plain")},
    )
    response = client.post(
        "/api/v1/chat",
        json={
            "message": "Tell me about penguins",
            "conversation_id": upload.json()["conversation_id"],
        },
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []


def test_document_chunk_preview_returns_404_for_unknown_ids(monkeypatch, tmp_path):
    monkeypatch.setattr(
        routes, "conversation_engine", make_engine(tmp_path / "missing-chunk.db")
    )

    response = client.get(
        "/api/v1/documents/not-a-document/chunks/1"
    )

    assert response.status_code == 404


def test_chat_routes_selected_gemini_model(monkeypatch, tmp_path):
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        database_url=f"sqlite:///{(tmp_path / 'gemini-api.db').as_posix()}",
    )
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "GeminiChatProvider", FakeGeminiProvider)
    monkeypatch.setattr(
        routes,
        "conversation_engine",
        ConversationEngine(FakeProvider(), Database(settings)),
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "Use cloud", "model": "gemini-test-flash"},
    )

    assert response.status_code == 200
    assert response.json()["reply"] == "Gemini response"
    assert response.json()["model"] == "gemini-test-flash"


def test_chat_reports_missing_gemini_key(monkeypatch, tmp_path):
    settings = Settings(
        _env_file=None,
        gemini_api_key="",
        database_url=f"sqlite:///{(tmp_path / 'gemini-no-key.db').as_posix()}",
    )
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr(
        routes,
        "conversation_engine",
        ConversationEngine(FakeProvider(), Database(settings)),
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "Use cloud", "model": "gemini-test-flash"},
    )

    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_model_list_includes_gemini_models_when_key_is_configured(monkeypatch):
    settings = Settings(_env_file=None, gemini_api_key="test-key")
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "GeminiChatProvider", FakeGeminiProvider)

    response = client.get("/api/v1/models")

    assert response.status_code == 200
    assert response.json()["default_model"] == settings.gemini_model
    assert response.json()["models"] == [
        {"id": settings.ollama_model, "provider": "ollama"},
        {"id": settings.gemini_model, "provider": "gemini"},
        {"id": "gemini-test-flash", "provider": "gemini"},
        {"id": "gemini-test-pro", "provider": "gemini"},
    ]


def test_model_list_omits_gemini_without_api_key(monkeypatch):
    settings = Settings(_env_file=None, gemini_api_key="")
    monkeypatch.setattr(routes, "get_settings", lambda: settings)

    response = client.get("/api/v1/models")

    assert response.status_code == 200
    assert response.json()["default_model"] == settings.ollama_model
    assert response.json()["models"] == [
        {"id": settings.ollama_model, "provider": "ollama"}
    ]


def test_stream_endpoint_emits_sse_and_persists_reply(monkeypatch, tmp_path):
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{(tmp_path / 'stream-api.db').as_posix()}",
    )
    engine = ConversationEngine(StreamingFakeProvider(), Database(settings))
    monkeypatch.setattr(routes, "conversation_engine", engine)

    response = client.post(
        "/api/v1/chat/stream",
        json={"message": "Hello stream"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert [event["type"] for event in events] == [
        "conversation_id",
        "token",
        "sources",
        "done",
    ]
    conversation_id = events[0]["conversation_id"]
    assert events[1]["token"] == "Streamed: Hello stream"
    assert events[2]["sources"] == []
    history = client.get(f"/api/v1/conversations/{conversation_id}").json()
    assert history["messages"][-1]["content"] == "Streamed: Hello stream"


def test_stream_endpoint_routes_gemini_model(monkeypatch, tmp_path):
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        database_url=f"sqlite:///{(tmp_path / 'gemini-stream.db').as_posix()}",
    )
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "GeminiChatProvider", FakeGeminiProvider)
    monkeypatch.setattr(
        routes,
        "conversation_engine",
        ConversationEngine(FakeProvider(), Database(settings)),
    )

    response = client.post(
        "/api/v1/chat/stream",
        json={"message": "Stream with Gemini", "model": "gemini-test-flash"},
    )
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]

    assert response.status_code == 200
    assert events[-1] == {
        "type": "done",
        "model": "gemini-test-flash",
        "mode": "llm",
    }
    assert events[1]["token"] == "Gemini response"


def test_document_upload_attaches_text_to_conversation(monkeypatch, tmp_path):
    database_path = tmp_path / "upload-api.db"
    engine = make_engine(database_path)
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{database_path.as_posix()}",
        upload_dir=tmp_path / "uploads",
        max_upload_mb=1,
    )
    monkeypatch.setattr(routes, "conversation_engine", engine)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"Important reference text", "text/plain")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "notes.txt"
    assert body["duplicate"] is False
    second_response = client.post(
        "/api/v1/documents/upload",
        data={"conversation_id": body["conversation_id"]},
        files={"file": ("notes.txt", b"Important reference text", "text/plain")},
    )
    assert second_response.status_code == 200
    assert second_response.json()["duplicate"] is True
    history = client.get(
        f"/api/v1/conversations/{body['conversation_id']}"
    ).json()["messages"]
    attachment_messages = [
        item for item in history
        if item["content"].startswith("[MARA_DOCUMENT_CONTEXT]")
    ]
    assert len(attachment_messages) == 1
    assert "Important reference text" in attachment_messages[0]["content"]
    assert len(list((tmp_path / "uploads").glob("*.txt"))) == 1


def test_document_upload_rejects_oversized_file(monkeypatch, tmp_path):
    database_path = tmp_path / "oversized-api.db"
    engine = make_engine(database_path)
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{database_path.as_posix()}",
        upload_dir=tmp_path / "uploads",
        max_upload_mb=1,
    )
    monkeypatch.setattr(routes, "conversation_engine", engine)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("large.txt", b"x" * (1024 * 1024 + 1), "text/plain")},
    )

    assert response.status_code == 413
    assert "1 MB" in response.json()["detail"]


def test_root_serves_chat_interface():
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "MARA AI" in response.text
    assert "/api/v1/chat" in response.text


def test_static_directory_is_mounted():
    response = client.get("/static/index.html")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
