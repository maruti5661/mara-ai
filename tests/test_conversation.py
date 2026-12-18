from typing import Sequence

import pytest

from mara_ai.core.conversation import (
    DEFAULT_SYSTEM_PROMPT,
    ConversationEngine,
    ConversationNotFoundError,
)
from mara_ai.core.config import Settings
from mara_ai.core.database import Database
from mara_ai.providers.ollama import ChatMessage, ChatResult


class FakeProvider:
    def __init__(self) -> None:
        self.calls: list[list[ChatMessage]] = []

    async def chat(self, messages: Sequence[ChatMessage]) -> ChatResult:
        self.calls.append(list(messages))
        return ChatResult(text="A helpful reply", model="test-model")


class StreamingFakeProvider(FakeProvider):
    async def stream_chat(self, messages: Sequence[ChatMessage]):
        self.calls.append(list(messages))
        yield "A streamed "
        yield "reply."


def make_engine(provider: FakeProvider, database_path) -> ConversationEngine:
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{database_path.as_posix()}",
    )
    return ConversationEngine(provider, Database(settings))


@pytest.mark.anyio
async def test_send_message_creates_conversation_and_keeps_context(tmp_path):
    provider = FakeProvider()
    engine = make_engine(provider, tmp_path / "conversations.db")

    conversation_id, reply, model = await engine.send_message("First message")
    next_id, _, _ = await engine.send_message("Follow-up", conversation_id)

    assert next_id == conversation_id
    assert reply == "A helpful reply"
    assert model == "test-model"
    assert provider.calls[0][0] == {
        "role": "system",
        "content": DEFAULT_SYSTEM_PROMPT,
    }
    assert [message["role"] for message in provider.calls[1]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]

    history = await engine.get_history(conversation_id)
    assert [message.role for message in history] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert all(message.timestamp.tzinfo is not None for message in history)


@pytest.mark.anyio
async def test_system_prompt_can_be_set_and_conversation_can_be_deleted(tmp_path):
    engine = make_engine(FakeProvider(), tmp_path / "conversations.db")
    conversation_id, _, _ = await engine.send_message(
        "Hello", system_prompt="Answer in Marathi."
    )

    history = await engine.get_history(conversation_id)
    assert history[0].content == "Answer in Marathi."
    assert await engine.clear_conversation(conversation_id)

    with pytest.raises(ConversationNotFoundError):
        await engine.get_history(conversation_id)


@pytest.mark.anyio
async def test_conversation_persists_between_engine_instances(tmp_path):
    database_path = tmp_path / "persistent.db"
    first_engine = make_engine(FakeProvider(), database_path)
    conversation_id, _, _ = await first_engine.send_message(
        "A conversation title longer than forty characters for clipping"
    )
    recent_id, _, _ = await first_engine.send_message("More recent conversation")

    second_engine = make_engine(FakeProvider(), database_path)
    history = await second_engine.get_history(conversation_id)
    conversations = await second_engine.list_conversations()

    assert [message.role for message in history] == [
        "system",
        "user",
        "assistant",
    ]
    assert conversations[0].id == recent_id
    saved_conversation = next(item for item in conversations if item.id == conversation_id)
    assert saved_conversation.title == "A conversation title longer than forty c"
    assert len(saved_conversation.title) == 40


@pytest.mark.anyio
async def test_stream_message_persists_complete_assistant_reply(tmp_path):
    provider = StreamingFakeProvider()
    engine = make_engine(provider, tmp_path / "stream.db")

    events = [
        event
        async for event in engine.stream_message("Stream this response")
    ]

    conversation_id = events[0][1]
    assert events == [
        ("conversation_id", conversation_id),
        ("token", "A streamed "),
        ("token", "reply."),
        ("sources", []),
        ("done", "llm"),
    ]
    history = await engine.get_history(conversation_id)
    assert history[-1].content == "A streamed reply."


@pytest.mark.anyio
async def test_attached_document_is_sent_as_untrusted_context(tmp_path):
    provider = FakeProvider()
    engine = make_engine(provider, tmp_path / "documents.db")
    conversation_id, duplicate = await engine.attach_document(
        "notes.txt",
        "Document body",
        size_bytes=len(b"Document body"),
        sha256="test-document-hash",
    )
    await engine.send_message("Summarize Document body", conversation_id)

    assert not duplicate
    assert provider.calls[0][0]["role"] == "system"
    assert "retrieved document excerpts" in provider.calls[0][1]["content"]
    assert "Document body" in provider.calls[0][1]["content"]
    saved = await engine.list_conversations()
    assert saved[0].title == "Summarize Document body"


@pytest.mark.anyio
async def test_duplicate_document_is_not_attached_twice(tmp_path):
    engine = make_engine(FakeProvider(), tmp_path / "duplicate-documents.db")
    file_bytes = b"Same document contents."
    import hashlib

    content_hash = hashlib.sha256(file_bytes).hexdigest()

    conversation_id, duplicate = await engine.attach_document(
        "HUM.pdf",
        "Extracted content.",
        size_bytes=len(file_bytes),
        sha256=content_hash,
    )
    second_id, second_duplicate = await engine.attach_document(
        "HUM.pdf",
        "Extracted content.",
        size_bytes=len(file_bytes),
        sha256=content_hash,
        conversation_id=conversation_id,
    )

    history = await engine.get_history(conversation_id)
    document_messages = [
        item for item in history if item.content.startswith("[MARA_DOCUMENT_CONTEXT]")
    ]
    assert second_id == conversation_id
    assert not duplicate
    assert second_duplicate
    assert len(document_messages) == 1


@pytest.mark.anyio
async def test_document_with_same_name_but_different_hash_is_distinct(tmp_path):
    engine = make_engine(FakeProvider(), tmp_path / "different-documents.db")

    conversation_id, _ = await engine.attach_document(
        "HUM.pdf",
        "First contents.",
        size_bytes=10,
        sha256="first-hash",
    )
    _, duplicate = await engine.attach_document(
        "HUM.pdf",
        "Other body.",
        size_bytes=10,
        sha256="second-hash",
        conversation_id=conversation_id,
    )

    assert not duplicate
    history = await engine.get_history(conversation_id)
    assert sum(
        item.content.startswith("[MARA_DOCUMENT_CONTEXT]") for item in history
    ) == 2


@pytest.mark.anyio
async def test_pdf_retrieval_citations_include_page_and_chunk_metadata(tmp_path):
    engine = make_engine(FakeProvider(), tmp_path / "pdf-citations.db")
    conversation_id, _ = await engine.attach_document(
        "report.pdf",
        "General introduction.\fThe secret keyword is topaz.",
        size_bytes=45,
        sha256="pdf-citation-hash",
    )

    await engine.send_message("What is the secret keyword?", conversation_id)

    history = await engine.get_history(conversation_id)
    assistant_reply = next(
        item for item in reversed(history) if item.role == "assistant"
    )
    assert len(assistant_reply.sources) == 1
    citation = assistant_reply.sources[0]
    assert citation.page == 2
    assert citation.chunk_index == 2
    preview = await engine.get_document_chunk(
        citation.document_id, citation.chunk_index
    )
    assert preview is not None
    assert preview["page"] == 2
    assert preview["text"] == "The secret keyword is topaz."


def test_default_prompt_is_document_grounded_and_marathi_friendly():
    assert "strictly from their content" in DEFAULT_SYSTEM_PROMPT
    assert "If the user asks in Marathi, reply in Marathi" in DEFAULT_SYSTEM_PROMPT
    assert "Never switch to Gujarati" in DEFAULT_SYSTEM_PROMPT
    assert "jarvis_client.py" in DEFAULT_SYSTEM_PROMPT
