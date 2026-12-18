# MARA AI - Architecture

MARA AI (Maroti AI Response Assistant) is an original assistant architecture.
It does not copy or reproduce Anthropic Claude source code or model artifacts.

## Phase 1 goals

- Define a modular, local-first service boundary.
- Select a replaceable model provider.
- Separate transport, conversation, memory, document, and model concerns.
- Prepare an SQLite-first prototype that can later move to PostgreSQL.
- Establish testable API contracts before UI work.

## Technology choices

| Area | Prototype choice | Reason |
|---|---|---|
| API | Python 3.11 + FastAPI | Typed, asynchronous, easy to test and deploy |
| Model providers | Ollama and Google Gemini REST API | Choose local or cloud generation per request |
| Initial models | Ollama `llama3.2:latest`; Gemini `gemini-3.8-flash` | Configurable, with Gemini enabled only when an API key is provided |
| Data model | SQLite via Python `sqlite3` | Zero-setup persistent storage for the single-user prototype |
| UI | FastAPI-served HTML/CSS/JavaScript | No separate frontend build or runtime |
| Documents | LlamaIndex or LangChain only if needed | Keep a simple local parser first |
| Voice | Browser Web Speech first | Reduces server dependencies; add cloud/local TTS later |
| Tests | pytest + FastAPI TestClient | Small, focused API and service tests |

The configured Ollama model is selected in `.env`. Hardware, context-window,
language quality, license, and model availability must be checked before
production use.

## Package layout

```text
mara_ai/
  api/            HTTP routes and response schemas
  core/           configuration and shared domain types
  conversation/   orchestration and prompt construction
  memory/         preferences and conversation context
  providers/      Ollama and Gemini adapters
  documents/      file extraction and chunking
  static/         Browser chat interface
main.py           ASGI application entry point
tests/            API and unit tests
```

## Runtime flow

```text
Client
  -> FastAPI route
  -> Conversation service
  -> Context/memory retriever
  -> Provider adapter
  -> Ollama
  <- Provider response
  -> SQLite conversation/message storage
  -> Client/stream
```

The provider adapter is a stable boundary. Ollama can therefore be replaced or
complemented by another open model server or API without changing UI code.

## Context policy

- Send only messages within the configured context window.
- Keep system instructions separate from user text.
- Store preferences explicitly and let users inspect/delete them.
- Never place secrets or full private documents in memory without consent.
- Conversation history is persisted locally in SQLite and can be deleted.
- Mark model output as generated and not automatically verified.

## SQLite to PostgreSQL migration

Database access is isolated behind the SQLite `Database` class and
`ConversationEngine`, rather than route-level SQL. SQLite is suitable for a
single-user prototype. PostgreSQL may be considered for concurrent users,
transactions, and operational backups.

## API skeleton

- `GET /api/health` reports service status.
- `GET /api/v1/info` reports non-sensitive application configuration.
- `GET /api/v1/providers/ollama/status` checks whether Ollama is reachable.

## Security boundaries

- Configuration is loaded from environment variables.
- CORS will be explicit, with no wildcard in production.
- Uploaded files will be size/type limited and scanned by a future job.
- Secrets belong in a local environment or secret manager, never source control.
- The model must not be given tools or credentials until policy and authorization
  checks are implemented.

## Future phases

1. Controlled user preferences and memory.
2. PDF/text/document extraction and retrieval.
3. Voice input and output.
4. Evaluation, safety tests, telemetry, and optimization.
5. Containerized deployment and PostgreSQL migration.

