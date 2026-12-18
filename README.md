# MARA AI

MARA AI (Maroti AI Response Assistant) is an original, modular AI assistant
prototype for Marathi, Hindi, and English. It provides a FastAPI chat service,
Gemini/Ollama model selection, a responsive J.A.R.V.I.S.-style browser
workspace, local Windows commands, document-grounded RAG with source citations,
voice input/output, and persistent SQLite conversation history.

## Features

- Seven dashboard views: Dashboard, AI Chat, Voice Settings, Knowledge,
  Automation, Models, and Settings.
- Animated MARA AI ORB with idle, listening, and speaking states.
- Marathi, Hindi, and English local commands, including safe Windows
  application/system actions. Shutdown and restart require an explicit
  confirmation command.
- Browser speech recognition with Marathi (`mr-IN`) and English (`en-IN`)
  choices. Press `Ctrl+Space` to toggle the microphone.
- Browser neural speech output uses Edge TTS. The J.A.R.V.I.S. command-line
  client uses Edge TTS and falls back to `pyttsx3` if neural speech playback
  fails.
- Conversation history and cited source metadata persist in SQLite.
- Uploaded `.txt`, `.md`, and `.pdf` documents can be retrieved as local RAG
  context; assistant replies show clickable source citations and previews.
- The Dashboard polls CPU, RAM, and battery data from the read-only
  `GET /api/v1/system/telemetry` endpoint while that view is open.

## Run locally

### 1. Install Python

Use Python 3.11 or newer.

### 2. Create a virtual environment

```powershell
cd C:\Users\marut\OneDrive\Desktop\Gpt
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a PowerShell execution-policy error, run only if permitted:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 3. Configure environment

```powershell
Copy-Item .env.example .env
```

The defaults use Ollama at `http://127.0.0.1:11434` and model
`llama3.2:latest`. Install Ollama separately, then pull a model:

```powershell
ollama pull llama3.2:latest
```

To enable Gemini, set `GEMINI_API_KEY` in `.env`. The default cloud model is
`gemini-3.8-flash` and can be changed with `MARA_GEMINI_MODEL`. The API key is
used by the backend only; it is not sent to the browser. When configured, the
model selector loads Gemini models supported by the key.

### 4. Start MARA AI

```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open the chat UI at http://127.0.0.1:8000. The API docs remain available at
http://127.0.0.1:8000/docs.

## Run the J.A.R.V.I.S. client

Start typed mode with `.\.venv\Scripts\python.exe jarvis_client.py`. For
microphone input, install the optional Windows voice dependencies with
`.\.venv\Scripts\python.exe -m pip install ".[voice]"`, then run
`.\.venv\Scripts\python.exe jarvis_client.py --voice --lang mr-IN` (use
`--lang en-IN` for English). Voice recognition uses Google's speech service,
so microphone audio is sent to Google; typed mode does not send audio. Add
`--no-tts` to disable spoken replies. Run `start_mara.bat` to start the API in a minimized window and open the
browser interface after startup. It does not start the separate typed
J.A.R.V.I.S. client.

Other useful endpoints:

- Health: http://127.0.0.1:8000/api/health
- System telemetry: http://127.0.0.1:8000/api/v1/system/telemetry
- App info: http://127.0.0.1:8000/api/v1/info
- Ollama status: http://127.0.0.1:8000/api/v1/providers/ollama/status

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Chat API and conversation storage

`POST /api/v1/chat` accepts a JSON request with `message` and optional
`conversation_id` and `system_prompt`. It returns a conversation ID, reply,
and model name. Use `GET /api/v1/conversations` to list saved chats,
`GET /api/v1/conversations/{conversation_id}` to inspect a conversation, and
`DELETE` on that path to remove it. By default, SQLite stores data in
`mara_ai.db` in the current working directory. Set `MARA_DATABASE_URL` in `.env`
to another `sqlite:///...` file URL to change the location. History persists
across service restarts.

`POST /api/v1/chat/stream` accepts the same JSON body as `/api/v1/chat` and
streams Server-Sent Events: a conversation ID, incremental text tokens, and a
completion event. Include an optional `model` to select an available Ollama or
Gemini model. Model names beginning with `gemini-` use Gemini; all others use
Ollama. `GET /api/v1/models` returns the configured Ollama model and, when a
Gemini key is configured, Gemini models available to that key. The browser chat
uses the streaming endpoint and model selector automatically.

Upload `.txt`, `.md`, or `.pdf` files using `POST /api/v1/documents/upload` as
multipart form data with a `file` field and optional `conversation_id`. The
extracted text is saved as context in that conversation. Files are stored under
`MARA_UPLOAD_DIR`, and uploads larger than `MARA_MAX_UPLOAD_MB` are rejected.
PDF extraction uses `pypdf`, installed with the project requirements.

## Prototype boundaries

This prototype calls the configured local Ollama model; it does not claim
frontier-model capabilities. Conversation history is stored locally without
user accounts or encryption. Document upload supports basic text extraction,
not OCR for scanned PDFs.

