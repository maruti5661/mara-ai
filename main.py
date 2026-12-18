from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from mara_ai.api.routes import initialize_conversation_engine, router

STATIC_DIR = Path(__file__).resolve().parent / "mara_ai" / "static"

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    initialize_conversation_engine()
    yield


app = FastAPI(
    title="MARA — J.A.R.V.I.S. One UI",
    description="Unified local MARA and J.A.R.V.I.S. assistant",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.include_router(router)


@app.get("/", include_in_schema=False)
async def chat_interface() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

