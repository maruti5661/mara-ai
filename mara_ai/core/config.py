from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="MARA_",
        extra="ignore",
    )

    app_name: str = "MARA AI"
    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:latest"
    ollama_timeout_seconds: float = Field(default=120.0, gt=0)
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    gemini_model: str = "gemini-3.8-flash"
    database_url: str = "sqlite:///./mara_ai.db"
    upload_dir: Path = Path("./uploads")
    max_upload_mb: int = Field(default=20, gt=0)


@lru_cache
def get_settings() -> Settings:
    load_dotenv(override=True)
    return Settings()

