"""Application configuration settings for NeuroMind AI."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables or defaults."""

    app_name: str = "NeuroMind AI API"
    app_version: str = "0.1.0"
    project_title: str = "Motor Imagery EEG Signal Classification Using MiniRocket and CNN-LSTM"
    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    data_dir: Path = BASE_DIR / "data"
    saved_models_dir: Path = BASE_DIR / "saved_models"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
