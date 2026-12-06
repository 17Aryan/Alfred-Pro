"""Centralized configuration for Alfred Pro."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = "Alfred Pro"
    app_env: str = "development"
    log_level: str = "INFO"
    model_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    model_name: str = ""


def load_settings() -> Settings:
    """Load configuration from environment variables."""
    return Settings(
        app_name=os.getenv("APP_NAME", "Alfred Pro"),
        app_env=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        model_provider=os.getenv("MODEL_PROVIDER", "ollama"),
        ollama_base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ),
        model_name=os.getenv("MODEL_NAME", ""),
    )
 