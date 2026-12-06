"""Tests for centralized configuration."""

from alfred_pro.core.config import load_settings


def test_default_configuration(monkeypatch):
    monkeypatch.delenv("APP_NAME", raising=False)
    monkeypatch.delenv("MODEL_PROVIDER", raising=False)

    settings = load_settings()

    assert settings.app_name == "Alfred Pro"
    assert settings.model_provider == "ollama"


def test_environment_override(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "mock")

    settings = load_settings()

    assert settings.model_provider == "mock"
