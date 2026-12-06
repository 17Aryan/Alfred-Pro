"""Unit tests for the Ollama provider."""

import json

import pytest

from alfred_pro.providers.ollama import OllamaProvider


def test_provider_requires_model():
    with pytest.raises(ValueError):
        OllamaProvider(model="")


def test_provider_initialization():
    provider = OllamaProvider(model="test-model")

    assert provider.model == "test-model"
    assert provider.timeout == 60


def test_provider_generate(monkeypatch):
    class MockHTTPResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "response": "Hello from Ollama",
                "model": "test-model",
            }).encode("utf-8")

    def mock_urlopen(request, timeout):
        assert request.full_url == (
            "http://localhost:11434/api/generate"
        )
        assert timeout == 60

        payload = json.loads(request.data)

        assert payload["prompt"] == "Hello"
        assert payload["stream"] is False

        return MockHTTPResponse()

    monkeypatch.setattr(
        "alfred_pro.providers.ollama.urlopen",
        mock_urlopen,
    )

    provider = OllamaProvider(model="test-model")
    result = provider.generate("Hello")

    assert result.text == "Hello from Ollama"
    assert result.model == "test-model"
    assert result.provider == "ollama"
