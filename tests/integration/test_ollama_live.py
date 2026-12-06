"""Live integration test for Ollama."""

import os

import pytest

from alfred_pro.providers.ollama import OllamaProvider


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM_TESTS") != "1",
    reason="Live LLM tests are disabled by default",
)
def test_real_ollama_generation():
    provider = OllamaProvider(
        model=os.getenv("MODEL_NAME", "qwen3:1.7b"),
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ),
        timeout=120,
    )

    result = provider.generate(
        "Reply with one short sentence about software testing."
    )

    assert result.provider == "ollama"
    assert result.model
    assert isinstance(result.text, str)
    assert result.text.strip()
