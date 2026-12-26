"""Offline tests for the Ollama embedding provider."""

import io
import json

import pytest

from urllib.error import URLError

from alfred_pro.datasets import embeddings


@pytest.fixture
def provider():

    return embeddings.OllamaEmbeddingProvider()


def mock_response(monkeypatch, payload):

    monkeypatch.setattr(
        embeddings,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(
            json.dumps(payload).encode("utf-8")
        ),
    )


def test_successful_embedding(
    provider, monkeypatch
):

    mock_response(
        monkeypatch,
        {
            "embeddings": [
                [1.0, 0.0],
                [0.9, 0.1],
            ]
        },
    )

    result = provider.embed([
        "first prompt",
        "second prompt",
    ])

    assert len(result) == 2
    assert len(result[0]) == 2


def test_empty_input_returns_empty(provider):

    assert provider.embed([]) == []


def test_blank_input_rejected(provider):

    with pytest.raises(
        embeddings.EmbeddingError
    ):
        provider.embed(["   "])


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"embeddings": []},
        {"embeddings": [[]]},
        {"embeddings": [["invalid"]]},
        {"embeddings": [[0, 0]]},
        {"embeddings": [[float("nan"), 1]]},
        {"embeddings": [[True, False]]},
    ],
)
def test_invalid_response_rejected(
    provider, monkeypatch, payload
):

    mock_response(monkeypatch, payload)

    with pytest.raises(
        embeddings.EmbeddingError
    ):
        provider.embed(["test prompt"])


def test_inconsistent_dimensions_rejected(
    provider, monkeypatch
):

    mock_response(
        monkeypatch,
        {"embeddings": [[1, 2], [1]]},
    )

    with pytest.raises(
        embeddings.EmbeddingError,
        match="dimensions",
    ):
        provider.embed(["first", "second"])


def test_connection_failure(
    provider, monkeypatch
):

    def fail(*args, **kwargs):
        raise URLError("Connection refused")

    monkeypatch.setattr(
        embeddings, "urlopen", fail
    )

    with pytest.raises(
        embeddings.EmbeddingError,
        match="request failed",
    ):
        provider.embed(["test prompt"])


def test_request_contract(
    provider, monkeypatch
):

    def inspect_request(request, timeout):

        payload = json.loads(request.data)

        assert request.full_url.endswith(
            "/api/embed"
        )

        assert payload["model"] == (
            provider.model
        )

        assert payload["input"] == ["test"]
        assert payload["truncate"] is False
        assert timeout == provider.timeout

        return io.BytesIO(
            b'{"embeddings": [[1.0, 2.0]]}'
        )

    monkeypatch.setattr(
        embeddings,
        "urlopen",
        inspect_request,
    )

    assert provider.embed(["test"]) == [
        [1.0, 2.0]
    ]
