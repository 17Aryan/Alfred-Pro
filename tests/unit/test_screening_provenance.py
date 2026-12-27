"""Tests for screening policy and model provenance."""

import io
import json

import pytest

from urllib.error import URLError

from alfred_pro.datasets.leakage import LeakageConfig

from alfred_pro.datasets import (
    screening_provenance as provenance,
)


def make_config(**changes):

    data = {
        "schema_version": "1.0.0",
        "lexical_threshold": 0.85,
        "semantic_threshold": 0.90,
        "semantic_enabled": True,
        "compare_within_partition": True,
        "embedding_model": "nomic-embed-text",
        "ollama_base_url": "http://127.0.0.1:11434",
        "timeout_seconds": 60,
    }

    data.update(changes)

    return LeakageConfig.model_validate(data)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("nomic-embed-text", "nomic-embed-text:latest"),
        ("nomic-embed-text:v1", "nomic-embed-text:v1"),
        ("  model  ", "model:latest"),
    ],
)
def test_model_name_normalization(name, expected):

    assert provenance.normalize_model_name(
        name
    ) == expected


def test_blank_model_name_rejected():

    with pytest.raises(
        provenance.ScreeningProvenanceError
    ):
        provenance.normalize_model_name(" ")


@pytest.mark.parametrize(
    "digest",
    [
        "a" * 64,
        "A" * 64,
        "sha256:" + "a" * 64,
    ],
)
def test_valid_model_digest(digest):

    assert provenance.normalize_model_digest(
        digest
    ) == "a" * 64


@pytest.mark.parametrize(
    "digest",
    ["", "abc", "z" * 64, None],
)
def test_invalid_digest_rejected(digest):

    with pytest.raises(
        provenance.ScreeningProvenanceError
    ):
        provenance.normalize_model_digest(
            digest
        )


def test_deterministic_provenance():

    config = make_config()

    first = provenance.build_screening_provenance(
        config,
        model_digest="a" * 64,
    )

    second = provenance.build_screening_provenance(
        config,
        model_digest="a" * 64,
    )

    assert first.fingerprint() == second.fingerprint()


@pytest.mark.parametrize(
    "changes",
    [
        {"lexical_threshold": 0.80},
        {"semantic_threshold": 0.95},
        {"compare_within_partition": False},
        {"embedding_model": "another-model"},
    ],
)
def test_policy_change_invalidates_provenance(changes):

    first = provenance.build_screening_provenance(
        make_config(),
        model_digest="a" * 64,
    )

    second = provenance.build_screening_provenance(
        make_config(**changes),
        model_digest="a" * 64,
    )

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="provenance mismatch",
    ):
        provenance.validate_screening_provenance(
            first,
            second,
        )


def test_model_revision_change_invalidates_provenance():

    config = make_config()

    first = provenance.build_screening_provenance(
        config,
        model_digest="a" * 64,
    )

    second = provenance.build_screening_provenance(
        config,
        model_digest="b" * 64,
    )

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="provenance mismatch",
    ):
        provenance.validate_screening_provenance(
            first,
            second,
        )


def test_semantic_screening_requires_digest():

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="requires a model digest",
    ):
        provenance.build_screening_provenance(
            make_config()
        )


def test_lexical_only_provenance():

    result = provenance.build_screening_provenance(
        make_config(semantic_enabled=False)
    )

    assert result.embedding_model is None
    assert result.embedding_digest is None
    assert not result.semantic_enabled


def test_lexical_screening_rejects_digest():

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="cannot bind",
    ):
        provenance.build_screening_provenance(
            make_config(semantic_enabled=False),
            model_digest="a" * 64,
        )


def mock_response(monkeypatch, payload):

    monkeypatch.setattr(
        provenance,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(
            json.dumps(payload).encode("utf-8")
        ),
    )


def test_resolve_installed_model(monkeypatch):

    mock_response(
        monkeypatch,
        {
            "models": [
                {
                    "name": "nomic-embed-text:latest",
                    "digest": "a" * 64,
                }
            ]
        },
    )

    result = provenance.resolve_ollama_model_digest(
        "nomic-embed-text",
        "http://127.0.0.1:11434",
    )

    assert result == "a" * 64


def test_missing_installed_model(monkeypatch):

    mock_response(
        monkeypatch,
        {"models": []},
    )

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="Expected one installed model",
    ):
        provenance.resolve_ollama_model_digest(
            "nomic-embed-text",
            "http://127.0.0.1:11434",
        )


def test_ollama_connection_failure(monkeypatch):

    def fail(*args, **kwargs):

        raise URLError("Connection refused")

    monkeypatch.setattr(
        provenance,
        "urlopen",
        fail,
    )

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="Unable to inspect",
    ):
        provenance.capture_screening_provenance(
            make_config()
        )


def test_lexical_capture_does_not_contact_ollama(
    monkeypatch,
):

    def fail(*args, **kwargs):

        pytest.fail("Unexpected Ollama request")

    monkeypatch.setattr(
        provenance,
        "urlopen",
        fail,
    )

    result = provenance.capture_screening_provenance(
        make_config(semantic_enabled=False)
    )

    assert not result.semantic_enabled


def test_provenance_json_round_trip():

    original = provenance.build_screening_provenance(
        make_config(),
        model_digest="a" * 64,
    )

    restored = (
        provenance.ScreeningProvenance.model_validate_json(
            original.model_dump_json()
        )
    )

    provenance.validate_screening_provenance(
        original,
        restored,
    )

    assert original == restored


def test_duplicate_model_matches_rejected(monkeypatch):

    model = {
        "name": "nomic-embed-text:latest",
        "digest": "a" * 64,
    }

    mock_response(
        monkeypatch,
        {"models": [model, model]},
    )

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="Expected one installed model",
    ):
        provenance.capture_screening_provenance(
            make_config()
        )
