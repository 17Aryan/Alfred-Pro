"""Tests for protected screening and provenance binding."""

import pytest

from alfred_pro.datasets import (
    screening_provenance as provenance,
)

from alfred_pro.datasets.leakage import (
    LeakageConfig,
    LeakageReport,
)

from alfred_pro.datasets.adjudication import (
    prepare_leakage_adjudications,
    validate_leakage_adjudications,
    AdjudicationError,
)

from alfred_pro.datasets.schema import GoldenTestCase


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


def make_case(**changes):

    data = {
        "test_case_id": "AP-FACT-001",
        "input_prompt": "What does HTTP 404 mean?",
        "reference_response": "Not found",
        "evaluation_criteria": ["Correct answer"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic test fixture",
        "partition": "golden",
        "review_status": "draft",
        "reviewer": None,
    }

    data.update(changes)

    return GoldenTestCase.model_validate(data)


@pytest.fixture
def cases():

    return [
        make_case(),
        make_case(
            test_case_id="AP-FACT-002",
            input_prompt="What does HTTP 403 mean?",
            reference_response="Forbidden",
        ),
    ]


class SyntheticProvider:

    def embed(self, texts):

        return [
            [1.0, 0.0]
            for _ in texts
        ]


def capture(config, digest="a" * 64):

    return provenance.build_screening_provenance(
        config,
        model_digest=(
            digest if config.semantic_enabled else None
        ),
    )


def test_protected_screening_records_provenance(cases):

    report = provenance.execute_protected_screening(
        cases,
        make_config(),
        provider=SyntheticProvider(),
        provenance_capture=capture,
    )

    assert report.provenance is not None

    assert report.provenance["embedding_digest"] == (
        "a" * 64
    )


def test_provenance_captured_twice(cases):

    calls = []

    def record(config):

        calls.append(config.semantic_enabled)

        return capture(config)

    provenance.execute_protected_screening(
        cases,
        make_config(),
        provider=SyntheticProvider(),
        provenance_capture=record,
    )

    assert calls == [True, True]


def test_changed_model_during_screening_blocked(cases):

    digests = iter(["a" * 64, "b" * 64])

    def changing_capture(config):

        return capture(
            config,
            next(digests),
        )

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="provenance mismatch",
    ):
        provenance.execute_protected_screening(
            cases,
            make_config(),
            provider=SyntheticProvider(),
            provenance_capture=changing_capture,
        )


def test_lexical_screening_records_provenance(cases):

    report = provenance.execute_protected_screening(
        cases,
        make_config(semantic_enabled=False),
        provenance_capture=capture,
    )

    assert not report.semantic_enabled

    assert report.provenance["embedding_digest"] is None


def test_provider_failure_is_not_silenced(cases):

    class FailingProvider:

        def embed(self, texts):

            raise RuntimeError("Provider unavailable")

    with pytest.raises(
        RuntimeError,
        match="Provider unavailable",
    ):
        provenance.execute_protected_screening(
            cases,
            make_config(),
            provider=FailingProvider(),
            provenance_capture=capture,
        )


def test_configuration_mutation_blocked(cases):

    config = make_config()

    class MutatingProvider(SyntheticProvider):

        def embed(self, texts):

            config.semantic_threshold = 0.95

            return super().embed(texts)

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="configuration changed",
    ):
        provenance.execute_protected_screening(
            cases,
            config,
            provider=MutatingProvider(),
            provenance_capture=capture,
        )


def test_invalid_captured_policy_rejected(cases):

    def wrong_policy(config):

        return capture(
            config.model_copy(
                update={"semantic_threshold": 0.99}
            )
        )

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="provenance mismatch",
    ):
        provenance.execute_protected_screening(
            cases,
            make_config(),
            provider=SyntheticProvider(),
            provenance_capture=wrong_policy,
        )


def test_screening_mode_mismatch_rejected(
    cases, monkeypatch
):

    monkeypatch.setattr(
        provenance,
        "detect_dataset_leakage",
        lambda *args, **kwargs: LeakageReport(
            total_cases=len(cases),
            semantic_enabled=False,
        ),
    )

    with pytest.raises(
        provenance.ScreeningProvenanceError,
        match="mode does not match",
    ):
        provenance.execute_protected_screening(
            cases,
            make_config(),
            provider=SyntheticProvider(),
            provenance_capture=capture,
        )


def test_report_serializes_provenance(cases):

    report = provenance.execute_protected_screening(
        cases,
        make_config(),
        provider=SyntheticProvider(),
        provenance_capture=capture,
    )

    payload = report.to_dict()

    assert payload["provenance"] == report.provenance


@pytest.mark.parametrize(
    "changes",
    [
        {"semantic_threshold": 0.95},
        {"lexical_threshold": 0.80},
    ],
)
def test_policy_change_invalidates_adjudication(
    cases, changes
):

    original = provenance.execute_protected_screening(
        cases,
        make_config(),
        provider=SyntheticProvider(),
        provenance_capture=capture,
    )

    adjudications = prepare_leakage_adjudications(
        cases,
        original,
        "Synthetic Reviewer",
    )

    changed = provenance.execute_protected_screening(
        cases,
        make_config(**changes),
        provider=SyntheticProvider(),
        provenance_capture=capture,
    )

    with pytest.raises(
        AdjudicationError,
        match="Stale screening evidence",
    ):
        validate_leakage_adjudications(
            cases,
            changed,
            adjudications,
            require_resolved=False,
        )


def test_model_revision_invalidates_adjudication(cases):

    original = provenance.execute_protected_screening(
        cases,
        make_config(),
        provider=SyntheticProvider(),
        provenance_capture=capture,
    )

    adjudications = prepare_leakage_adjudications(
        cases,
        original,
        "Synthetic Reviewer",
    )

    changed = provenance.execute_protected_screening(
        cases,
        make_config(),
        provider=SyntheticProvider(),
        provenance_capture=lambda config: capture(
            config, "b" * 64
        ),
    )

    with pytest.raises(
        AdjudicationError,
        match="Stale screening evidence",
    ):
        validate_leakage_adjudications(
            cases,
            changed,
            adjudications,
            require_resolved=False,
        )
