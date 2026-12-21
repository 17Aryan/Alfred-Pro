
"""Tests for dataset release-readiness gates."""

from pathlib import Path

import pytest

from alfred_pro.datasets import readiness
from alfred_pro.datasets.schema import GoldenTestCase


def make_case(
    case_id="AP-FACT-001",
    status="approved",
    reviewer="Human Reviewer",
    partition="golden",
):
    return GoldenTestCase.model_validate({
        "test_case_id": case_id,
        "input_prompt": f"Question for {case_id}?",
        "reference_response": "Synthetic answer",
        "evaluation_criteria": ["Correct answer"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic fixture",
        "partition": partition,
        "review_status": status,
        "reviewer": reviewer,
    })


@pytest.fixture
def mock_release(monkeypatch, tmp_path):
    dataset = tmp_path / "golden" / "approved.json"
    dataset.parent.mkdir()

    manifest = dataset.with_name(
        "approved_manifest.json"
    )
    manifest.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        readiness,
        "registered_paths",
        lambda *args, **kwargs: [dataset],
    )

    monkeypatch.setattr(
        readiness,
        "verify_manifest",
        lambda *args, **kwargs: True,
    )

    return dataset, monkeypatch


def test_approved_mvp_is_ready(mock_release):
    dataset, monkeypatch = mock_release

    monkeypatch.setattr(
        readiness,
        "load_dataset",
        lambda path: [make_case()],
    )

    report = readiness.check_release_readiness(
        "registry.json", "mvp"
    )

    assert report.ready
    assert report.approved_cases == 1


def test_draft_cannot_be_released(mock_release):
    dataset, monkeypatch = mock_release

    monkeypatch.setattr(
        readiness,
        "load_dataset",
        lambda path: [
            make_case(status="draft", reviewer=None)
        ],
    )

    report = readiness.check_release_readiness(
        "registry.json", "mvp"
    )

    assert not report.ready
    assert report.approved_cases == 0


def test_full_phase_requires_100_cases(mock_release):
    dataset, monkeypatch = mock_release

    monkeypatch.setattr(
        readiness,
        "load_dataset",
        lambda path: [make_case()],
    )

    report = readiness.check_release_readiness(
        "registry.json", "phase2_full"
    )

    assert not report.ready
    assert any(
        "100 approved cases" in error
        for error in report.errors
    )


def test_missing_manifest_blocks_release(
    mock_release,
):
    dataset, monkeypatch = mock_release

    dataset.with_name(
        "approved_manifest.json"
    ).unlink()

    monkeypatch.setattr(
        readiness,
        "load_dataset",
        lambda path: [make_case()],
    )

    report = readiness.check_release_readiness(
        "registry.json", "mvp"
    )

    assert not report.ready
    assert any(
        "manifest missing" in error
        for error in report.errors
    )


def test_duplicate_ids_block_release(
    mock_release,
):
    dataset, monkeypatch = mock_release

    monkeypatch.setattr(
        readiness,
        "load_dataset",
        lambda path: [
            make_case(),
            make_case(),
        ],
    )

    report = readiness.check_release_readiness(
        "registry.json", "mvp"
    )

    assert not report.ready
    assert any(
        "duplicate" in error.lower()
        for error in report.errors
    )


def test_invalid_profile_rejected():
    with pytest.raises(ValueError):
        readiness.check_release_readiness(
            "registry.json",
            "unknown",
        )
