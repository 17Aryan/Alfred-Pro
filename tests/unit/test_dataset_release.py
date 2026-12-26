"""Tests for safe dataset release preparation."""

import json

import pytest

from alfred_pro.datasets.release import (
    DatasetReleaseError,
    prepare_release_manifest,
    validate_approved_dataset,
    verify_release_manifest,
)


@pytest.fixture
def approved_dataset(tmp_path):
    directory = tmp_path / "golden"
    directory.mkdir()

    path = directory / "approved.json"

    record = {
        "test_case_id": "AP-FACT-001",
        "input_prompt": "What is 2 + 2?",
        "reference_response": "4",
        "evaluation_criteria": ["Correct answer"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic fixture",
        "partition": "golden",
        "review_status": "approved",
        "reviewer": "Test Reviewer",
    }

    path.write_text(
        json.dumps([record]),
        encoding="utf-8",
    )

    return path


def prepare(dataset, manifest):
    return prepare_release_manifest(
        dataset_path=dataset,
        manifest_path=manifest,
        dataset_name="test-release",
        source="Synthetic fixture",
        description="Release preparation test",
    )


def test_approved_dataset_validation(
    approved_dataset,
):
    cases = validate_approved_dataset(
        approved_dataset
    )

    assert cases
    assert all(
        case.review_status.value == "approved"
        for case in cases
    )


def test_create_release_manifest(
    approved_dataset,
):
    manifest_path = approved_dataset.with_name(
        "approved_manifest.json"
    )

    manifest, status = prepare(
        approved_dataset,
        manifest_path,
    )

    assert status == "created"
    assert manifest_path.is_file()
    assert manifest.record_count == 1
    assert len(manifest.sha256) == 64


def test_manifest_creation_is_idempotent(
    approved_dataset,
):
    manifest_path = approved_dataset.with_name(
        "approved_manifest.json"
    )

    prepare(approved_dataset, manifest_path)

    original_bytes = manifest_path.read_bytes()

    _, status = prepare(
        approved_dataset,
        manifest_path,
    )

    assert status == "verified"
    assert manifest_path.read_bytes() == original_bytes


def test_tampered_dataset_rejected(
    approved_dataset,
):
    manifest_path = approved_dataset.with_name(
        "approved_manifest.json"
    )

    prepare(approved_dataset, manifest_path)

    with approved_dataset.open(
        "a", encoding="utf-8"
    ) as file:
        file.write("\n")

    with pytest.raises(DatasetReleaseError):
        verify_release_manifest(
            approved_dataset,
            manifest_path,
        )


def test_empty_manifest_not_overwritten(
    approved_dataset,
):
    manifest_path = approved_dataset.with_name(
        "approved_manifest.json"
    )

    manifest_path.touch()

    with pytest.raises(DatasetReleaseError):
        prepare(approved_dataset, manifest_path)

    assert manifest_path.read_bytes() == b""


def test_invalid_manifest_not_overwritten(
    approved_dataset,
):
    manifest_path = approved_dataset.with_name(
        "approved_manifest.json"
    )

    manifest_path.write_text(
        "{}",
        encoding="utf-8",
    )

    original_bytes = manifest_path.read_bytes()

    with pytest.raises(DatasetReleaseError):
        prepare(approved_dataset, manifest_path)

    assert manifest_path.read_bytes() == original_bytes


def test_draft_dataset_rejected(
    approved_dataset,
):
    records = json.loads(
        approved_dataset.read_text(encoding="utf-8")
    )

    records[0]["review_status"] = "draft"
    records[0]["reviewer"] = None

    approved_dataset.write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    manifest_path = approved_dataset.with_name(
        "approved_manifest.json"
    )

    with pytest.raises(
        DatasetReleaseError,
        match="Review validation failed",
    ):
        prepare(approved_dataset, manifest_path)

    assert not manifest_path.exists()


def test_partition_mismatch_rejected(
    approved_dataset,
):
    records = json.loads(
        approved_dataset.read_text(encoding="utf-8")
    )

    records[0]["partition"] = "holdout"

    approved_dataset.write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    with pytest.raises(
        DatasetReleaseError,
        match="Partition mismatch",
    ):
        validate_approved_dataset(approved_dataset)


def test_dataset_cannot_be_manifest_target(
    approved_dataset,
):
    original_bytes = approved_dataset.read_bytes()

    with pytest.raises(
        DatasetReleaseError,
        match="paths must differ",
    ):
        prepare(
            approved_dataset,
            approved_dataset,
        )

    assert approved_dataset.read_bytes() == original_bytes


def test_temporary_files_are_cleaned(
    approved_dataset,
):
    manifest_path = approved_dataset.with_name(
        "approved_manifest.json"
    )

    prepare(approved_dataset, manifest_path)

    assert not list(
        approved_dataset.parent.glob("*.tmp")
    )
