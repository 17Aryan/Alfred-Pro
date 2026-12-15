"""Tests for dataset versioning and provenance."""

import json

import pytest

from alfred_pro.datasets.versioning import (
    DatasetVersionError,
    calculate_sha256,
    create_manifest,
    save_manifest,
    verify_manifest,
)


@pytest.fixture
def dataset_file(tmp_path):
    record = {
        "test_case_id": "AP-FACT-001",
        "input_prompt": "What is the capital of France?",
        "reference_response": "Paris",
        "evaluation_criteria": ["Correct capital"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic example",
    }

    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps([record]),
        encoding="utf-8",
    )
    return path


def build_manifest(dataset_file):
    return create_manifest(
        dataset_path=dataset_file,
        dataset_name="alfred-golden",
        source="Synthetic educational dataset",
        description="Initial golden dataset snapshot",
    )


def test_sha256_is_deterministic(dataset_file):
    first = calculate_sha256(dataset_file)
    second = calculate_sha256(dataset_file)

    assert first == second
    assert len(first) == 64


def test_create_manifest(dataset_file):
    manifest = build_manifest(dataset_file)

    assert manifest.dataset_version == "1.0.0"
    assert manifest.record_count == 1
    assert manifest.dataset_file == "dataset.json"


def test_save_and_verify_manifest(dataset_file, tmp_path):
    manifest = build_manifest(dataset_file)
    manifest_path = tmp_path / "manifest.json"

    save_manifest(manifest, manifest_path)

    assert verify_manifest(
        dataset_file, manifest_path
    )


def test_detect_tampered_dataset(dataset_file, tmp_path):
    manifest = build_manifest(dataset_file)
    manifest_path = tmp_path / "manifest.json"

    save_manifest(manifest, manifest_path)

    with dataset_file.open("a", encoding="utf-8") as file:
        file.write("\n")

    with pytest.raises(
        DatasetVersionError,
        match="checksum mismatch",
    ):
        verify_manifest(dataset_file, manifest_path)


def test_manifest_cannot_be_overwritten(
    dataset_file, tmp_path
):
    manifest = build_manifest(dataset_file)
    manifest_path = tmp_path / "manifest.json"

    save_manifest(manifest, manifest_path)

    with pytest.raises(FileExistsError):
        save_manifest(manifest, manifest_path)


def test_detect_mixed_dataset_versions(
    dataset_file, tmp_path
):
    records = json.loads(
        dataset_file.read_text(encoding="utf-8")
    )

    second = records[0].copy()
    second["test_case_id"] = "AP-FACT-002"
    second["input_prompt"] = "What is 2 + 2?"
    second["reference_response"] = "4"
    second["dataset_version"] = "2.0.0"

    dataset_file.write_text(
        json.dumps([records[0], second]),
        encoding="utf-8",
    )

    with pytest.raises(DatasetVersionError):
        build_manifest(dataset_file)
