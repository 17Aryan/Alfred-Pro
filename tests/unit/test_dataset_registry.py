"""Regression and negative tests for registry-based dataset selection."""

import json
from pathlib import Path

import pytest

from alfred_pro.datasets.registry import (
    DatasetRegistry,
    RegistryError,
    create_registry_if_missing,
    load_active_cases,
    registered_paths,
    verify_registry,
)
from alfred_pro.datasets.schema import DatasetPartition
from alfred_pro.datasets.versioning import create_manifest, save_manifest


def record(case_id, partition, status="draft", prompt=None):
    return {
        "test_case_id": case_id,
        "input_prompt": prompt or f"Question for {case_id}?",
        "reference_response": "Test answer",
        "evaluation_criteria": ["Answer correctly"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "partition": partition,
        "review_status": status,
        "reviewer": "Reviewer" if status == "approved" else None,
        "source": "Synthetic fixture",
    }


@pytest.fixture
def registry_environment(tmp_path):
    root = tmp_path / "datasets"
    for p in ("golden", "calibration", "holdout"):
        (root / p).mkdir(parents=True)
    approved = root / "golden" / "release.json"
    approved.write_text(json.dumps([record("AP-FACT-001", "golden", "approved")]), encoding="utf-8")
    manifest = create_manifest(approved, "example", "synthetic", "test data")
    save_manifest(manifest, root / "golden" / "release_manifest.json")
    draft = root / "holdout" / "candidate.json"
    draft.write_text(json.dumps([record("AP-FACT-002", "holdout")]), encoding="utf-8")
    archived = root / "golden" / "archived.json"
    archived.write_text(json.dumps([record("AP-FACT-001", "golden")]), encoding="utf-8")
    spec = {
        "schema_version": "1.0.0",
        "active": {"golden": [{"path": "golden/release.json", "manifest": "golden/release_manifest.json", "version": "1.0.0"}], "calibration": [], "holdout": []},
        "drafts": {"golden": [], "calibration": [], "holdout": ["holdout/candidate.json"]},
        "archived": ["golden/archived.json"],
    }
    return root, spec


def write_registry(root, spec):
    path = root / "registry.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_approved_only_and_archive_excluded(registry_environment):
    root, spec = registry_environment
    path = write_registry(root, spec)
    summary = verify_registry(path)
    assert summary.total_active == 1
    assert summary.total_drafts == 1
    assert [case.test_case_id for case in load_active_cases(path, DatasetPartition.GOLDEN)] == ["AP-FACT-001"]
    assert len(registered_paths(path, include_drafts=True)) == 2
    assert len(registered_paths(path, include_drafts=False)) == 1


def test_no_approved_holdout_yet(registry_environment):
    root, spec = registry_environment
    path = write_registry(root, spec)
    with pytest.raises(RegistryError, match="No approved active"):
        load_active_cases(path, DatasetPartition.HOLDOUT)


def test_idempotent_creation(registry_environment):
    root, spec = registry_environment
    path = root / "registry.json"
    reg = DatasetRegistry.model_validate(spec)
    assert create_registry_if_missing(path, reg) is True
    before = path.read_bytes()
    assert create_registry_if_missing(path, reg) is False
    assert path.read_bytes() == before


def test_unsafe_path_rejected(registry_environment):
    root, spec = registry_environment
    spec["drafts"]["holdout"] = ["../outside.json"]
    path = write_registry(root, spec)
    with pytest.raises(RegistryError, match="Unsafe"):
        verify_registry(path)


def test_draft_cannot_be_active(registry_environment):
    root, spec = registry_environment
    draft = root / "holdout" / "candidate.json"
    manifest_path = root / "holdout" / "candidate_manifest.json"
    save_manifest(create_manifest(draft, "candidate", "synthetic", "draft"), manifest_path)
    spec["active"]["holdout"] = [{
        "path": "holdout/candidate.json",
        "manifest": "holdout/candidate_manifest.json",
        "version": "1.0.0",
    }]
    spec["drafts"]["holdout"] = []
    path = write_registry(root, spec)
    with pytest.raises(RegistryError, match="Unapproved"):
        verify_registry(path)


def test_reject_leaked_holdout_id(registry_environment):
    root, spec = registry_environment
    candidate = root / "holdout" / "candidate.json"
    candidate.write_text(json.dumps([record("AP-FACT-001", "holdout")]), encoding="utf-8")
    path = write_registry(root, spec)
    with pytest.raises(RegistryError, match="Duplicate selected case ID"):
        verify_registry(path)


def test_reject_modified_release(registry_environment):
    root, spec = registry_environment
    release = root / "golden" / "release.json"
    release.write_text(release.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    path = write_registry(root, spec)
    with pytest.raises(RegistryError, match="checksum mismatch"):
        verify_registry(path)


def test_reject_unapproved_in_active(registry_environment):
    root, spec = registry_environment
    release = root / "golden" / "release.json"
    release.write_text(json.dumps([record("AP-FACT-001", "golden")]), encoding="utf-8")
    # Recreate the fixture manifest to simulate a valid-but-unapproved release.
    manifest_path = root / "golden" / "release_manifest.json"
    manifest_path.unlink()
    manifest = create_manifest(release, "example", "synthetic", "test data")
    save_manifest(manifest, manifest_path)
    path = write_registry(root, spec)
    with pytest.raises(RegistryError, match="Unapproved"):
        verify_registry(path)
