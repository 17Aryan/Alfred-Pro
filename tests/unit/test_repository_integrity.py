"""Tests for repository-level dataset integrity."""

import hashlib

from types import SimpleNamespace

from alfred_pro.datasets import (
    repository_integrity as integrity,
)


def create_backup(history, content=b'{"revision": 1}'):
    history.mkdir(
        parents=True,
        exist_ok=True,
    )

    digest = hashlib.sha256(
        content
    ).hexdigest()

    path = history / (
        f"registry_{digest}.json"
    )

    path.write_bytes(content)

    return path


def test_valid_registry_backup(tmp_path):
    history = tmp_path / "registry_history"

    create_backup(history)

    verified, errors = (
        integrity.verify_registry_backups(history)
    )

    assert verified == 1
    assert not errors


def test_tampered_registry_backup(tmp_path):
    history = tmp_path / "registry_history"

    path = create_backup(history)

    path.write_bytes(b"modified content")

    verified, errors = (
        integrity.verify_registry_backups(history)
    )

    assert verified == 0

    assert any(
        "checksum mismatch" in error
        for error in errors
    )


def test_invalid_backup_filename(tmp_path):
    history = tmp_path / "registry_history"

    history.mkdir()

    (history / "registry_invalid.json").write_text(
        "{}",
        encoding="utf-8",
    )

    verified, errors = (
        integrity.verify_registry_backups(history)
    )

    assert verified == 0

    assert any(
        "Invalid backup filename" in error
        for error in errors
    )


def test_missing_history_is_handled(tmp_path):
    verified, errors = (
        integrity.verify_registry_backups(
            tmp_path / "missing"
        )
    )

    assert verified == 0
    assert not errors


def test_temporary_artifact_detection(tmp_path):
    dataset_root = tmp_path / "datasets"

    dataset_root.mkdir()

    temporary = dataset_root / "registry.json.lock"

    temporary.touch()

    artifacts = integrity.find_temporary_artifacts(
        dataset_root
    )

    assert temporary in artifacts


def test_clean_dataset_directory(tmp_path):
    dataset_root = tmp_path / "datasets"

    dataset_root.mkdir()

    assert not integrity.find_temporary_artifacts(
        dataset_root
    )


def test_missing_registry_blocks_integrity(tmp_path):
    report = integrity.verify_repository_integrity(
        tmp_path
    )

    assert not report.valid

    assert any(
        "registry missing" in error
        for error in report.errors
    )


def test_successful_repository_verification(
    tmp_path,
    monkeypatch,
):
    dataset_root = tmp_path / "datasets"

    dataset_root.mkdir()

    (dataset_root / "registry.json").write_text(
        "{}",
        encoding="utf-8",
    )

    create_backup(
        dataset_root / "registry_history"
    )

    monkeypatch.setattr(
        integrity,
        "check_release_readiness",
        lambda *args, **kwargs: SimpleNamespace(
            ready=True,
            total_cases=4,
            approved_cases=4,
            partition_counts={"golden": 4},
            errors=[],
            warnings=[],
        ),
    )

    report = integrity.verify_repository_integrity(
        tmp_path,
        require_history=True,
    )

    assert report.valid
    assert report.active_cases == 4
    assert report.verified_backups == 1


def test_required_history_blocks_release(
    tmp_path,
    monkeypatch,
):
    dataset_root = tmp_path / "datasets"

    dataset_root.mkdir()

    (dataset_root / "registry.json").write_text(
        "{}",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        integrity,
        "check_release_readiness",
        lambda *args, **kwargs: SimpleNamespace(
            ready=True,
            total_cases=1,
            approved_cases=1,
            partition_counts={"golden": 1},
            errors=[],
            warnings=[],
        ),
    )

    report = integrity.verify_repository_integrity(
        tmp_path,
        require_history=True,
    )

    assert not report.valid

    assert any(
        "No verified registry revision backups" in error
        for error in report.errors
    )


def test_failed_readiness_blocks_integrity(
    tmp_path,
    monkeypatch,
):
    dataset_root = tmp_path / "datasets"

    dataset_root.mkdir()

    (dataset_root / "registry.json").write_text(
        "{}",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        integrity,
        "check_release_readiness",
        lambda *args, **kwargs: SimpleNamespace(
            ready=False,
            total_cases=1,
            approved_cases=0,
            partition_counts={"golden": 1},
            errors=["Unapproved record"],
            warnings=[],
        ),
    )

    report = integrity.verify_repository_integrity(
        tmp_path
    )

    assert not report.valid
    assert "Unapproved record" in report.errors
