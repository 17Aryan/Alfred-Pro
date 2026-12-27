"""Tests for production release safeguards."""

import hashlib

import pytest

from alfred_pro.datasets import release_guard as guard

from alfred_pro.datasets.repository_integrity import (
    RepositoryIntegrityReport,
)


@pytest.fixture
def registry(tmp_path):

    path = tmp_path / "datasets" / "registry.json"

    path.parent.mkdir()

    path.write_text(
        "{}",
        encoding="utf-8",
    )

    return path


def valid_report(**changes):

    data = {
        "valid": True,
        "active_cases": 25,
        "approved_cases": 25,
        "verified_backups": 1,
        "errors": [],
        "warnings": [],
    }

    data.update(changes)

    return RepositoryIntegrityReport(**data)


def mock_integrity(monkeypatch, report):

    monkeypatch.setattr(
        guard,
        "verify_repository_integrity",
        lambda *args, **kwargs: report,
    )


def test_valid_repository_accepted(
    registry, monkeypatch
):

    mock_integrity(
        monkeypatch,
        valid_report(),
    )

    result = guard.require_repository_integrity(
        registry
    )

    assert result.valid


def test_correct_project_root_and_history_requirement(
    registry, monkeypatch
):

    def verify(project_root, *, require_history):

        assert project_root == registry.parent.parent
        assert require_history is True

        return valid_report()

    monkeypatch.setattr(
        guard,
        "verify_repository_integrity",
        verify,
    )

    guard.require_repository_integrity(registry)


@pytest.mark.parametrize(
    "error",
    [
        "Manifest checksum mismatch",
        "Registered release missing",
        "Backup checksum mismatch",
        "Temporary artifact detected",
    ],
)
def test_repository_errors_block_approval(
    registry, monkeypatch, error
):

    mock_integrity(
        monkeypatch,
        valid_report(
            valid=False,
            errors=[error],
        ),
    )

    with pytest.raises(
        guard.ReleaseGuardError,
        match="Repository integrity failed",
    ):
        guard.require_repository_integrity(registry)


def test_repository_warnings_block_approval(
    registry, monkeypatch
):

    mock_integrity(
        monkeypatch,
        valid_report(
            warnings=["Synthetic warning"]
        ),
    )

    with pytest.raises(
        guard.ReleaseGuardError,
        match="integrity warnings",
    ):
        guard.require_repository_integrity(registry)


def test_empty_active_collection_rejected(
    registry, monkeypatch
):

    mock_integrity(
        monkeypatch,
        valid_report(
            active_cases=0,
            approved_cases=0,
        ),
    )

    with pytest.raises(
        guard.ReleaseGuardError,
        match="No active approved",
    ):
        guard.require_repository_integrity(registry)


def test_unapproved_active_records_rejected(
    registry, monkeypatch
):

    mock_integrity(
        monkeypatch,
        valid_report(approved_cases=24),
    )

    with pytest.raises(
        guard.ReleaseGuardError,
        match="unapproved records",
    ):
        guard.require_repository_integrity(registry)


def test_missing_history_rejected(
    registry, monkeypatch
):

    mock_integrity(
        monkeypatch,
        valid_report(verified_backups=0),
    )

    with pytest.raises(
        guard.ReleaseGuardError,
        match="No verified registry history",
    ):
        guard.require_repository_integrity(registry)


def test_unsupported_registry_location_rejected(
    tmp_path
):

    with pytest.raises(
        guard.ReleaseGuardError,
        match="Unsupported production registry",
    ):
        guard.require_repository_integrity(
            tmp_path / "registry.json"
        )


def test_dynamic_collection_size_supported(
    registry, monkeypatch
):

    mock_integrity(
        monkeypatch,
        valid_report(
            active_cases=100,
            approved_cases=100,
        ),
    )

    result = guard.require_repository_integrity(
        registry
    )

    assert result.active_cases == 100


@pytest.mark.parametrize(
    "operation",
    [
        "approve_dataset_batch",
        "prepare_approved_releases",
        "release_golden_dataset",
        "activate_approved_releases",
    ],
)
def test_legacy_publication_blocked(operation):

    with pytest.raises(
        guard.ReleaseGuardError,
        match="Legacy publication disabled",
    ):
        guard.block_legacy_publication(operation)


def test_valid_approval_snapshot(tmp_path):

    path = tmp_path / "candidate.json"

    path.write_bytes(b"original")

    checksums = {
        str(path): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    }

    guard.verify_approval_snapshot(checksums)


def test_changed_approval_source_rejected(tmp_path):

    path = tmp_path / "candidate.json"

    path.write_bytes(b"original")

    checksums = {
        str(path): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    }

    path.write_bytes(b"modified")

    with pytest.raises(
        guard.ReleaseGuardError,
        match="Approval source changed",
    ):
        guard.verify_approval_snapshot(checksums)


def test_missing_approval_source_rejected(tmp_path):

    path = tmp_path / "candidate.json"

    with pytest.raises(
        guard.ReleaseGuardError,
        match="Approval source missing",
    ):
        guard.verify_approval_snapshot({
            str(path): "a" * 64
        })


def test_empty_approval_snapshot_rejected():

    with pytest.raises(
        guard.ReleaseGuardError,
        match="snapshot is empty",
    ):
        guard.verify_approval_snapshot({})
