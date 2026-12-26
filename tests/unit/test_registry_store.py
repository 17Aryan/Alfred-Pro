"""Tests for atomic registry updates and rollback protection."""

import json

import pytest

from alfred_pro.datasets import registry_store as store


@pytest.fixture
def registry_fixture(tmp_path, monkeypatch):
    registry = tmp_path / "registry.json"

    original = {
        "schema_version": "1.0.0",
        "active": {
            "golden": [],
            "calibration": [],
            "holdout": [],
        },
        "drafts": {
            "golden": [
                "golden/batch_draft.json"
            ],
            "calibration": [],
            "holdout": [],
        },
        "archived": [],
    }

    proposal = {
        "schema_version": "1.0.0",
        "active": {
            "golden": [
                {
                    "path": "golden/approved.json",
                    "manifest": (
                        "golden/approved_manifest.json"
                    ),
                    "version": "1.0.0",
                }
            ],
            "calibration": [],
            "holdout": [],
        },
        "drafts": {
            "golden": [],
            "calibration": [],
            "holdout": [],
        },
        "archived": [
            "golden/batch_draft.json"
        ],
    }

    registry.write_text(
        json.dumps(original, indent=2),
        encoding="utf-8",
    )

    def mock_validate(path, data):
        active = len(
            data["active"]["golden"]
        )

        return active, {
            "golden": active,
            "calibration": 0,
            "holdout": 0,
        }

    monkeypatch.setattr(
        store,
        "validate_registry_proposal",
        mock_validate,
    )

    return registry, original, proposal


def test_registry_fingerprint_is_deterministic(
    registry_fixture,
):
    registry, _, _ = registry_fixture

    first = store.read_registry_snapshot(
        registry
    )

    second = store.read_registry_snapshot(
        registry
    )

    assert first.sha256 == second.sha256
    assert len(first.sha256) == 64


def test_successful_registry_publication(
    registry_fixture,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    result = store.publish_registry(
        registry,
        proposal,
        snapshot.sha256,
    )

    assert result.changed

    assert json.loads(
        registry.read_text(encoding="utf-8")
    ) == proposal

    assert result.active_cases == 1

    assert (
        result.current_sha256
        != result.previous_sha256
    )


def test_original_revision_is_preserved(
    registry_fixture,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    result = store.publish_registry(
        registry,
        proposal,
        snapshot.sha256,
    )

    assert result.backup_path.is_file()

    assert (
        result.backup_path.read_bytes()
        == snapshot.content
    )


def test_repeated_publication_is_idempotent(
    registry_fixture,
):
    registry, _, proposal = registry_fixture

    first_snapshot = store.read_registry_snapshot(
        registry
    )

    store.publish_registry(
        registry,
        proposal,
        first_snapshot.sha256,
    )

    current = store.read_registry_snapshot(
        registry
    )

    result = store.publish_registry(
        registry,
        proposal,
        current.sha256,
    )

    assert not result.changed
    assert result.backup_path is None

    assert (
        registry.read_bytes()
        == current.content
    )

    history = registry.parent / "registry_history"

    assert len(
        list(history.glob("registry_*.json"))
    ) == 1


def test_unchanged_registry_creates_no_backup(
    registry_fixture,
):
    registry, original, _ = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    result = store.publish_registry(
        registry,
        original,
        snapshot.sha256,
    )

    assert not result.changed
    assert result.backup_path is None

    assert not (
        registry.parent / "registry_history"
    ).exists()


def test_stale_fingerprint_rejected(
    registry_fixture,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    with registry.open(
        "a", encoding="utf-8"
    ) as file:
        file.write("\n")

    modified = registry.read_bytes()

    with pytest.raises(
        store.RegistryConflictError,
        match="changed after",
    ):
        store.publish_registry(
            registry,
            proposal,
            snapshot.sha256,
        )

    assert registry.read_bytes() == modified


def test_existing_writer_lock_rejected(
    registry_fixture,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    lock = registry.with_name(
        registry.name + ".lock"
    )

    lock.write_text(
        "another writer",
        encoding="utf-8",
    )

    with pytest.raises(
        store.RegistryLockedError,
    ):
        store.publish_registry(
            registry,
            proposal,
            snapshot.sha256,
        )

    assert lock.exists()
    assert registry.read_bytes() == snapshot.content


def test_invalid_proposal_preserves_registry(
    registry_fixture,
    monkeypatch,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    def reject(*args, **kwargs):
        raise ValueError(
            "Invalid registry proposal"
        )

    monkeypatch.setattr(
        store,
        "validate_registry_proposal",
        reject,
    )

    with pytest.raises(
        store.RegistryUpdateError,
        match="proposal rejected",
    ):
        store.publish_registry(
            registry,
            proposal,
            snapshot.sha256,
        )

    assert registry.read_bytes() == snapshot.content

    assert not (
        registry.parent / "registry_history"
    ).exists()


def test_existing_identical_backup_is_reused(
    registry_fixture,
):
    registry, _, _ = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    first = store.preserve_registry_backup(
        registry,
        snapshot,
    )

    second = store.preserve_registry_backup(
        registry,
        snapshot,
    )

    assert first == second

    assert (
        second.read_bytes()
        == snapshot.content
    )


def test_conflicting_backup_not_overwritten(
    registry_fixture,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    history = registry.parent / "registry_history"

    history.mkdir()

    backup = history / (
        f"registry_{snapshot.sha256}.json"
    )

    backup.write_bytes(b"conflicting content")

    with pytest.raises(
        store.RegistryUpdateError,
        match="Conflicting registry backup",
    ):
        store.publish_registry(
            registry,
            proposal,
            snapshot.sha256,
        )

    assert backup.read_bytes() == b"conflicting content"

    assert registry.read_bytes() == snapshot.content


def test_atomic_replace_failure_preserves_registry(
    registry_fixture,
    monkeypatch,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    def fail_replace(*args, **kwargs):
        raise OSError(
            "Simulated replacement failure"
        )

    monkeypatch.setattr(
        store.os,
        "replace",
        fail_replace,
    )

    with pytest.raises(
        store.RegistryUpdateError,
        match="publication failed",
    ):
        store.publish_registry(
            registry,
            proposal,
            snapshot.sha256,
        )

    assert registry.read_bytes() == snapshot.content


def test_post_publication_failure_rolls_back(
    registry_fixture,
    monkeypatch,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    def fail_verification(*args, **kwargs):
        raise ValueError(
            "Simulated verification failure"
        )

    monkeypatch.setattr(
        store,
        "verify_published_registry",
        fail_verification,
    )

    with pytest.raises(
        store.RegistryUpdateError,
        match="Original registry restored",
    ):
        store.publish_registry(
            registry,
            proposal,
            snapshot.sha256,
        )

    restored = store.read_registry_snapshot(
        registry
    )

    assert restored.content == snapshot.content
    assert restored.sha256 == snapshot.sha256


def test_external_edit_prevents_unsafe_rollback(
    registry_fixture,
    monkeypatch,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    external_content = b'{"external_edit": true}'

    def external_edit_then_fail(path, content):
        path.write_bytes(external_content)

        raise ValueError(
            "Registry modified externally"
        )

    monkeypatch.setattr(
        store,
        "verify_published_registry",
        external_edit_then_fail,
    )

    with pytest.raises(
        store.RegistryUpdateError,
        match="Automatic rollback could not",
    ):
        store.publish_registry(
            registry,
            proposal,
            snapshot.sha256,
        )

    assert registry.read_bytes() == external_content

    backup = (
        registry.parent
        / "registry_history"
        / f"registry_{snapshot.sha256}.json"
    )

    assert backup.read_bytes() == snapshot.content


def test_lock_released_after_failure(
    registry_fixture,
    monkeypatch,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    def reject(*args, **kwargs):
        raise ValueError("Rejected proposal")

    monkeypatch.setattr(
        store,
        "validate_registry_proposal",
        reject,
    )

    with pytest.raises(
        store.RegistryUpdateError
    ):
        store.publish_registry(
            registry,
            proposal,
            snapshot.sha256,
        )

    assert not registry.with_name(
        registry.name + ".lock"
    ).exists()


def test_temporary_files_cleaned(
    registry_fixture,
):
    registry, _, proposal = registry_fixture

    snapshot = store.read_registry_snapshot(
        registry
    )

    store.publish_registry(
        registry,
        proposal,
        snapshot.sha256,
    )

    assert not list(
        registry.parent.rglob("*.tmp")
    )

    assert not registry.with_name(
        registry.name + ".lock"
    ).exists()


def test_invalid_registry_rejected(tmp_path):
    registry = tmp_path / "registry.json"

    registry.write_text(
        "",
        encoding="utf-8",
    )

    with pytest.raises(
        store.RegistryUpdateError,
        match="Unable to read registry",
    ):
        store.read_registry_snapshot(registry)
