"""Tests for dataset activation orchestration."""

import json

import pytest

from alfred_pro.datasets import activation
from alfred_pro.datasets.promotion import (
    PromotionResult,
    PromotionSpec,
    DatasetPromotionError,
)
from alfred_pro.datasets.registry_store import (
    RegistryConflictError,
    RegistryUpdateResult,
    RegistryUpdateError,
    read_registry_snapshot,
)


@pytest.fixture
def activation_fixture(tmp_path, monkeypatch):
    registry = tmp_path / "registry.json"

    original = {
        "schema_version": "1.0.0",
        "active": {
            "golden": [],
            "calibration": [],
            "holdout": [],
        },
        "drafts": {
            "golden": ["golden/draft.json"],
            "calibration": [],
            "holdout": [],
        },
        "archived": [],
    }

    proposed = {
        "schema_version": "1.0.0",
        "active": {
            "golden": [{
                "path": "golden/approved.json",
                "manifest": (
                    "golden/approved_manifest.json"
                ),
                "version": "1.0.0",
            }],
            "calibration": [],
            "holdout": [],
        },
        "drafts": {
            "golden": [],
            "calibration": [],
            "holdout": [],
        },
        "archived": ["golden/draft.json"],
    }

    registry.write_text(
        json.dumps(original),
        encoding="utf-8",
    )

    spec = PromotionSpec(
        partition="golden",
        draft="golden/draft.json",
        approved="golden/approved.json",
        manifest="golden/approved_manifest.json",
    )

    def mock_promotion(path, promotions):
        return PromotionResult(
            registry=proposed,
            changed=True,
            promoted_releases=1,
            active_cases=1,
            partition_counts={
                "golden": 1,
                "calibration": 0,
                "holdout": 0,
            },
        )

    monkeypatch.setattr(
        activation,
        "build_promotion",
        mock_promotion,
    )

    return registry, spec, proposed


def test_preview_does_not_modify_registry(
    activation_fixture,
):
    registry, spec, _ = activation_fixture

    original = registry.read_bytes()

    result = activation.activate_releases(
        registry,
        [spec],
    )

    assert result.mode == "preview"
    assert result.success
    assert not result.registry_modified
    assert result.changes_required

    assert registry.read_bytes() == original


def test_preview_never_calls_publication(
    activation_fixture,
    monkeypatch,
):
    registry, spec, _ = activation_fixture

    def unexpected_publication(*args, **kwargs):
        pytest.fail(
            "Preview must not publish registry"
        )

    monkeypatch.setattr(
        activation,
        "publish_registry",
        unexpected_publication,
    )

    activation.activate_releases(
        registry,
        [spec],
        apply=False,
    )


def test_preview_returns_expected_counts(
    activation_fixture,
):
    registry, spec, _ = activation_fixture

    result = activation.activate_releases(
        registry,
        [spec],
    )

    assert result.active_cases == 1
    assert result.promoted_releases == 1
    assert result.partition_counts["golden"] == 1


def test_apply_delegates_to_registry_storage(
    activation_fixture,
    monkeypatch,
):
    registry, spec, proposed = activation_fixture

    snapshot = read_registry_snapshot(
        registry
    )

    def mock_publish(
        registry_path,
        proposal,
        expected_sha256,
    ):
        assert registry_path == registry.resolve()
        assert proposal == proposed
        assert expected_sha256 == snapshot.sha256

        return RegistryUpdateResult(
            changed=True,
            previous_sha256=snapshot.sha256,
            current_sha256="a" * 64,
            backup_path=(
                registry.parent / "backup.json"
            ),
            active_cases=1,
            partition_counts={
                "golden": 1,
                "calibration": 0,
                "holdout": 0,
            },
        )

    monkeypatch.setattr(
        activation,
        "publish_registry",
        mock_publish,
    )

    result = activation.activate_releases(
        registry,
        [spec],
        apply=True,
    )

    assert result.mode == "apply"
    assert result.registry_modified
    assert result.promoted_releases == 1
    assert result.backup_path is not None


def test_stale_preview_fingerprint_rejected(
    activation_fixture,
):
    registry, spec, _ = activation_fixture

    original = registry.read_bytes()

    with pytest.raises(
        RegistryConflictError,
        match="expected preview revision",
    ):
        activation.activate_releases(
            registry,
            [spec],
            apply=True,
            expected_sha256="invalid-hash",
        )

    assert registry.read_bytes() == original


def test_registry_change_during_promotion_rejected(
    activation_fixture,
    monkeypatch,
):
    registry, spec, proposed = activation_fixture

    def modify_registry(path, promotions):
        with path.open(
            "a", encoding="utf-8"
        ) as file:
            file.write("\n")

        return PromotionResult(
            registry=proposed,
            changed=True,
            promoted_releases=1,
            active_cases=1,
            partition_counts={"golden": 1},
        )

    monkeypatch.setattr(
        activation,
        "build_promotion",
        modify_registry,
    )

    with pytest.raises(
        RegistryConflictError,
        match="changed during promotion",
    ):
        activation.activate_releases(
            registry,
            [spec],
        )


def test_invalid_promotion_blocks_activation(
    activation_fixture,
    monkeypatch,
):
    registry, spec, _ = activation_fixture

    original = registry.read_bytes()

    def reject(*args, **kwargs):
        raise DatasetPromotionError(
            "Invalid release manifest"
        )

    monkeypatch.setattr(
        activation,
        "build_promotion",
        reject,
    )

    with pytest.raises(
        DatasetPromotionError,
        match="Invalid release manifest",
    ):
        activation.activate_releases(
            registry,
            [spec],
            apply=True,
        )

    assert registry.read_bytes() == original


def test_storage_failure_is_propagated(
    activation_fixture,
    monkeypatch,
):
    registry, spec, _ = activation_fixture

    def fail_publication(*args, **kwargs):
        raise RegistryUpdateError(
            "Publication failed"
        )

    monkeypatch.setattr(
        activation,
        "publish_registry",
        fail_publication,
    )

    with pytest.raises(
        RegistryUpdateError,
        match="Publication failed",
    ):
        activation.activate_releases(
            registry,
            [spec],
            apply=True,
        )


def test_already_active_release_is_noop(
    activation_fixture,
    monkeypatch,
):
    registry, spec, proposed = activation_fixture

    snapshot = read_registry_snapshot(
        registry
    )

    monkeypatch.setattr(
        activation,
        "build_promotion",
        lambda *args, **kwargs: PromotionResult(
            registry=proposed,
            changed=False,
            promoted_releases=0,
            active_cases=1,
            partition_counts={"golden": 1},
        ),
    )

    monkeypatch.setattr(
        activation,
        "publish_registry",
        lambda *args, **kwargs: RegistryUpdateResult(
            changed=False,
            previous_sha256=snapshot.sha256,
            current_sha256=snapshot.sha256,
            backup_path=None,
            active_cases=1,
            partition_counts={"golden": 1},
        ),
    )

    result = activation.activate_releases(
        registry,
        [spec],
        apply=True,
    )

    assert not result.registry_modified
    assert not result.changes_required
    assert result.promoted_releases == 0
    assert result.backup_path is None


def test_activation_result_is_json_serializable(
    activation_fixture,
):
    registry, spec, _ = activation_fixture

    result = activation.activate_releases(
        registry,
        [spec],
    )

    serialized = json.dumps(
        result.to_dict()
    )

    restored = json.loads(serialized)

    assert restored["success"] is True
    assert restored["mode"] == "preview"
    assert restored["registry_modified"] is False
