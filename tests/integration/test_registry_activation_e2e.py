"""End-to-end tests for approved dataset registry activation."""

import json

import pytest

from alfred_pro.datasets.activation import (
    activate_releases,
)
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.promotion import (
    DatasetPromotionError,
)
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.readiness import (
    check_release_readiness,
)
from alfred_pro.datasets.registry_store import (
    RegistryConflictError,
    RegistryUpdateError,
    read_registry_snapshot,
)
from alfred_pro.datasets import registry_store


def activate_environment(environment, **kwargs):
    """Run activation using the isolated integration environment."""

    return activate_releases(
        registry_path=environment["registry"],
        promotions=environment["promotions"],
        **kwargs,
    )


def test_real_preview_preserves_registry(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    original = env["registry"].read_bytes()

    result = activate_environment(env)

    assert result.success
    assert result.mode == "preview"
    assert result.changes_required
    assert not result.registry_modified

    assert result.active_cases == (
        env["expected_active_cases"]
    )

    assert env["registry"].read_bytes() == original


def test_real_activation_publishes_registry(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    preview = activate_environment(env)

    result = activate_environment(
        env,
        apply=True,
        expected_sha256=preview.previous_sha256,
    )

    assert result.success
    assert result.registry_modified

    assert result.promoted_releases == len(
        env["promotions"]
    )

    assert result.active_cases == (
        env["expected_active_cases"]
    )

    assert result.partition_counts == (
        env["expected_partition_counts"]
    )


def test_all_active_records_are_approved(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    activate_environment(
        env,
        apply=True,
    )

    paths = registered_paths(
        env["registry"],
        include_drafts=False,
    )

    cases = [
        case
        for path in paths
        for case in load_dataset(path)
    ]

    assert len(cases) == (
        env["expected_active_cases"]
    )

    assert all(
        case.review_status.value == "approved"
        and case.reviewer
        for case in cases
    )


def test_superseded_drafts_are_archived(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    activate_environment(
        env,
        apply=True,
    )

    registry = json.loads(
        env["registry"].read_text(
            encoding="utf-8"
        )
    )

    for spec in env["promotions"]:
        assert spec.draft in registry["archived"]

        assert spec.draft not in (
            registry["drafts"][spec.partition]
        )

        # Archival must not delete the original file.
        assert (
            env["root"] / spec.draft
        ).is_file()


def test_original_active_release_is_preserved(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    original = env["existing"]

    dataset_path = (
        env["root"] / original.approved
    )

    manifest_path = (
        env["root"] / original.manifest
    )

    dataset_bytes = dataset_path.read_bytes()
    manifest_bytes = manifest_path.read_bytes()

    activate_environment(
        env,
        apply=True,
    )

    paths = registered_paths(
        env["registry"],
        include_drafts=False,
    )

    assert dataset_path.resolve() in {
        path.resolve()
        for path in paths
    }

    assert dataset_path.read_bytes() == dataset_bytes
    assert manifest_path.read_bytes() == manifest_bytes


def test_real_revision_backup_is_exact(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    original = read_registry_snapshot(
        env["registry"]
    )

    result = activate_environment(
        env,
        apply=True,
    )

    assert result.backup_path is not None

    from pathlib import Path

    backup = Path(result.backup_path)

    assert backup.is_file()

    assert backup.read_bytes() == original.content

    assert result.previous_sha256 == original.sha256

    assert result.current_sha256 != original.sha256


def test_repeated_real_activation_is_idempotent(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    first = activate_environment(
        env,
        apply=True,
    )

    activated_bytes = env["registry"].read_bytes()

    second = activate_environment(
        env,
        apply=True,
    )

    assert first.registry_modified
    assert not second.registry_modified
    assert not second.changes_required

    assert second.promoted_releases == 0
    assert second.backup_path is None

    assert first.active_cases == second.active_cases

    assert (
        env["registry"].read_bytes()
        == activated_bytes
    )

    history = env["root"] / "registry_history"

    assert len(
        list(history.glob("registry_*.json"))
    ) == 1


def test_tampered_release_blocks_real_activation(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    original = env["registry"].read_bytes()

    spec = env["promotions"][0]

    dataset = env["root"] / spec.approved

    with dataset.open(
        "a", encoding="utf-8"
    ) as file:
        file.write("\n")

    with pytest.raises(DatasetPromotionError):
        activate_environment(
            env,
            apply=True,
        )

    assert env["registry"].read_bytes() == original


def test_missing_manifest_blocks_real_activation(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    original = env["registry"].read_bytes()

    spec = env["promotions"][0]

    (env["root"] / spec.manifest).unlink()

    with pytest.raises(DatasetPromotionError):
        activate_environment(
            env,
            apply=True,
        )

    assert env["registry"].read_bytes() == original


def test_stale_preview_blocks_real_activation(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    preview = activate_environment(env)

    with env["registry"].open(
        "a", encoding="utf-8"
    ) as file:
        file.write("\n")

    modified = env["registry"].read_bytes()

    with pytest.raises(RegistryConflictError):
        activate_environment(
            env,
            apply=True,
            expected_sha256=preview.previous_sha256,
        )

    assert env["registry"].read_bytes() == modified


def test_integrated_rollback_restores_registry(
    registry_e2e_environment,
    monkeypatch,
):
    env = registry_e2e_environment

    original = read_registry_snapshot(
        env["registry"]
    )

    def fail_post_publication(*args, **kwargs):
        raise RuntimeError(
            "Injected post-publication failure"
        )

    # Inject only the failure condition.
    # Promotion, publication and rollback remain real.
    monkeypatch.setattr(
        registry_store,
        "verify_published_registry",
        fail_post_publication,
    )

    with pytest.raises(
        RegistryUpdateError,
        match="Original registry restored",
    ):
        activate_environment(
            env,
            apply=True,
        )

    restored = read_registry_snapshot(
        env["registry"]
    )

    assert restored.content == original.content
    assert restored.sha256 == original.sha256


def test_activated_collection_passes_mvp_readiness(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    activate_environment(
        env,
        apply=True,
    )

    report = check_release_readiness(
        env["registry"],
        profile="mvp",
    )

    assert report.ready
    assert not report.errors

    assert report.approved_cases == (
        env["expected_active_cases"]
    )


def test_incomplete_collection_blocks_full_readiness(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    activate_environment(
        env,
        apply=True,
    )

    report = check_release_readiness(
        env["registry"],
        profile="phase2_full",
    )

    assert not report.ready

    assert any(
        "100 approved cases" in error
        for error in report.errors
    )


def test_activation_cleans_temporary_artifacts(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    activate_environment(
        env,
        apply=True,
    )

    assert not list(
        env["root"].rglob("*.tmp")
    )

    assert not list(
        env["root"].rglob(
            ".registry_preview_*.json"
        )
    )

    assert not list(
        env["root"].rglob("*.lock")
    )


def test_activated_registry_excludes_archived_drafts(
    registry_e2e_environment,
):
    env = registry_e2e_environment

    activate_environment(
        env,
        apply=True,
    )

    active = {
        path.resolve()
        for path in registered_paths(
            env["registry"],
            include_drafts=False,
        )
    }

    selected = {
        path.resolve()
        for path in registered_paths(
            env["registry"],
            include_drafts=True,
        )
    }

    # No staged drafts remain in this controlled fixture.
    assert active == selected

    for spec in env["promotions"]:
        assert (
            env["root"] / spec.draft
        ).resolve() not in selected
