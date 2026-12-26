"""Tests for safe dataset registry promotion."""

import json
from dataclasses import replace

import pytest

from alfred_pro.datasets.promotion import (
    DatasetPromotionError,
    PromotionSpec,
    build_promotion,
)
from alfred_pro.datasets.release import (
    prepare_release_manifest,
)


@pytest.fixture
def promotion_fixture(tmp_path):
    root = tmp_path / "datasets"
    golden = root / "golden"
    golden.mkdir(parents=True)

    draft = golden / "batch_draft.json"
    approved = golden / "batch_approved_v1.json"
    manifest = golden / "batch_approved_v1_manifest.json"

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
        "review_status": "draft",
        "reviewer": None,
    }

    draft.write_text(
        json.dumps([record]),
        encoding="utf-8",
    )

    approved_record = {
        **record,
        "review_status": "approved",
        "reviewer": "Test Reviewer",
    }

    approved.write_text(
        json.dumps([approved_record]),
        encoding="utf-8",
    )

    prepare_release_manifest(
        dataset_path=approved,
        manifest_path=manifest,
        dataset_name="test-promotion",
        source="Synthetic fixture",
        description="Promotion test release",
    )

    registry = root / "registry.json"

    registry.write_text(
        json.dumps({
            "schema_version": "1.0.0",
            "active": {
                "golden": [],
                "calibration": [],
                "holdout": [],
            },
            "drafts": {
                "golden": ["golden/batch_draft.json"],
                "calibration": [],
                "holdout": [],
            },
            "archived": [],
        }),
        encoding="utf-8",
    )

    spec = PromotionSpec(
        partition="golden",
        draft="golden/batch_draft.json",
        approved="golden/batch_approved_v1.json",
        manifest=(
            "golden/batch_approved_v1_manifest.json"
        ),
    )

    return registry, spec


def test_valid_promotion(promotion_fixture):
    registry, spec = promotion_fixture

    result = build_promotion(registry, [spec])

    assert result.changed
    assert result.promoted_releases == 1
    assert result.active_cases == 1

    assert result.registry["active"]["golden"][0][
        "path"
    ] == spec.approved


def test_original_registry_unchanged(
    promotion_fixture,
):
    registry, spec = promotion_fixture

    original = registry.read_bytes()

    build_promotion(registry, [spec])

    assert registry.read_bytes() == original


def test_draft_entry_archived(promotion_fixture):
    registry, spec = promotion_fixture

    result = build_promotion(registry, [spec])

    assert spec.draft not in (
        result.registry["drafts"]["golden"]
    )

    assert spec.draft in result.registry["archived"]

    assert (registry.parent / spec.draft).is_file()


def test_repeated_preview_is_consistent(
    promotion_fixture,
):
    registry, spec = promotion_fixture

    first = build_promotion(registry, [spec])
    second = build_promotion(registry, [spec])

    assert first.registry == second.registry
    assert first.active_cases == second.active_cases


def test_already_promoted_release_is_idempotent(
    promotion_fixture,
):
    registry, spec = promotion_fixture

    first = build_promotion(registry, [spec])

    # Simulate a completed promotion in the test fixture.
    registry.write_text(
        json.dumps(first.registry),
        encoding="utf-8",
    )

    second = build_promotion(registry, [spec])

    assert not second.changed
    assert second.promoted_releases == 0
    assert second.registry == first.registry


def test_missing_manifest_blocks_promotion(
    promotion_fixture,
):
    registry, spec = promotion_fixture

    original = registry.read_bytes()

    (registry.parent / spec.manifest).unlink()

    with pytest.raises(DatasetPromotionError):
        build_promotion(registry, [spec])

    assert registry.read_bytes() == original


def test_tampered_release_blocks_promotion(
    promotion_fixture,
):
    registry, spec = promotion_fixture

    approved = registry.parent / spec.approved

    with approved.open("a", encoding="utf-8") as file:
        file.write("\n")

    with pytest.raises(DatasetPromotionError):
        build_promotion(registry, [spec])


def test_modified_draft_blocks_promotion(
    promotion_fixture,
):
    registry, spec = promotion_fixture

    draft = registry.parent / spec.draft

    records = json.loads(
        draft.read_text(encoding="utf-8")
    )

    records[0]["reference_response"] = "5"

    draft.write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    with pytest.raises(
        DatasetPromotionError,
        match="differs",
    ):
        build_promotion(registry, [spec])


def test_duplicate_promotion_rejected(
    promotion_fixture,
):
    registry, spec = promotion_fixture

    with pytest.raises(
        DatasetPromotionError,
        match="Duplicate promotion",
    ):
        build_promotion(
            registry,
            [spec, spec],
        )


def test_unsafe_path_rejected(promotion_fixture):
    registry, spec = promotion_fixture

    invalid = replace(
        spec,
        approved="../outside.json",
    )

    with pytest.raises(DatasetPromotionError):
        build_promotion(registry, [invalid])


def test_wrong_partition_rejected(
    promotion_fixture,
):
    registry, spec = promotion_fixture

    invalid = replace(
        spec,
        partition="holdout",
    )

    with pytest.raises(DatasetPromotionError):
        build_promotion(registry, [invalid])


def test_empty_promotion_rejected(
    promotion_fixture,
):
    registry, _ = promotion_fixture

    with pytest.raises(
        DatasetPromotionError,
        match="No promotions",
    ):
        build_promotion(registry, [])


def test_preview_files_cleaned(promotion_fixture):
    registry, spec = promotion_fixture

    build_promotion(registry, [spec])

    assert not list(
        registry.parent.glob(
            ".registry_preview_*.json"
        )
    )


def test_duplicate_active_case_blocks_promotion(
    promotion_fixture,
):
    registry, spec = promotion_fixture

    root = registry.parent

    other = root / "golden" / "existing_approved.json"
    other_manifest = root / "golden" / (
        "existing_approved_manifest.json"
    )

    other.write_bytes(
        (root / spec.approved).read_bytes()
    )

    prepare_release_manifest(
        dataset_path=other,
        manifest_path=other_manifest,
        dataset_name="existing-release",
        source="Synthetic fixture",
        description="Duplicate ID test",
    )

    data = json.loads(
        registry.read_text(encoding="utf-8")
    )

    data["active"]["golden"].append({
        "path": "golden/existing_approved.json",
        "manifest": (
            "golden/existing_approved_manifest.json"
        ),
        "version": "1.0.0",
    })

    registry.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    original = registry.read_bytes()

    with pytest.raises(DatasetPromotionError):
        build_promotion(registry, [spec])

    assert registry.read_bytes() == original
