"""Reusable integration fixtures for dataset lifecycle testing."""

import json
from pathlib import Path

import pytest

from alfred_pro.datasets.approval import (
    ReviewDecisions,
    approve_cases,
    save_approved_release,
)
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.promotion import PromotionSpec
from alfred_pro.datasets.release import (
    prepare_release_manifest,
)


def build_draft_record(
    case_id,
    partition,
    prompt,
    reference,
):
    """Build a synthetic draft record for integration testing."""

    return {
        "test_case_id": case_id,
        "input_prompt": prompt,
        "reference_response": reference,
        "expected_facts": [reference],
        "evaluation_criteria": [
            "Return the correct answer"
        ],
        "applicable_evaluators": [
            "exact_match"
        ],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic integration test fixture",
        "partition": partition,
        "review_status": "draft",
        "reviewer": None,
    }


def create_test_release(
    root: Path,
    partition: str,
    batch_name: str,
    records: list[dict],
):
    """Execute the real draft-to-approved release lifecycle."""

    directory = root / partition

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    draft = directory / (
        f"{batch_name}_draft.json"
    )

    approved = directory / (
        f"{batch_name}_approved_v1.json"
    )

    manifest = directory / (
        f"{batch_name}_approved_v1_manifest.json"
    )

    # These are isolated pytest fixture files.
    # Exclusive creation prevents accidental replacement.
    with draft.open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(
            records,
            file,
            indent=2,
        )

    cases = load_dataset(draft)

    # Synthetic review metadata is used only for testing.
    reviews = ReviewDecisions.model_validate({
        "reviewer": "Synthetic Integration Reviewer",
        "decisions": [
            {
                "test_case_id": case.test_case_id,
                "decision": "approved",
            }
            for case in cases
        ],
    })

    approved_cases = approve_cases(
        cases,
        reviews,
    )

    save_approved_release(
        approved,
        approved_cases,
    )

    prepare_release_manifest(
        dataset_path=approved,
        manifest_path=manifest,
        dataset_name=f"test-{partition}-{batch_name}",
        source="Synthetic integration fixture",
        description="End-to-end release testing",
    )

    return PromotionSpec(
        partition=partition,
        draft=draft.relative_to(root).as_posix(),
        approved=approved.relative_to(root).as_posix(),
        manifest=manifest.relative_to(root).as_posix(),
    )


@pytest.fixture
def registry_e2e_environment(tmp_path):
    """Build a complete isolated dataset registry environment."""

    root = tmp_path / "datasets"

    root.mkdir()

    # Create one previously approved golden release.
    existing = create_test_release(
        root,
        "golden",
        "existing",
        [
            build_draft_record(
                "AP-FACT-001",
                "golden",
                "What is 2 + 2?",
                "4",
            )
        ],
    )

    scenarios = {
        "golden": [
            build_draft_record(
                "AP-FACT-002",
                "golden",
                "What is 5 multiplied by 3?",
                "15",
            )
        ],
        "calibration": [
            build_draft_record(
                "AP-CAL-001",
                "calibration",
                "What is the square of 6?",
                "36",
            )
        ],
        "holdout": [
            build_draft_record(
                "AP-HOLD-001",
                "holdout",
                "What is 50 minus 17?",
                "33",
            )
        ],
    }

    promotions = [
        create_test_release(
            root,
            partition,
            "batch_001",
            records,
        )
        for partition, records in scenarios.items()
    ]

    registry = root / "registry.json"

    registry_data = {
        "schema_version": "1.0.0",
        "active": {
            "golden": [
                {
                    "path": existing.approved,
                    "manifest": existing.manifest,
                    "version": "1.0.0",
                }
            ],
            "calibration": [],
            "holdout": [],
        },
        "drafts": {
            partition: [
                spec.draft
                for spec in promotions
                if spec.partition == partition
            ]
            for partition in scenarios
        },
        "archived": [
            existing.draft
        ],
    }

    with registry.open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(
            registry_data,
            file,
            indent=2,
        )

    return {
        "root": root,
        "registry": registry,
        "promotions": promotions,
        "existing": existing,
        "original_registry": registry_data,
        "expected_active_cases": (
            1 + sum(
                len(records)
                for records in scenarios.values()
            )
        ),
        "expected_partition_counts": {
            "golden": 1 + len(scenarios["golden"]),
            "calibration": len(
                scenarios["calibration"]
            ),
            "holdout": len(scenarios["holdout"]),
        },
    }
