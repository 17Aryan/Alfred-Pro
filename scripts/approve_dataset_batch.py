"""Approve reviewed Phase 2.11 dataset batches."""

from pathlib import Path

from alfred_pro.datasets.approval import (
    DatasetApprovalError,
    approve_cases,
    load_review_decisions,
    save_approved_release,
    verify_existing_release,
)
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.partitioning import validate_partitions
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.review import validate_reviews
from alfred_pro.datasets.release_guard import (
    block_legacy_publication,
)

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"

REGISTRY = DATASETS / "registry.json"

REVIEW_FILE = (
    DATASETS / "reviews" / "batch_002_review.json"
)

BATCHES = {
    "golden": (
        DATASETS / "golden" / "batch_002_draft.json",
        DATASETS / "golden" / "batch_002_approved_v1.json",
    ),
    "calibration": (
        DATASETS / "calibration" / "batch_001_draft.json",
        DATASETS / "calibration" / "batch_001_approved_v1.json",
    ),
    "holdout": (
        DATASETS / "holdout" / "batch_001_draft.json",
        DATASETS / "holdout" / "batch_001_approved_v1.json",
    ),
}


def main():

    block_legacy_publication(
        "approve_dataset_batch"
    )

    reviews = load_review_decisions(REVIEW_FILE)

    registered = {
        Path(path).resolve()
        for path in registered_paths(
            REGISTRY,
            include_drafts=True,
        )
    }

    drafts = []

    for partition, (source, target) in BATCHES.items():
        if source.resolve() not in registered:
            raise DatasetApprovalError(
                f"Draft is not registered: {source}"
            )

        cases = load_dataset(source)

        if any(
            case.partition.value != partition
            for case in cases
        ):
            raise DatasetApprovalError(
                f"Incorrect partition in {source}"
            )

        drafts.extend(cases)

    approved = approve_cases(drafts, reviews)

    # Include existing active releases in leakage checks.
    active_cases = []

    for path in registered_paths(
        REGISTRY,
        include_drafts=False,
    ):
        active_cases.extend(load_dataset(path))

    combined = active_cases + approved

    ids = [case.test_case_id for case in combined]

    if len(ids) != len(set(ids)):
        raise DatasetApprovalError(
            "Duplicate IDs across active and new releases"
        )

    partition_report = validate_partitions(combined)

    if not partition_report.is_valid:
        raise DatasetApprovalError(
            f"Cross-partition leakage: "
            f"{partition_report.leakage_issues}"
        )

    review_report = validate_reviews(approved)

    if not review_report.is_valid:
        raise DatasetApprovalError(
            f"Review validation failed: "
            f"{review_report.issues}"
        )

    outputs = []

    # Preflight every output before publishing any.
    for partition, (_, target) in BATCHES.items():
        subset = [
            case for case in approved
            if case.partition.value == partition
        ]

        if not subset:
            raise DatasetApprovalError(
                f"No approved cases for {partition}"
            )

        verify_existing_release(target, subset)

        outputs.append(
            (partition, target, subset)
        )

    # Publish only after all validation succeeds.
    for partition, target, subset in outputs:
        result = save_approved_release(
            target,
            subset,
        )

        print(
            f"{partition}: {len(subset)} "
            f"approved records ({result})"
        )

    print("\nDataset Approval Summary")
    print(f"Reviewer: {reviews.reviewer}")
    print(f"Draft records reviewed: {len(drafts)}")
    print(f"New approved records: {len(approved)}")
    print(f"Total approved collection: {len(combined)}")
    print("Review validation: PASSED")
    print("Cross-partition leakage: 0 detected")
    print("Original drafts preserved: True")
    print("Dataset approval: SUCCESS")
    print("Registry activation: PENDING")


if __name__ == "__main__":
    main()
