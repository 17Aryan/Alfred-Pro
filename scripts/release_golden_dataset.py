"""Release the first approved Alfred Pro golden dataset."""

from pathlib import Path

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.integrity import validate_dataset_integrity
from alfred_pro.datasets.partitioning import validate_partitions
from alfred_pro.datasets.review import validate_reviews
from alfred_pro.datasets.versioning import (
    create_manifest,
    save_manifest,
    verify_manifest,
)
from alfred_pro.datasets.release_guard import (
    block_legacy_publication,
)

ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datasets" / "golden"
    / "batch_001_approved_v1.json"
)

MANIFEST = (
    ROOT / "datasets" / "golden"
    / "batch_001_approved_v1_manifest.json"
)


def main():
    cases = load_dataset(DATASET)

    review = validate_reviews(cases)
    integrity = validate_dataset_integrity(cases)
    partitions = validate_partitions(cases)

    if len(cases) != 10:
        raise RuntimeError(
            f"Expected 10 cases, found {len(cases)}"
        )

    if not review.is_valid:
        raise RuntimeError(
            f"Human review validation failed: {review.issues}"
        )

    if not integrity.is_valid or integrity.warning_count:
        raise RuntimeError(
            f"Dataset integrity failed: {integrity.issues}"
        )

    if not partitions.is_valid:
        raise RuntimeError(
            f"Partition leakage detected: "
            f"{partitions.leakage_issues}"
        )

    if any(case.partition.value != "golden" for case in cases):
        raise RuntimeError(
            "Approved golden release contains non-golden cases"
        )

    if MANIFEST.exists():
        print("Existing release manifest found. Verifying...")
    else:
        block_legacy_publication(
            "release_golden_dataset"
        )
        manifest = create_manifest(
            dataset_path=DATASET,
            dataset_name="alfred-golden-batch-001",
            source="Human-reviewed synthetic evaluation dataset",
            description="First approved Alfred Pro golden dataset release",
        )

        save_manifest(manifest, MANIFEST)
        print("Release manifest created.")

    if not verify_manifest(DATASET, MANIFEST):
        raise RuntimeError("Manifest verification failed")

    print(f"Dataset records: {len(cases)}")
    print(f"Approved records: {review.approved_cases}")
    print(f"Review approval rate: {review.approval_rate:.0%}")
    print(f"Integrity errors: {integrity.error_count}")
    print(f"Integrity warnings: {integrity.warning_count}")
    print("Manifest verified: True")
    print("Golden dataset release: READY")


if __name__ == "__main__":
    main()
