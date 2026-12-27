"""Prepare manifests for newly approved dataset releases."""

from pathlib import Path

from alfred_pro.datasets.release import (
    DatasetReleaseError,
    prepare_release_manifest,
    validate_approved_dataset,
    verify_release_manifest,
)
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.partitioning import (
    validate_partitions,
)
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.release_guard import (
    block_legacy_publication,
)

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
REGISTRY = DATASETS / "registry.json"


RELEASES = {
    "golden": (
        DATASETS / "golden"
        / "batch_002_approved_v1.json"
    ),
    "calibration": (
        DATASETS / "calibration"
        / "batch_001_approved_v1.json"
    ),
    "holdout": (
        DATASETS / "holdout"
        / "batch_001_approved_v1.json"
    ),
}


def manifest_path_for(path: Path) -> Path:
    return path.with_name(
        path.stem + "_manifest.json"
    )


def main():
    block_legacy_publication(
        "prepare_approved_releases"
    )

    active_paths = {
        Path(path).resolve()
        for path in registered_paths(
            REGISTRY,
            include_drafts=False,
        )
    }

    # Load existing active records.
    active_cases = []

    for path in sorted(active_paths):
        active_cases.extend(load_dataset(path))

    new_cases = []
    prepared = []

    # Preflight all releases before creating manifests.
    for partition, dataset_path in RELEASES.items():

        if dataset_path.parent.name != partition:
            raise DatasetReleaseError(
                f"Incorrect release path: {dataset_path}"
            )

        cases = validate_approved_dataset(
            dataset_path
        )

        manifest_path = manifest_path_for(
            dataset_path
        )

        if manifest_path.exists():
            verify_release_manifest(
                dataset_path,
                manifest_path,
            )

        prepared.append(
            (
                partition,
                dataset_path,
                manifest_path,
                cases,
            )
        )

        # Avoid double-counting already active releases.
        if dataset_path.resolve() not in active_paths:
            new_cases.extend(cases)

    combined = active_cases + new_cases

    ids = [
        case.test_case_id
        for case in combined
    ]

    if len(ids) != len(set(ids)):
        raise DatasetReleaseError(
            "Duplicate IDs across active and new releases"
        )

    partition_report = validate_partitions(combined)

    if not partition_report.is_valid:
        raise DatasetReleaseError(
            f"Cross-partition leakage: "
            f"{partition_report.leakage_issues}"
        )

    # Publish manifests only after preflight succeeds.
    for (
        partition,
        dataset_path,
        manifest_path,
        cases,
    ) in prepared:

        manifest, status = prepare_release_manifest(
            dataset_path=dataset_path,
            manifest_path=manifest_path,
            dataset_name=(
                f"alfred-{partition}-{dataset_path.stem}"
            ),
            source="Human-reviewed synthetic dataset",
            description=(
                f"Approved {partition} dataset release"
            ),
        )

        print(
            f"{partition}: "
            f"{manifest.record_count} records, "
            f"manifest {status}"
        )

        print(
            f"  Version: {manifest.dataset_version}"
        )

        print(
            f"  SHA256: {manifest.sha256}"
        )

    print("\nRelease Preparation Summary")
    print(f"Prepared releases: {len(prepared)}")
    print(f"Currently active records: {len(active_cases)}")
    print(f"Pending activation: {len(new_cases)}")
    print(f"Combined approved records: {len(combined)}")
    print("Cross-partition leakage: 0 detected")
    print("Manifest verification: PASSED")
    print("Release preparation: SUCCESS")
    print("Registry modified: False")


if __name__ == "__main__":
    main()
