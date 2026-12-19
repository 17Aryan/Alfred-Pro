"""Scalable dataset validation for Alfred Pro."""

from collections import Counter
from pathlib import Path
import re

import pytest

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.integrity import (
    validate_dataset_integrity,
)
from alfred_pro.datasets.partitioning import (
    validate_partitions,
)
from alfred_pro.datasets.review import validate_reviews
from alfred_pro.datasets.schema import (
    Category,
    DatasetPartition,
    ReviewStatus,
)
from alfred_pro.datasets.versioning import verify_manifest


ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = ROOT / "datasets"

PARTITIONS = {
    partition.value for partition in DatasetPartition
}

VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")


def discover_datasets():
    """Discover active datasets, excluding backups and manifests."""

    paths = []

    for partition in sorted(PARTITIONS):
        directory = DATASET_ROOT / partition

        if not directory.exists():
            continue

        for path in sorted(directory.glob("*.json")):
            name = path.name.lower()

            if "manifest" in name:
                continue

            if "backup" in name or "empty" in name:
                continue

            paths.append(path)

    return paths


DATASET_FILES = discover_datasets()


@pytest.fixture(scope="module")
def dataset_files():
    assert DATASET_FILES, "No active dataset files found"
    return DATASET_FILES


def test_datasets_exist(dataset_files):
    assert len(dataset_files) > 0


@pytest.mark.parametrize(
    "path",
    DATASET_FILES,
    ids=lambda path: str(path.relative_to(DATASET_ROOT)),
)
def test_dataset_schema(path):
    cases = load_dataset(path)

    assert cases, f"Dataset is empty: {path}"

    for case in cases:
        assert case.test_case_id.strip()
        assert case.input_prompt or case.conversation
        assert case.evaluation_criteria
        assert case.applicable_evaluators


@pytest.mark.parametrize(
    "path",
    DATASET_FILES,
    ids=lambda path: str(path.relative_to(DATASET_ROOT)),
)
def test_dataset_version_consistency(path):
    cases = load_dataset(path)

    versions = {case.dataset_version for case in cases}

    assert len(versions) == 1
    assert all(
        VERSION_PATTERN.fullmatch(version)
        for version in versions
    )


@pytest.mark.parametrize(
    "path",
    DATASET_FILES,
    ids=lambda path: str(path.relative_to(DATASET_ROOT)),
)
def test_dataset_partition_assignment(path):
    cases = load_dataset(path)
    expected_partition = path.parent.name

    assert expected_partition in PARTITIONS

    assert all(
        case.partition.value == expected_partition
        for case in cases
    )


@pytest.mark.parametrize(
    "path",
    DATASET_FILES,
    ids=lambda path: str(path.relative_to(DATASET_ROOT)),
)
def test_dataset_integrity(path):
    cases = load_dataset(path)
    report = validate_dataset_integrity(cases)

    assert report.is_valid, report.issues
    assert report.warning_count == 0, report.issues


@pytest.mark.parametrize(
    "path",
    DATASET_FILES,
    ids=lambda path: str(path.relative_to(DATASET_ROOT)),
)
def test_dataset_categories(path):
    cases = load_dataset(path)

    supported = {category.value for category in Category}
    actual = {case.category.value for case in cases}

    assert actual
    assert actual.issubset(supported)


@pytest.mark.parametrize(
    "path",
    DATASET_FILES,
    ids=lambda path: str(path.relative_to(DATASET_ROOT)),
)
def test_dataset_review_metadata(path):
    cases = load_dataset(path)

    for case in cases:
        if case.review_status == ReviewStatus.APPROVED:
            assert case.reviewer
            assert case.reviewer.strip()


@pytest.mark.parametrize(
    "path",
    DATASET_FILES,
    ids=lambda path: str(path.relative_to(DATASET_ROOT)),
)
def test_approved_dataset_review(path):
    if "_approved_" not in path.stem:
        pytest.skip("Not an approved release")

    cases = load_dataset(path)
    report = validate_reviews(cases)

    assert report.is_valid, report.issues
    assert report.approved_cases == len(cases)


@pytest.mark.parametrize(
    "path",
    DATASET_FILES,
    ids=lambda path: str(path.relative_to(DATASET_ROOT)),
)
def test_approved_release_manifest(path):
    if "_approved_" not in path.stem:
        pytest.skip("Not an approved release")

    manifest_path = path.with_name(
        path.stem + "_manifest.json"
    )

    assert manifest_path.is_file(), (
        f"Missing release manifest: {manifest_path}"
    )

    assert verify_manifest(path, manifest_path)


def test_no_cross_partition_leakage(dataset_files):
    """Compare all active records across dataset partitions."""

    cases = []

    for path in dataset_files:
        cases.extend(load_dataset(path))

    report = validate_partitions(cases)

    assert report.is_valid, report.leakage_issues


def test_partition_coverage(dataset_files):
    partitions = {
        path.parent.name for path in dataset_files
    }

    assert partitions == PARTITIONS, (
        f"Missing partitions: {PARTITIONS - partitions}"
    )


def test_dataset_summary(dataset_files):
    """Report counts without enforcing a fixed dataset size."""

    cases = []

    for path in dataset_files:
        cases.extend(load_dataset(path))

    partition_counts = Counter(
        case.partition.value for case in cases
    )

    category_counts = Counter(
        case.category.value for case in cases
    )

    print("\nAlfred Pro Dataset Summary")
    print(f"Dataset files: {len(dataset_files)}")
    print(f"Total loaded records: {len(cases)}")
    print(f"Partition counts: {dict(partition_counts)}")
    print(f"Category counts: {dict(category_counts)}")

    assert cases
