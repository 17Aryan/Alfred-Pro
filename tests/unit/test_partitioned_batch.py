"""Validate partitioned draft batches dynamically."""

from pathlib import Path

import pytest

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.integrity import validate_dataset_integrity
from alfred_pro.datasets.partitioning import validate_partitions
from alfred_pro.datasets.schema import ReviewStatus


ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"

FILES = {
    "golden": DATASETS / "golden" / "batch_002_draft.json",
    "calibration": DATASETS / "calibration" / "batch_001_draft.json",
    "holdout": DATASETS / "holdout" / "batch_001_draft.json",
}


@pytest.fixture(scope="module")
def partitioned_cases():
    return {
        partition: load_dataset(path)
        for partition, path in FILES.items()
    }


def test_partition_files_are_nonempty(partitioned_cases):
    for partition, cases in partitioned_cases.items():
        assert cases, f"{partition} dataset is empty"


def test_partition_assignments(partitioned_cases):
    for partition, cases in partitioned_cases.items():
        assert all(
            case.partition.value == partition
            for case in cases
        )


def test_partition_integrity(partitioned_cases):
    for partition, cases in partitioned_cases.items():
        report = validate_dataset_integrity(cases)

        assert report.is_valid, (
            f"{partition}: {report.issues}"
        )


def test_partition_leakage(partitioned_cases):
    cases = [
        case
        for group in partitioned_cases.values()
        for case in group
    ]

    report = validate_partitions(cases)

    assert report.is_valid, report.leakage_issues


def test_unique_ids_across_new_partitions(partitioned_cases):
    cases = [
        case
        for group in partitioned_cases.values()
        for case in group
    ]

    ids = [case.test_case_id for case in cases]

    assert len(ids) == len(set(ids))


def test_new_batches_are_drafts(partitioned_cases):
    for cases in partitioned_cases.values():
        assert all(
            case.review_status == ReviewStatus.DRAFT
            for case in cases
        )


def test_version_consistency(partitioned_cases):
    for cases in partitioned_cases.values():
        versions = {
            case.dataset_version for case in cases
        }

        assert len(versions) == 1
