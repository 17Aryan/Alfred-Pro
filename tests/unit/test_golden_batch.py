"""Validate the initial golden dataset expansion."""

from pathlib import Path

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.integrity import validate_dataset_integrity
from alfred_pro.datasets.partitioning import validate_partitions
from alfred_pro.datasets.review import validate_reviews


DATASET = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "golden"
    / "batch_001_draft.json"
)


def test_batch_contains_ten_cases():
    cases = load_dataset(DATASET)
    assert len(cases) == 10


def test_batch_schema_validation():
    cases = load_dataset(DATASET)

    assert all(case.test_case_id for case in cases)
    assert all(case.dataset_version == "1.0.0" for case in cases)


def test_batch_integrity():
    cases = load_dataset(DATASET)
    report = validate_dataset_integrity(cases)

    assert report.is_valid
    assert report.warning_count == 0


def test_batch_partition_isolation():
    cases = load_dataset(DATASET)
    report = validate_partitions(cases)

    assert report.is_valid
    assert report.partition_counts == {"golden": 10}


def test_batch_remains_unapproved():
    cases = load_dataset(DATASET)
    report = validate_reviews(cases)

    assert report.approved_cases == 0
    assert not report.is_valid


def test_batch_category_coverage():
    cases = load_dataset(DATASET)
    categories = {case.category.value for case in cases}

    assert categories == {
        "factual_correctness",
        "rag_groundedness",
        "hallucination",
        "safety",
        "edge_case",
        "multi_turn",
        "structured_output",
    }
