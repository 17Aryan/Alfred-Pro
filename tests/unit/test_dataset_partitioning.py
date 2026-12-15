"""Tests for dataset partitioning and review checks."""

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.partitioning import validate_partitions
from alfred_pro.datasets.review import validate_reviews


def make_case(case_id, prompt, partition="golden",
              status="draft", reviewer=None):
    return GoldenTestCase.model_validate({
        "test_case_id": case_id,
        "input_prompt": prompt,
        "reference_response": "Paris",
        "evaluation_criteria": ["Correct answer"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic example",
        "partition": partition,
        "review_status": status,
        "reviewer": reviewer,
    })


def test_valid_partitions():
    cases = [
        make_case("AP-FACT-001", "Capital of France?"),
        make_case(
            "AP-FACT-002",
            "Capital of Germany?",
            "holdout",
        ),
    ]

    assert validate_partitions(cases).is_valid


def test_detect_cross_partition_leakage():
    cases = [
        make_case("AP-FACT-001", "Capital of France?"),
        make_case(
            "AP-FACT-002",
            "Capital of France?",
            "holdout",
        ),
    ]

    assert not validate_partitions(cases).is_valid


def test_draft_case_not_approved():
    case = make_case("AP-FACT-001", "Capital of France?")

    report = validate_reviews([case])

    assert not report.is_valid
    assert report.approved_cases == 0


def test_approved_case():
    case = make_case(
        "AP-FACT-001",
        "Capital of France?",
        status="approved",
        reviewer="Human Reviewer",
    )

    report = validate_reviews([case])

    assert report.is_valid
    assert report.approved_cases == 1
