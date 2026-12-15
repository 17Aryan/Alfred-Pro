"""Tests for collection-level dataset integrity."""

from alfred_pro.datasets.integrity import (
    IssueCode,
    validate_dataset_integrity,
)
from alfred_pro.datasets.schema import GoldenTestCase


def make_case(
    case_id="AP-FACT-001",
    prompt="What is the capital of France?",
    reference="Paris",
    version="1.0.0",
):
    return GoldenTestCase.model_validate({
        "test_case_id": case_id,
        "input_prompt": prompt,
        "reference_response": reference,
        "evaluation_criteria": ["Correct answer"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": version,
        "source": "Synthetic example",
    })


def test_valid_dataset():
    cases = [
        make_case(),
        make_case(
            case_id="AP-FACT-002",
            prompt="What is 2 + 2?",
            reference="4",
        ),
    ]

    report = validate_dataset_integrity(cases)

    assert report.is_valid
    assert report.error_count == 0
    assert report.warning_count == 0


def test_duplicate_ids():
    cases = [
        make_case(),
        make_case(
            prompt="What is 2 + 2?",
            reference="4",
        ),
    ]

    report = validate_dataset_integrity(cases)

    assert not report.is_valid
    assert any(
        issue.code == IssueCode.DUPLICATE_ID
        for issue in report.issues
    )


def test_duplicate_case_warning():
    cases = [
        make_case(),
        make_case(case_id="AP-FACT-002"),
    ]

    report = validate_dataset_integrity(cases)

    assert report.is_valid
    assert report.warning_count == 1
    assert report.issues[0].code == IssueCode.DUPLICATE_CASE


def test_conflicting_references():
    cases = [
        make_case(),
        make_case(
            case_id="AP-FACT-002",
            reference="London",
        ),
    ]

    report = validate_dataset_integrity(cases)

    assert not report.is_valid
    assert any(
        issue.code == IssueCode.CONFLICTING_REFERENCE
        for issue in report.issues
    )


def test_mixed_dataset_versions():
    cases = [
        make_case(),
        make_case(
            case_id="AP-FACT-002",
            prompt="What is 2 + 2?",
            reference="4",
            version="2.0.0",
        ),
    ]

    report = validate_dataset_integrity(cases)

    assert not report.is_valid
    assert any(
        issue.code == IssueCode.MIXED_VERSIONS
        for issue in report.issues
    )


def test_empty_evaluation_rule():
    case = make_case()
    case.evaluation_criteria.append("   ")

    report = validate_dataset_integrity([case])

    assert not report.is_valid
    assert any(
        issue.code == IssueCode.EMPTY_RULE
        for issue in report.issues
    )
