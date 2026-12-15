"""Unit tests for golden dataset validation."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from alfred_pro.datasets.schema import GoldenTestCase


SAMPLE_PATH = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "golden"
    / "sample_v1.json"
)


@pytest.fixture
def valid_case():
    return {
        "test_case_id": "AP-FACT-001",
        "input_prompt": "What is the capital of France?",
        "reference_response": "Paris",
        "evaluation_criteria": ["Correct capital"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic example",
    }


def test_valid_golden_case(valid_case):
    case = GoldenTestCase.model_validate(valid_case)

    assert case.test_case_id == "AP-FACT-001"
    assert case.reference_response == "Paris"
    assert case.review_status.value == "draft"


def test_invalid_case_id(valid_case):
    valid_case["test_case_id"] = "INVALID"

    with pytest.raises(ValidationError):
        GoldenTestCase.model_validate(valid_case)


def test_invalid_severity(valid_case):
    valid_case["severity"] = "extreme"

    with pytest.raises(ValidationError):
        GoldenTestCase.model_validate(valid_case)


def test_missing_input(valid_case):
    valid_case.pop("input_prompt")

    with pytest.raises(ValidationError):
        GoldenTestCase.model_validate(valid_case)


def test_approved_case_requires_reviewer(valid_case):
    valid_case["review_status"] = "approved"

    with pytest.raises(ValidationError):
        GoldenTestCase.model_validate(valid_case)


def test_reject_unexpected_field(valid_case):
    valid_case["unknown_field"] = "unexpected"

    with pytest.raises(ValidationError):
        GoldenTestCase.model_validate(valid_case)


def test_sample_dataset_schema():
    with SAMPLE_PATH.open(encoding="utf-8") as file:
        data = json.load(file)

    case = GoldenTestCase.model_validate(data)

    assert case.test_case_id == "AP-FACT-001"
    assert case.dataset_version == "1.0.0"
    assert case.review_status.value == "draft"
