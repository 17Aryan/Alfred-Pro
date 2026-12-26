"""Tests for deterministic case fingerprints."""

import json

import pytest

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.fingerprint import (
    canonical_case_content,
    calculate_case_fingerprint,
    calculate_collection_fingerprints,
)


def make_case(**changes):

    record = {
        "test_case_id": "AP-FACT-001",
        "input_prompt": "What is 2 + 2?",
        "reference_response": "4",
        "evaluation_criteria": ["Correct answer"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic fixture",
        "partition": "golden",
        "review_status": "draft",
        "reviewer": None,
    }

    record.update(changes)

    return GoldenTestCase.model_validate(record)


def test_fingerprint_is_deterministic():

    case = make_case()

    assert (
        calculate_case_fingerprint(case)
        == calculate_case_fingerprint(case)
    )


def test_fingerprint_is_valid_sha256():

    digest = calculate_case_fingerprint(
        make_case()
    )

    assert len(digest) == 64
    assert all(
        char in "0123456789abcdef"
        for char in digest
    )


def test_json_key_order_does_not_change_hash():

    original = make_case()

    record = original.model_dump(mode="json")

    reordered = dict(
        reversed(list(record.items()))
    )

    restored = GoldenTestCase.model_validate(
        reordered
    )

    assert (
        calculate_case_fingerprint(original)
        == calculate_case_fingerprint(restored)
    )


def test_json_indentation_does_not_change_hash():

    original = make_case()

    payload = json.dumps(
        original.model_dump(mode="json"),
        indent=8,
    )

    restored = GoldenTestCase.model_validate_json(
        payload
    )

    assert (
        calculate_case_fingerprint(original)
        == calculate_case_fingerprint(restored)
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"input_prompt": "What is 3 + 3?"},
        {"reference_response": "5"},
        {"evaluation_criteria": ["Different criterion"]},
        {"source": "Different source"},
        {"difficulty": "hard"},
        {"dataset_version": "2.0.0"},
        {"expected_behavior": "Different behavior"},
        {"partition": "holdout"},
    ],
)
def test_content_changes_alter_fingerprint(changes):

    original = make_case()
    modified = make_case(**changes)

    assert (
        calculate_case_fingerprint(original)
        != calculate_case_fingerprint(modified)
    )


def test_review_metadata_does_not_change_hash():

    draft = make_case()

    approved = make_case(
        review_status="approved",
        reviewer="Test Reviewer",
    )

    assert (
        calculate_case_fingerprint(draft)
        == calculate_case_fingerprint(approved)
    )


def test_canonical_content_is_valid_json():

    content = canonical_case_content(
        make_case()
    )

    payload = json.loads(
        content.decode("utf-8")
    )

    assert payload["fingerprint_version"] == "1.0.0"

    assert "review_status" not in payload["case"]
    assert "reviewer" not in payload["case"]


def test_collection_fingerprints_use_unique_ids():

    cases = [
        make_case(),
        make_case(
            test_case_id="AP-FACT-002",
            input_prompt="What is 3 + 3?",
            reference_response="6",
        ),
    ]

    result = calculate_collection_fingerprints(
        cases
    )

    assert set(result) == {
        case.test_case_id
        for case in cases
    }


def test_duplicate_case_ids_rejected():

    with pytest.raises(
        ValueError,
        match="Duplicate case ID",
    ):
        calculate_collection_fingerprints([
            make_case(),
            make_case(),
        ])


def test_empty_collection_fingerprints():

    assert calculate_collection_fingerprints(
        []
    ) == {}
