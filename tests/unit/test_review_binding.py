"""Tests for content-bound human review decisions."""

import pytest
from pydantic import ValidationError

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.fingerprint import (
    calculate_case_fingerprint,
)
from alfred_pro.datasets.review_binding import (
    BoundReviewDecision,
    BoundReviewDecisions,
    ReviewBindingError,
    prepare_review_template,
    validate_review_bindings,
    approve_content_bound_cases,
    load_bound_reviews,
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


def make_reviews(cases, decision="approved"):

    # Synthetic approvals for isolated tests only.
    return BoundReviewDecisions(
        fingerprint_version="1.0.0",
        reviewer="Synthetic Test Reviewer",
        decisions=[
            BoundReviewDecision(
                test_case_id=case.test_case_id,
                decision=decision,
                content_sha256=(
                    calculate_case_fingerprint(case)
                ),
            )
            for case in cases
        ],
    )


def test_review_template_defaults_to_pending():

    template = prepare_review_template(
        [make_case()],
        "Test Reviewer",
    )

    assert template.decisions[0].decision == "pending"

    assert len(
        template.decisions[0].content_sha256
    ) == 64


def test_review_template_is_deterministic():

    cases = [make_case()]

    first = prepare_review_template(
        cases, "Test Reviewer"
    )

    second = prepare_review_template(
        cases, "Test Reviewer"
    )

    assert first == second


def test_valid_content_bound_approval():

    cases = [make_case()]
    reviews = make_reviews(cases)

    approved = approve_content_bound_cases(
        cases,
        reviews,
    )

    assert approved[0].review_status.value == "approved"

    assert approved[0].reviewer == (
        "Synthetic Test Reviewer"
    )


def test_approval_preserves_original_draft():

    original = make_case()

    approve_content_bound_cases(
        [original],
        make_reviews([original]),
    )

    assert original.review_status.value == "draft"
    assert original.reviewer is None


def test_approval_preserves_content_fingerprint():

    original = make_case()

    approved = approve_content_bound_cases(
        [original],
        make_reviews([original]),
    )

    assert (
        calculate_case_fingerprint(original)
        == calculate_case_fingerprint(approved[0])
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"input_prompt": "What is 3 + 3?"},
        {"reference_response": "5"},
        {"evaluation_criteria": ["Modified criterion"]},
        {"source": "Modified source"},
    ],
)
def test_stale_review_blocks_modified_content(changes):

    original = make_case()
    reviews = make_reviews([original])

    modified = make_case(**changes)

    with pytest.raises(
        ReviewBindingError,
        match="stale review fingerprint",
    ):
        approve_content_bound_cases(
            [modified],
            reviews,
        )


@pytest.mark.parametrize(
    "decision",
    ["pending", "rejected"],
)
def test_unapproved_decisions_block_release(decision):

    cases = [make_case()]

    with pytest.raises(
        ReviewBindingError,
        match="not approved",
    ):
        approve_content_bound_cases(
            cases,
            make_reviews(cases, decision),
        )


def test_duplicate_review_decisions_rejected():

    cases = [make_case()]
    reviews = make_reviews(cases)

    reviews.decisions.append(
        reviews.decisions[0]
    )

    with pytest.raises(
        ReviewBindingError,
        match="Duplicate review",
    ):
        validate_review_bindings(
            cases,
            reviews,
        )


def test_unknown_review_id_rejected():

    original = make_case()

    unknown = make_case(
        test_case_id="AP-FACT-999"
    )

    with pytest.raises(
        ReviewBindingError,
        match="Unknown review IDs",
    ):
        validate_review_bindings(
            [original],
            make_reviews([unknown]),
        )


def test_missing_review_decision_rejected():

    first = make_case()

    second = make_case(
        test_case_id="AP-FACT-002",
        input_prompt="What is 3 + 3?",
        reference_response="6",
    )

    with pytest.raises(
        ReviewBindingError,
        match="Missing review decisions",
    ):
        validate_review_bindings(
            [first, second],
            make_reviews([first]),
        )


def test_invalid_hash_format_rejected():

    with pytest.raises(ValidationError):
        BoundReviewDecision(
            test_case_id="AP-FACT-001",
            decision="approved",
            content_sha256="invalid-hash",
        )


def test_missing_hash_rejected():

    with pytest.raises(ValidationError):
        BoundReviewDecision.model_validate({
            "test_case_id": "AP-FACT-001",
            "decision": "approved",
        })


def test_empty_review_template_rejected():

    with pytest.raises(
        ReviewBindingError,
        match="empty review",
    ):
        prepare_review_template(
            [],
            "Test Reviewer",
        )


def test_blank_reviewer_rejected():

    with pytest.raises(ReviewBindingError):
        prepare_review_template(
            [make_case()],
            "   ",
        )


def test_review_file_round_trip(tmp_path):

    reviews = make_reviews([make_case()])

    path = tmp_path / "bound_review.json"

    path.write_text(
        reviews.model_dump_json(indent=2),
        encoding="utf-8",
    )

    restored = load_bound_reviews(path)

    assert restored == reviews


def test_invalid_review_file_rejected(tmp_path):

    path = tmp_path / "invalid_review.json"

    path.write_text(
        "",
        encoding="utf-8",
    )

    with pytest.raises(ReviewBindingError):
        load_bound_reviews(path)


def test_unsupported_fingerprint_version_rejected():

    data = make_reviews([
        make_case()
    ]).model_dump(mode="json")

    data["fingerprint_version"] = "99.0.0"

    with pytest.raises(ValidationError):
        BoundReviewDecisions.model_validate(data)


def test_legacy_review_without_hash_is_rejected():

    with pytest.raises(ValidationError):
        BoundReviewDecisions.model_validate({
            "reviewer": "Test Reviewer",
            "decisions": [{
                "test_case_id": "AP-FACT-001",
                "decision": "approved",
            }],
        })


def test_duplicate_dataset_ids_rejected():

    case = make_case()

    with pytest.raises(
        ReviewBindingError,
        match="Duplicate case ID",
    ):
        validate_review_bindings(
            [case, case],
            make_reviews([case]),
        )
