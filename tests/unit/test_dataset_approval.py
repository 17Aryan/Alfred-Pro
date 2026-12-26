"""Tests for human-reviewed dataset approval."""

import pytest

from alfred_pro.datasets.approval import (
    DatasetApprovalError,
    ReviewDecisions,
    approve_cases,
    save_approved_release,
)
from alfred_pro.datasets.schema import (
    GoldenTestCase,
    ReviewStatus,
)
from alfred_pro.datasets.loader import load_dataset


def make_case(
    case_id="AP-FACT-001",
    partition="golden",
    prompt="What is 2 + 2?",
):
    return GoldenTestCase.model_validate({
        "test_case_id": case_id,
        "input_prompt": prompt,
        "reference_response": "4",
        "evaluation_criteria": ["Correct answer"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic fixture",
        "partition": partition,
        "review_status": "draft",
    })


def make_reviews(
    ids=("AP-FACT-001",),
    decision="approved",
):
    return ReviewDecisions.model_validate({
        "reviewer": "Test Reviewer",
        "decisions": [
            {
                "test_case_id": case_id,
                "decision": decision,
            }
            for case_id in ids
        ],
    })


def test_valid_approval():
    approved = approve_cases(
        [make_case()],
        make_reviews(),
    )

    assert approved[0].review_status == ReviewStatus.APPROVED
    assert approved[0].reviewer == "Test Reviewer"


def test_original_draft_preserved():
    original = make_case()

    approve_cases([original], make_reviews())

    assert original.review_status == ReviewStatus.DRAFT
    assert original.reviewer is None


def test_unknown_review_id():
    with pytest.raises(
        DatasetApprovalError,
        match="Unknown review IDs",
    ):
        approve_cases(
            [make_case()],
            make_reviews(("AP-FACT-999",)),
        )


def test_duplicate_review_ids():
    with pytest.raises(
        DatasetApprovalError,
        match="Duplicate review",
    ):
        approve_cases(
            [make_case()],
            make_reviews(
                ("AP-FACT-001", "AP-FACT-001")
            ),
        )


def test_missing_review_decision():
    cases = [
        make_case(),
        make_case(
            "AP-FACT-002",
            prompt="What is 3 + 1?",
        ),
    ]

    with pytest.raises(
        DatasetApprovalError,
        match="Missing review decisions",
    ):
        approve_cases(cases, make_reviews())


def test_rejected_case_blocks_approval():
    with pytest.raises(
        DatasetApprovalError,
        match="not approved",
    ):
        approve_cases(
            [make_case()],
            make_reviews(decision="rejected"),
        )


def test_duplicate_dataset_ids():
    with pytest.raises(
        DatasetApprovalError,
        match="Duplicate dataset",
    ):
        approve_cases(
            [make_case(), make_case()],
            make_reviews(),
        )


def test_cross_partition_leakage():
    cases = [
        make_case(),
        make_case(
            "AP-HOLD-001",
            partition="holdout",
        ),
    ]

    reviews = make_reviews(
        ("AP-FACT-001", "AP-HOLD-001")
    )

    with pytest.raises(
        DatasetApprovalError,
        match="Partition leakage",
    ):
        approve_cases(cases, reviews)


def test_save_approved_release(tmp_path):
    approved = approve_cases(
        [make_case()],
        make_reviews(),
    )

    path = tmp_path / "approved.json"

    assert save_approved_release(
        path, approved
    ) == "created"

    restored = load_dataset(path)

    assert restored == approved


def test_existing_release_is_verified(tmp_path):
    approved = approve_cases(
        [make_case()],
        make_reviews(),
    )

    path = tmp_path / "approved.json"

    save_approved_release(path, approved)

    original_bytes = path.read_bytes()

    assert save_approved_release(
        path, approved
    ) == "verified"

    assert path.read_bytes() == original_bytes


def test_conflicting_release_not_overwritten(tmp_path):
    approved = approve_cases(
        [make_case()],
        make_reviews(),
    )

    path = tmp_path / "approved.json"
    path.write_text("[]", encoding="utf-8")

    original_bytes = path.read_bytes()

    with pytest.raises(DatasetApprovalError):
        save_approved_release(path, approved)

    assert path.read_bytes() == original_bytes


def test_empty_existing_file_not_overwritten(tmp_path):
    approved = approve_cases(
        [make_case()],
        make_reviews(),
    )

    path = tmp_path / "approved.json"
    path.touch()

    with pytest.raises(DatasetApprovalError):
        save_approved_release(path, approved)

    assert path.read_bytes() == b""


def test_draft_cannot_be_published(tmp_path):
    path = tmp_path / "approved.json"

    with pytest.raises(
        DatasetApprovalError,
        match="unapproved",
    ):
        save_approved_release(
            path,
            [make_case()],
        )

    assert not path.exists()
