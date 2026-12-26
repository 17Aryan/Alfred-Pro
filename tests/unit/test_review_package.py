"""Tests for automated human review package preparation."""

import json

import pytest

from alfred_pro.datasets.schema import GoldenTestCase

from alfred_pro.datasets.leakage import (
    LeakageFinding,
    LeakageReport,
)

from alfred_pro.datasets.review_package import (
    ReviewPackageError,
    prepare_review_package,
    validate_review_package,
    calculate_package_fingerprint,
)


def make_case(**changes):

    record = {
        "test_case_id": "AP-FACT-001",
        "input_prompt": "What does HTTP 429 mean?",
        "reference_response": "Too many requests",
        "evaluation_criteria": [
            "Identify rate limiting"
        ],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic test fixture",
        "partition": "golden",
        "review_status": "draft",
        "reviewer": None,
    }

    record.update(changes)

    return GoldenTestCase.model_validate(record)


def make_package(cases=None, **kwargs):

    if cases is None:
        cases = [make_case()]

    return prepare_review_package(
        "batch_test_001",
        cases,
        "Synthetic Test Reviewer",
        **kwargs,
    )


def make_finding(first_id, second_id):

    return LeakageFinding(
        first_case_id=first_id,
        second_case_id=second_id,
        first_partition="golden",
        second_partition="holdout",
        cross_partition=True,
        detection_methods=["semantic"],
        lexical_score=0.65,
        semantic_score=0.95,
        severity="high",
    )


def test_package_preparation():

    package = make_package()

    assert package.total_cases == 1
    assert package.batch_name == "batch_test_001"
    assert len(package.package_sha256) == 64


def test_decisions_default_to_pending():

    package = make_package()

    assert all(
        decision.decision == "pending"
        for decision in package.reviews.decisions
    )


def test_review_material_contains_reference_answer():

    package = make_package()

    assert package.cases[0].content[
        "reference_response"
    ] == "Too many requests"


def test_review_metadata_excluded_from_material():

    package = make_package()

    content = package.cases[0].content

    assert "review_status" not in content
    assert "reviewer" not in content


def test_package_is_deterministic():

    first = make_package()
    second = make_package()

    assert first.to_dict() == second.to_dict()


def test_input_order_does_not_change_fingerprint():

    cases = [
        make_case(),
        make_case(
            test_case_id="AP-FACT-002",
            input_prompt="What does HTTP 503 mean?",
            reference_response="Service unavailable",
        ),
    ]

    first = make_package(cases)

    second = make_package(
        list(reversed(cases))
    )

    assert (
        first.package_sha256
        == second.package_sha256
    )


def test_empty_collection_rejected():

    with pytest.raises(
        ReviewPackageError,
        match="empty review package",
    ):
        make_package([])


@pytest.mark.parametrize(
    "batch_name,reviewer",
    [
        ("", "Test Reviewer"),
        ("batch_test", "   "),
    ],
)
def test_missing_metadata_rejected(
    batch_name,
    reviewer,
):

    with pytest.raises(ReviewPackageError):

        prepare_review_package(
            batch_name,
            [make_case()],
            reviewer,
        )


def test_approved_records_rejected():

    case = make_case(
        review_status="approved",
        reviewer="Test Reviewer",
    )

    with pytest.raises(
        ReviewPackageError,
        match="unreviewed drafts",
    ):
        make_package([case])


def test_duplicate_case_ids_rejected():

    with pytest.raises(
        ReviewPackageError,
        match="Duplicate case IDs",
    ):
        make_package([
            make_case(),
            make_case(),
        ])


def test_partition_counts():

    cases = [
        make_case(),
        make_case(
            test_case_id="AP-HOLD-001",
            partition="holdout",
            input_prompt="What does HTTP 503 mean?",
            reference_response="Service unavailable",
        ),
    ]

    package = make_package(cases)

    assert package.partition_counts == {
        "golden": 1,
        "holdout": 1,
    }


def test_candidate_leakage_findings_preserved():

    report = LeakageReport(
        total_cases=3,
        compared_pairs=3,
        semantic_enabled=True,
        findings=[
            make_finding(
                "AP-FACT-001",
                "AP-HOLD-001",
            )
        ],
    )

    package = make_package(
        leakage_report=report
    )

    assert len(
        package.leakage_report["findings"]
    ) == 1

    assert package.leakage_report[
        "review_required"
    ] is True


def test_unrelated_findings_excluded():

    report = LeakageReport(
        total_cases=3,
        compared_pairs=3,
        semantic_enabled=True,
        findings=[
            make_finding(
                "AP-FACT-002",
                "AP-HOLD-001",
            )
        ],
    )

    package = make_package(
        leakage_report=report
    )

    assert not package.leakage_report["findings"]

    assert package.leakage_report[
        "cross_partition_findings"
    ] == 0


def test_valid_package_accepts_pending_decisions():

    case = make_case()

    package = make_package([case])

    validate_review_package(
        package,
        [case],
    )


def test_changed_dataset_content_rejected():

    original = make_case()

    package = make_package([original])

    modified = make_case(
        reference_response="Incorrect answer"
    )

    with pytest.raises(
        ReviewPackageError,
        match="differs from reviewed content",
    ):
        validate_review_package(
            package,
            [modified],
        )


def test_modified_package_material_rejected():

    case = make_case()

    package = make_package([case])

    package.cases[0].content[
        "reference_response"
    ] = "Modified answer"

    with pytest.raises(
        ReviewPackageError,
        match="package fingerprint mismatch",
    ):
        validate_review_package(
            package,
            [case],
        )


def test_decision_change_preserves_package_hash():

    case = make_case()

    package = make_package([case])

    original_hash = package.package_sha256

    # Synthetic decision for isolated testing only.
    package.reviews.decisions[0].decision = (
        "approved"
    )

    assert (
        calculate_package_fingerprint(package)
        == original_hash
    )

    validate_review_package(
        package,
        [case],
    )


def test_stale_review_hash_rejected():

    case = make_case()

    package = make_package([case])

    package.reviews.decisions[0].content_sha256 = (
        "0" * 64
    )

    with pytest.raises(
        ReviewPackageError,
        match="Stale review decision",
    ):
        validate_review_package(
            package,
            [case],
        )


def test_missing_review_decision_rejected():

    case = make_case()

    package = make_package([case])

    package.reviews.decisions.clear()

    with pytest.raises(
        ReviewPackageError,
        match="Review decision IDs",
    ):
        validate_review_package(
            package,
            [case],
        )


def test_duplicate_review_decisions_rejected():

    case = make_case()

    package = make_package([case])

    package.reviews.decisions.append(
        package.reviews.decisions[0]
    )

    with pytest.raises(
        ReviewPackageError,
        match="Duplicate review decisions",
    ):
        validate_review_package(
            package,
            [case],
        )


def test_package_is_json_serializable():

    package = make_package()

    restored = json.loads(
        json.dumps(package.to_dict())
    )

    assert restored["total_cases"] == 1

    assert restored["reviews"]["decisions"][0][
        "decision"
    ] == "pending"


def test_original_draft_remains_unchanged():

    case = make_case()

    original = case.model_dump(mode="json")

    make_package([case])

    assert case.model_dump(mode="json") == original


def test_rehashed_modified_material_rejected():

    case = make_case()

    package = make_package([case])

    package.cases[0].content[
        "reference_response"
    ] = "Modified answer"

    package.package_sha256 = (
        calculate_package_fingerprint(package)
    )

    with pytest.raises(
        ReviewPackageError,
        match="Review material mismatch",
    ):
        validate_review_package(
            package,
            [case],
        )
