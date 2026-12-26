"""Tests for content-bound leakage adjudication."""

import pytest

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.leakage import (
    LeakageFinding,
    LeakageReport,
)
from alfred_pro.datasets.adjudication import (
    AdjudicationError,
    calculate_finding_id,
    prepare_leakage_adjudications,
    validate_leakage_adjudications,
)


def make_case(**changes):

    record = {
        "test_case_id": "AP-FACT-001",
        "input_prompt": "What does HTTP 404 mean?",
        "reference_response": "Not found",
        "evaluation_criteria": ["Correct answer"],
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


@pytest.fixture
def cases():

    return [
        make_case(),
        make_case(
            test_case_id="AP-HOLD-001",
            partition="holdout",
            input_prompt="What does HTTP 403 mean?",
            reference_response="Forbidden",
        ),
    ]


@pytest.fixture
def report():

    return LeakageReport(
        total_cases=2,
        compared_pairs=1,
        semantic_enabled=True,
        findings=[
            LeakageFinding(
                first_case_id="AP-FACT-001",
                second_case_id="AP-HOLD-001",
                first_partition="golden",
                second_partition="holdout",
                cross_partition=True,
                detection_methods=["lexical"],
                lexical_score=0.96,
                semantic_score=0.85,
                severity="high",
            )
        ],
    )


@pytest.fixture
def adjudications(cases, report):

    return prepare_leakage_adjudications(
        cases,
        report,
        "Synthetic Test Reviewer",
    )


def resolve_as_distinct(adjudications):

    for item in adjudications.decisions:

        item.decision = "distinct_cases"

        item.rationale = (
            "The cases evaluate different HTTP status codes."
        )

    return adjudications


def test_finding_id_is_deterministic():

    args = (
        "AP-FACT-001",
        "AP-HOLD-001",
        "a" * 64,
        "b" * 64,
    )

    assert calculate_finding_id(*args) == (
        calculate_finding_id(*args)
    )


def test_finding_id_is_order_independent():

    first = calculate_finding_id(
        "AP-FACT-001",
        "AP-HOLD-001",
        "a" * 64,
        "b" * 64,
    )

    second = calculate_finding_id(
        "AP-HOLD-001",
        "AP-FACT-001",
        "b" * 64,
        "a" * 64,
    )

    assert first == second


def test_changed_content_changes_finding_id():

    first = calculate_finding_id(
        "AP-FACT-001",
        "AP-HOLD-001",
        "a" * 64,
        "b" * 64,
    )

    second = calculate_finding_id(
        "AP-FACT-001",
        "AP-HOLD-001",
        "c" * 64,
        "b" * 64,
    )

    assert first != second


def test_self_comparison_rejected():

    with pytest.raises(
        AdjudicationError,
        match="itself",
    ):
        calculate_finding_id(
            "AP-FACT-001",
            "AP-FACT-001",
            "a" * 64,
            "a" * 64,
        )


def test_decisions_default_to_pending(adjudications):

    assert len(adjudications.decisions) == 1

    assert adjudications.decisions[0].decision == (
        "pending"
    )


def test_preparation_is_deterministic(cases, report):

    first = prepare_leakage_adjudications(
        cases, report, "Test Reviewer"
    )

    second = prepare_leakage_adjudications(
        cases, report, "Test Reviewer"
    )

    assert first == second


def test_collection_order_independent(cases, report):

    first = prepare_leakage_adjudications(
        cases, report, "Test Reviewer"
    )

    second = prepare_leakage_adjudications(
        list(reversed(cases)),
        report,
        "Test Reviewer",
    )

    assert first.screening_sha256 == (
        second.screening_sha256
    )


def test_no_findings_requires_no_decisions(cases):

    report = LeakageReport(
        total_cases=len(cases),
        compared_pairs=1,
    )

    result = prepare_leakage_adjudications(
        cases,
        report,
        "Test Reviewer",
    )

    assert result.decisions == []

    validate_leakage_adjudications(
        cases,
        report,
        result,
    )


def test_blank_reviewer_rejected(cases, report):

    with pytest.raises(
        AdjudicationError,
        match="Reviewer",
    ):
        prepare_leakage_adjudications(
            cases, report, "   "
        )


def test_unknown_finding_case_rejected(cases, report):

    with pytest.raises(
        AdjudicationError,
        match="Unknown case ID",
    ):
        prepare_leakage_adjudications(
            cases[:1],
            LeakageReport(
                total_cases=1,
                compared_pairs=1,
                findings=report.findings,
            ),
            "Test Reviewer",
        )


def test_duplicate_findings_rejected(cases, report):

    report.findings.append(report.findings[0])

    with pytest.raises(
        AdjudicationError,
        match="Duplicate leakage finding",
    ):
        prepare_leakage_adjudications(
            cases, report, "Test Reviewer"
        )


def test_screening_count_mismatch(cases, report):

    report.total_cases = 99

    with pytest.raises(
        AdjudicationError,
        match="collection count mismatch",
    ):
        prepare_leakage_adjudications(
            cases, report, "Test Reviewer"
        )


def test_pending_decision_blocks_release(
    cases, report, adjudications
):

    with pytest.raises(
        AdjudicationError,
        match="Pending leakage",
    ):
        validate_leakage_adjudications(
            cases, report, adjudications
        )


def test_pending_decision_allowed_for_inspection(
    cases, report, adjudications
):

    validate_leakage_adjudications(
        cases,
        report,
        adjudications,
        require_resolved=False,
    )


def test_distinct_cases_pass_validation(
    cases, report, adjudications
):

    resolve_as_distinct(adjudications)

    validate_leakage_adjudications(
        cases, report, adjudications
    )


def test_confirmed_leakage_blocks_release(
    cases, report, adjudications
):

    item = adjudications.decisions[0]

    item.decision = "confirmed_leakage"
    item.rationale = "Synthetic confirmed duplicate."

    with pytest.raises(
        AdjudicationError,
        match="Confirmed leakage",
    ):
        validate_leakage_adjudications(
            cases, report, adjudications
        )


def test_missing_rationale_rejected(
    cases, report, adjudications
):

    adjudications.decisions[0].decision = (
        "distinct_cases"
    )

    with pytest.raises(
        AdjudicationError,
        match="rationale required",
    ):
        validate_leakage_adjudications(
            cases, report, adjudications
        )


@pytest.mark.parametrize("index", [0, 1])
def test_changed_case_content_invalidates_review(
    cases, report, adjudications, index
):

    resolve_as_distinct(adjudications)

    cases[index] = cases[index].model_copy(
        update={
            "reference_response": "Modified answer"
        }
    )

    with pytest.raises(
        AdjudicationError,
        match="Stale screening evidence",
    ):
        validate_leakage_adjudications(
            cases, report, adjudications
        )


def test_changed_screening_results_rejected(
    cases, report, adjudications
):

    report.compared_pairs = 2

    with pytest.raises(
        AdjudicationError,
        match="Stale screening evidence",
    ):
        validate_leakage_adjudications(
            cases, report, adjudications
        )


def test_missing_adjudication_rejected(
    cases, report, adjudications
):

    adjudications.decisions.clear()

    with pytest.raises(
        AdjudicationError,
        match="findings do not match",
    ):
        validate_leakage_adjudications(
            cases, report, adjudications
        )


def test_duplicate_adjudication_rejected(
    cases, report, adjudications
):

    adjudications.decisions.append(
        adjudications.decisions[0]
    )

    with pytest.raises(
        AdjudicationError,
        match="Duplicate adjudication",
    ):
        validate_leakage_adjudications(
            cases, report, adjudications
        )


def test_modified_case_binding_rejected(
    cases, report, adjudications
):

    adjudications.decisions[0].first_content_sha256 = (
        "0" * 64
    )

    with pytest.raises(
        AdjudicationError,
        match="Stale case binding",
    ):
        validate_leakage_adjudications(
            cases, report, adjudications
        )


def test_json_round_trip(adjudications):

    from alfred_pro.datasets.adjudication import (
        LeakageAdjudications,
    )

    restored = (
        LeakageAdjudications.model_validate_json(
            adjudications.model_dump_json()
        )
    )

    assert restored == adjudications


def test_duplicate_collection_ids_rejected(
    cases, report
):

    with pytest.raises(
        AdjudicationError,
        match="Duplicate case ID",
    ):
        prepare_leakage_adjudications(
            [cases[0], cases[0]],
            report,
            "Test Reviewer",
        )


def test_partition_mismatch_rejected(cases, report):

    cases[1] = cases[1].model_copy(
        update={"partition": cases[0].partition}
    )

    with pytest.raises(
        AdjudicationError,
        match="partition mismatch",
    ):
        prepare_leakage_adjudications(
            cases,
            report,
            "Test Reviewer",
        )
