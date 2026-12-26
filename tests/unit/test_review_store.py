"""Tests for atomic review artifact storage."""

import json

import pytest

from alfred_pro.datasets import review_store as store

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.review_package import (
    prepare_review_package,
    ReviewPackageError,
)
from alfred_pro.datasets.adjudication import (
    prepare_leakage_adjudications,
    AdjudicationError,
)
from alfred_pro.datasets.leakage import (
    LeakageReport,
    LeakageFinding,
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
                lexical_score=0.95,
                semantic_score=0.85,
                severity="high",
            )
        ],
    )


@pytest.fixture
def package(cases, report):

    return prepare_review_package(
        "batch_test_001",
        cases,
        "Synthetic Test Reviewer",
        leakage_report=report,
    )


@pytest.fixture
def adjudications(cases, report):

    return prepare_leakage_adjudications(
        cases,
        report,
        "Synthetic Test Reviewer",
    )


def write_json(path, payload):
    """Simulate a human editing an isolated test artifact."""

    path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def test_review_package_created(
    tmp_path, package, cases
):

    path = tmp_path / "review.json"

    status = store.publish_review_package(
        path, package, cases
    )

    assert status == "created"
    assert path.is_file()


def test_review_package_round_trip(
    tmp_path, package, cases
):

    path = tmp_path / "review.json"

    store.publish_review_package(
        path, package, cases
    )

    restored = store.load_review_package(path)

    assert restored.to_dict() == package.to_dict()


def test_repeated_publication_is_idempotent(
    tmp_path, package, cases
):

    path = tmp_path / "review.json"

    store.publish_review_package(
        path, package, cases
    )

    original = path.read_bytes()

    status = store.publish_review_package(
        path, package, cases
    )

    assert status == "verified"
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "decision", ["approved", "rejected"]
)
def test_existing_human_decision_preserved(
    tmp_path, package, cases, decision
):

    path = tmp_path / "review.json"

    store.publish_review_package(
        path, package, cases
    )

    payload = store.read_json_artifact(path)

    payload["reviews"]["decisions"][0][
        "decision"
    ] = decision

    write_json(path, payload)

    original = path.read_bytes()

    assert store.publish_review_package(
        path, package, cases
    ) == "verified"

    assert path.read_bytes() == original


def test_new_automatic_approval_rejected(
    tmp_path, package, cases
):

    package.reviews.decisions[0].decision = (
        "approved"
    )

    path = tmp_path / "review.json"

    with pytest.raises(
        store.ReviewStoreError,
        match="pending decisions",
    ):
        store.publish_review_package(
            path, package, cases
        )

    assert not path.exists()


@pytest.mark.parametrize(
    "content", [b"", b"{invalid", b"[]"]
)
def test_corrupted_artifact_not_overwritten(
    tmp_path, package, cases, content
):

    path = tmp_path / "review.json"

    path.write_bytes(content)

    with pytest.raises(store.ReviewStoreError):

        store.publish_review_package(
            path, package, cases
        )

    assert path.read_bytes() == content


def test_changed_dataset_blocks_existing_review(
    tmp_path, package, cases
):

    path = tmp_path / "review.json"

    store.publish_review_package(
        path, package, cases
    )

    original = path.read_bytes()

    modified = [
        cases[0].model_copy(
            update={
                "reference_response": "Modified answer"
            }
        ),
        cases[1],
    ]

    new_package = prepare_review_package(
        package.batch_name,
        modified,
        package.reviews.reviewer,
    )

    with pytest.raises(ReviewPackageError):

        store.publish_review_package(
            path, new_package, modified
        )

    assert path.read_bytes() == original


def test_different_reviewer_rejected(
    tmp_path, package, cases, report
):

    path = tmp_path / "review.json"

    store.publish_review_package(
        path, package, cases
    )

    other = prepare_review_package(
        package.batch_name,
        cases,
        "Different Reviewer",
        leakage_report=report,
    )

    with pytest.raises(
        store.ReviewStoreError,
        match="reviewer differs",
    ):
        store.publish_review_package(
            path, other, cases
        )


def test_invalid_review_decision_rejected(
    tmp_path, package, cases
):

    path = tmp_path / "review.json"

    store.publish_review_package(
        path, package, cases
    )

    payload = store.read_json_artifact(path)

    payload["reviews"]["decisions"][0][
        "decision"
    ] = "unsupported"

    write_json(path, payload)

    with pytest.raises(store.ReviewStoreError):

        store.publish_review_package(
            path, package, cases
        )


def test_adjudication_artifact_created(
    tmp_path, adjudications, cases, report
):

    path = tmp_path / "adjudications.json"

    status = store.publish_leakage_adjudications(
        path, adjudications, cases, report
    )

    assert status == "created"


def test_adjudication_round_trip(
    tmp_path, adjudications, cases, report
):

    path = tmp_path / "adjudications.json"

    store.publish_leakage_adjudications(
        path, adjudications, cases, report
    )

    restored = store.load_leakage_adjudications(
        path
    )

    assert restored == adjudications


@pytest.mark.parametrize(
    "decision",
    ["distinct_cases", "confirmed_leakage"],
)
def test_existing_adjudication_preserved(
    tmp_path,
    adjudications,
    cases,
    report,
    decision,
):

    path = tmp_path / "adjudications.json"

    store.publish_leakage_adjudications(
        path, adjudications, cases, report
    )

    payload = store.read_json_artifact(path)

    payload["decisions"][0]["decision"] = decision

    payload["decisions"][0]["rationale"] = (
        "Synthetic human adjudication rationale."
    )

    write_json(path, payload)

    original = path.read_bytes()

    assert store.publish_leakage_adjudications(
        path, adjudications, cases, report
    ) == "verified"

    assert path.read_bytes() == original


def test_new_resolved_adjudication_rejected(
    tmp_path, adjudications, cases, report
):

    path = tmp_path / "adjudications.json"

    adjudications.decisions[0].decision = (
        "distinct_cases"
    )

    adjudications.decisions[0].rationale = (
        "Synthetic decision"
    )

    with pytest.raises(
        store.ReviewStoreError,
        match="pending decisions",
    ):
        store.publish_leakage_adjudications(
            path, adjudications, cases, report
        )

    assert not path.exists()


def test_stale_screening_evidence_rejected(
    tmp_path, adjudications, cases, report
):

    path = tmp_path / "adjudications.json"

    store.publish_leakage_adjudications(
        path, adjudications, cases, report
    )

    original = path.read_bytes()

    report.findings.clear()

    updated = prepare_leakage_adjudications(
        cases,
        report,
        adjudications.reviewer,
    )

    with pytest.raises(
        AdjudicationError,
        match="Stale screening evidence",
    ):
        store.publish_leakage_adjudications(
            path, updated, cases, report
        )

    assert path.read_bytes() == original


def test_empty_findings_artifact_supported(
    tmp_path, cases
):

    report = LeakageReport(
        total_cases=len(cases),
        compared_pairs=1,
    )

    adjudications = prepare_leakage_adjudications(
        cases,
        report,
        "Synthetic Test Reviewer",
    )

    path = tmp_path / "adjudications.json"

    assert store.publish_leakage_adjudications(
        path, adjudications, cases, report
    ) == "created"

    restored = store.load_leakage_adjudications(
        path
    )

    assert restored.decisions == []


def test_nested_output_directory_created(
    tmp_path, package, cases
):

    path = (
        tmp_path / "reviews"
        / "packages" / "review.json"
    )

    store.publish_review_package(
        path, package, cases
    )

    assert path.is_file()


def test_temporary_files_cleaned(
    tmp_path, package, cases
):

    store.publish_review_package(
        tmp_path / "review.json",
        package,
        cases,
    )

    assert not list(tmp_path.rglob("*.tmp"))


def test_publication_failure_cleans_temp_file(
    tmp_path, package, cases, monkeypatch
):

    path = tmp_path / "review.json"

    def fail_link(*args, **kwargs):
        raise OSError("Injected publication failure")

    monkeypatch.setattr(
        store.os,
        "link",
        fail_link,
    )

    with pytest.raises(
        store.ReviewStoreError,
        match="publication failed",
    ):
        store.publish_review_package(
            path, package, cases
        )

    assert not path.exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_serialization_failure_creates_no_file(
    tmp_path
):

    path = tmp_path / "review.json"

    with pytest.raises(
        store.ReviewStoreError,
        match="serialization failed",
    ):
        store.atomic_publish_json(
            path,
            {"invalid": float("nan")},
            lambda path: None,
        )

    assert not path.exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_concurrent_publication_preserves_winner(
    tmp_path, monkeypatch
):

    path = tmp_path / "review.json"

    payload = {"decision": "pending"}

    def simulate_other_writer(source, target):

        target.write_text(
            '{"decision": "approved"}',
            encoding="utf-8",
        )

        raise FileExistsError(target)

    monkeypatch.setattr(
        store.os,
        "link",
        simulate_other_writer,
    )

    def verify_existing(existing):

        assert store.read_json_artifact(
            existing
        )["decision"] == "approved"

    result = store.atomic_publish_json(
        path,
        payload,
        verify_existing,
    )

    assert result == "verified"

    assert store.read_json_artifact(
        path
    )["decision"] == "approved"

    assert not list(tmp_path.rglob("*.tmp"))
