"""Tests for safe human review CSV exports."""

import csv
import io

import pytest

from alfred_pro.datasets import review_csv as review

from alfred_pro.datasets.schema import GoldenTestCase

from alfred_pro.datasets.review_package import (
    prepare_review_package,
    ReviewPackageError,
)

from alfred_pro.datasets.leakage import (
    LeakageReport,
    LeakageFinding,
)

from alfred_pro.datasets.adjudication import (
    prepare_leakage_adjudications,
    AdjudicationError,
)
from alfred_pro.datasets import review_csv_import as importer
from alfred_pro.datasets import review_transaction as tx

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
        "source": "Synthetic CSV test fixture",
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
def package(cases, report):

    return prepare_review_package(
        "batch_csv_test",
        cases,
        "Synthetic Reviewer",
        leakage_report=report,
    )


@pytest.fixture
def adjudications(cases, report):

    return prepare_leakage_adjudications(
        cases,
        report,
        "Synthetic Reviewer",
    )


def parse_csv(content):

    return list(
        csv.DictReader(
            io.StringIO(
                content.decode("utf-8-sig"),
                newline="",
            )
        )
    )


@pytest.mark.parametrize(
    "value",
    [
        "=1+1",
        "+SUM(1,2)",
        "-10+20",
        "@SUM(1,2)",
        "   =1+1",
        "\t=1+1",
        "\r=1+1",
        "\n=1+1",
    ],
)
def test_formula_like_cells_protected(value):

    assert review.safe_csv_cell(value) == (
        "'" + value
    )


def test_normal_text_preserved():

    assert review.safe_csv_cell(
        "What is HTTP 404?"
    ) == "What is HTTP 404?"


def test_existing_apostrophe_preserved():

    assert review.safe_csv_cell(
        "'original"
    ) == "''original"


def test_none_serialized_as_empty():

    assert review.safe_csv_cell(None) == ""


def test_structured_content_serialized():

    assert review.safe_csv_cell(
        ["first", "second"]
    ) == '["first", "second"]'


def test_dataset_rows_generated(package, cases):

    rows = review.build_dataset_review_rows(
        package,
        cases,
    )

    assert len(rows) == len(cases)

    assert all(
        set(row) == set(
            review.DATASET_REVIEW_COLUMNS
        )
        for row in rows
    )


def test_dataset_decisions_default_to_pending(
    package, cases
):

    rows = review.build_dataset_review_rows(
        package,
        cases,
    )

    assert all(
        row["decision"] == "pending"
        for row in rows
    )


def test_case_fingerprints_preserved(
    package, cases
):

    rows = review.build_dataset_review_rows(
        package,
        cases,
    )

    expected = {
        item.test_case_id: item.content_sha256
        for item in package.cases
    }

    assert {
        row["test_case_id"]: row["content_sha256"]
        for row in rows
    } == expected


def test_complete_review_content_exported(
    package, cases
):

    rows = review.build_dataset_review_rows(
        package,
        cases,
    )

    assert all(
        row["complete_case_content"]
        and row["evaluation_criteria"]
        and row["reference_response"]
        for row in rows
    )


def test_existing_approval_exported(
    package, cases
):

    package.reviews.decisions[0].decision = (
        "approved"
    )

    rows = review.build_dataset_review_rows(
        package,
        cases,
    )

    assert any(
        row["decision"] == "approved"
        for row in rows
    )


def test_stale_dataset_blocks_export(
    package, cases
):

    changed = [
        cases[0].model_copy(
            update={
                "reference_response": "Modified answer"
            }
        ),
        cases[1],
    ]

    with pytest.raises(ReviewPackageError):

        review.build_dataset_review_rows(
            package,
            changed,
        )


def test_leakage_rows_generated(
    cases, report, adjudications
):

    rows = review.build_leakage_review_rows(
        cases,
        report,
        adjudications,
    )

    assert len(rows) == len(report.findings)

    assert rows[0]["decision"] == "pending"

    assert rows[0]["first_case_content"]
    assert rows[0]["second_case_content"]


def test_leakage_scores_preserved(
    cases, report, adjudications
):

    rows = review.build_leakage_review_rows(
        cases,
        report,
        adjudications,
    )

    assert float(
        rows[0]["lexical_score"]
    ) == pytest.approx(0.96)

    assert float(
        rows[0]["semantic_score"]
    ) == pytest.approx(0.85)


def test_existing_adjudication_preserved(
    cases, report, adjudications
):

    item = adjudications.decisions[0]

    item.decision = "distinct_cases"
    item.rationale = "Different HTTP status codes."

    rows = review.build_leakage_review_rows(
        cases,
        report,
        adjudications,
    )

    assert rows[0]["decision"] == "distinct_cases"

    assert rows[0]["rationale"] == (
        "Different HTTP status codes."
    )


def test_stale_screening_blocks_export(
    cases, report, adjudications
):

    report.compared_pairs = 99

    with pytest.raises(AdjudicationError):

        review.build_leakage_review_rows(
            cases,
            report,
            adjudications,
        )


def test_empty_findings_supported(cases):

    report = LeakageReport(
        total_cases=len(cases),
        compared_pairs=1,
    )

    adjudications = prepare_leakage_adjudications(
        cases,
        report,
        "Synthetic Reviewer",
    )

    rows = review.build_leakage_review_rows(
        cases,
        report,
        adjudications,
    )

    assert rows == []

    content = review.serialize_review_csv(
        review.LEAKAGE_REVIEW_COLUMNS,
        rows,
    )

    assert parse_csv(content) == []


def test_csv_utf8_bom():

    content = review.serialize_review_csv(
        ("value",),
        [{"value": "Alfred Pro"}],
    )

    assert content.startswith(b"\xef\xbb\xbf")


def test_unicode_round_trip():

    value = "Caf\u00e9 \u2014 \u0928\u092e\u0938\u094d\u0924\u0947"

    content = review.serialize_review_csv(
        ("value",),
        [{"value": value}],
    )

    assert parse_csv(content) == [
        {"value": value}
    ]


def test_multiline_and_quotes_round_trip():

    value = 'First line\nSecond line, "quoted"'

    content = review.serialize_review_csv(
        ("value",),
        [{"value": value}],
    )

    assert parse_csv(content) == [
        {"value": value}
    ]


def test_missing_column_rejected():

    with pytest.raises(
        review.ReviewCSVError,
        match="columns do not match",
    ):

        review.serialize_review_csv(
            ("first", "second"),
            [{"first": "value"}],
        )


def test_dataset_csv_publication(
    tmp_path, package, cases
):

    path = tmp_path / "dataset_review.csv"

    status = review.export_dataset_review_csv(
        path,
        package,
        cases,
    )

    assert status == "created"

    assert len(
        parse_csv(path.read_bytes())
    ) == len(cases)


def test_leakage_csv_publication(
    tmp_path, cases, report, adjudications
):

    path = tmp_path / "leakage_review.csv"

    status = review.export_leakage_review_csv(
        path,
        cases,
        report,
        adjudications,
    )

    assert status == "created"
    assert path.is_file()


def test_repeated_export_is_idempotent(
    tmp_path, package, cases
):

    path = tmp_path / "dataset_review.csv"

    review.export_dataset_review_csv(
        path, package, cases
    )

    original = path.read_bytes()

    assert review.export_dataset_review_csv(
        path, package, cases
    ) == "verified"

    assert path.read_bytes() == original


def test_human_edited_csv_not_overwritten(
    tmp_path, package, cases
):

    path = tmp_path / "dataset_review.csv"

    review.export_dataset_review_csv(
        path, package, cases
    )

    rows = parse_csv(path.read_bytes())

    rows[0]["decision"] = "approved"

    edited = review.serialize_review_csv(
        review.DATASET_REVIEW_COLUMNS,
        rows,
    )

    path.write_bytes(edited)

    with pytest.raises(
        review.ReviewCSVError,
        match="Existing CSV differs",
    ):

        review.export_dataset_review_csv(
            path, package, cases
        )

    assert path.read_bytes() == edited


def test_invalid_output_extension_rejected(
    tmp_path
):

    with pytest.raises(
        review.ReviewCSVError,
        match="CSV extension",
    ):

        review.publish_review_csv(
            tmp_path / "review.json",
            b"content",
        )


def test_temporary_files_cleaned(
    tmp_path, package, cases
):

    review.export_dataset_review_csv(
        tmp_path / "review.csv",
        package,
        cases,
    )

    assert not list(tmp_path.glob("*.tmp"))


def test_publication_failure_cleans_temp_file(
    tmp_path, monkeypatch
):

    def fail(*args, **kwargs):

        raise OSError("Synthetic publication failure")

    monkeypatch.setattr(
        review.os,
        "link",
        fail,
    )

    path = tmp_path / "review.csv"

    with pytest.raises(
        review.ReviewCSVError,
        match="publication failed",
    ):

        review.publish_review_csv(
            path,
            b"content",
        )

    assert not path.exists()

    assert not list(tmp_path.glob("*.tmp"))

# CSV import validation tests.


@pytest.fixture
def dataset_csv(tmp_path, package, cases):

    path = tmp_path / "dataset_review.csv"

    review.export_dataset_review_csv(
        path,
        package,
        cases,
    )

    return path


@pytest.fixture
def leakage_csv(
    tmp_path, cases, report, adjudications
):

    path = tmp_path / "leakage_review.csv"

    review.export_leakage_review_csv(
        path,
        cases,
        report,
        adjudications,
    )

    return path


def edit_csv(path, columns, editor):

    rows = parse_csv(path.read_bytes())

    editor(rows)

    path.write_bytes(
        review.serialize_review_csv(
            columns,
            rows,
        )
    )


def import_dataset(path, package, cases, **kwargs):

    return importer.import_dataset_review_csv(
        path,
        package,
        cases,
        **kwargs,
    )


def import_leakage(
    path, cases, report, adjudications
):

    return importer.import_leakage_review_csv(
        path,
        cases,
        report,
        adjudications,
    )


def test_import_unchanged_dataset_csv(
    dataset_csv, package, cases
):

    result = import_dataset(
        dataset_csv, package, cases
    )

    assert result.changed_decisions == 0

    assert result.total_records == len(cases)


@pytest.mark.parametrize(
    "decision",
    ["approved", "rejected", "pending"],
)
def test_valid_dataset_decision_import(
    dataset_csv, package, cases, decision
):

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": decision
        }),
    )

    result = import_dataset(
        dataset_csv, package, cases
    )

    assert result.package.reviews.decisions[0].decision == (
        decision
    )


def test_import_preserves_original_package(
    dataset_csv, package, cases
):

    original = package.to_dict()

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": "approved"
        }),
    )

    import_dataset(
        dataset_csv, package, cases
    )

    assert package.to_dict() == original


def test_import_preserves_package_fingerprint(
    dataset_csv, package, cases
):

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": "approved"
        }),
    )

    result = import_dataset(
        dataset_csv, package, cases
    )

    assert result.package.package_sha256 == (
        package.package_sha256
    )


@pytest.mark.parametrize(
    "column,value",
    [
        ("reference_response", "Modified answer"),
        ("input_prompt", "Modified prompt"),
        ("content_sha256", "0" * 64),
        ("package_sha256", "0" * 64),
        ("reviewer", "Another reviewer"),
        ("partition", "calibration"),
        ("complete_case_content", "{}"),
    ],
)
def test_modified_immutable_field_rejected(
    dataset_csv, package, cases, column, value
):

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            column: value
        }),
    )

    with pytest.raises(
        review.ReviewCSVError,
        match="Immutable CSV field changed",
    ):

        import_dataset(
            dataset_csv, package, cases
        )


def test_missing_review_row_rejected(
    dataset_csv, package, cases
):

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows.pop(),
    )

    with pytest.raises(
        review.ReviewCSVError,
        match="identities do not match",
    ):

        import_dataset(
            dataset_csv, package, cases
        )


def test_duplicate_review_row_rejected(
    dataset_csv, package, cases
):

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows.append(
            dict(rows[0])
        ),
    )

    with pytest.raises(
        review.ReviewCSVError,
        match="Duplicate review row",
    ):

        import_dataset(
            dataset_csv, package, cases
        )


def test_unknown_case_id_rejected(
    dataset_csv, package, cases
):

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "test_case_id": "AP-UNKNOWN-999"
        }),
    )

    with pytest.raises(
        review.ReviewCSVError,
        match="identities do not match",
    ):

        import_dataset(
            dataset_csv, package, cases
        )


@pytest.mark.parametrize(
    "decision",
    ["", "invalid", "confirmed_leakage"],
)
def test_invalid_dataset_decision_rejected(
    dataset_csv, package, cases, decision
):

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": decision
        }),
    )

    with pytest.raises(
        review.ReviewCSVError,
        match="Unsupported review decision",
    ):

        import_dataset(
            dataset_csv, package, cases
        )


def test_reordered_rows_supported(
    dataset_csv, package, cases
):

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows.reverse(),
    )

    result = import_dataset(
        dataset_csv, package, cases
    )

    assert result.total_records == len(cases)


def test_reviewer_comments_imported(
    dataset_csv, package, cases
):

    rows = parse_csv(dataset_csv.read_bytes())

    case_id = rows[0]["test_case_id"]

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "reviewer_comments": "Verify answer wording."
        }),
    )

    result = import_dataset(
        dataset_csv, package, cases
    )

    assert result.reviewer_comments[case_id] == (
        "Verify answer wording."
    )


def test_blank_comment_preserves_existing_feedback(
    dataset_csv, package, cases
):

    case_id = package.cases[0].test_case_id

    result = import_dataset(
        dataset_csv,
        package,
        cases,
        existing_comments={
            case_id: "Previously recorded feedback."
        },
    )

    assert result.reviewer_comments[case_id] == (
        "Previously recorded feedback."
    )


def test_existing_comment_cannot_be_overwritten(
    dataset_csv, package, cases
):

    case_id = package.cases[0].test_case_id

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "reviewer_comments": "Different feedback."
        }),
    )

    with pytest.raises(
        review.ReviewCSVError,
        match="Existing reviewer comment differs",
    ):

        import_dataset(
            dataset_csv,
            package,
            cases,
            existing_comments={
                case_id: "Original feedback."
            },
        )


@pytest.mark.parametrize(
    "decision",
    ["pending", "rejected"],
)
def test_completed_approval_cannot_be_reversed(
    dataset_csv, package, cases, decision
):

    package.reviews.decisions[0].decision = (
        "approved"
    )

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": decision
        }),
    )

    with pytest.raises(
        review.ReviewCSVError,
        match="Completed decision cannot be changed",
    ):

        import_dataset(
            dataset_csv, package, cases
        )


def test_dataset_reimport_is_idempotent(
    dataset_csv, package, cases
):

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": "approved",
            "reviewer_comments": "Verified."
        }),
    )

    first = import_dataset(
        dataset_csv, package, cases
    )

    second = import_dataset(
        dataset_csv,
        first.package,
        cases,
        existing_comments=first.reviewer_comments,
    )

    assert second.changed_decisions == 0

    assert second.package.to_dict() == (
        first.package.to_dict()
    )

    assert second.reviewer_comments == (
        first.reviewer_comments
    )


@pytest.mark.parametrize(
    "decision",
    ["distinct_cases", "confirmed_leakage"],
)
def test_valid_leakage_decision_import(
    leakage_csv, cases, report,
    adjudications, decision
):

    edit_csv(
        leakage_csv,
        review.LEAKAGE_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": decision,
            "rationale": "Synthetic test rationale."
        }),
    )

    result = import_leakage(
        leakage_csv,
        cases,
        report,
        adjudications,
    )

    assert result.changed_decisions == 1

    assert result.adjudications.decisions[0].decision == (
        decision
    )

    assert adjudications.decisions[0].decision == (
        "pending"
    )


def test_missing_leakage_rationale_rejected(
    leakage_csv, cases, report, adjudications
):

    edit_csv(
        leakage_csv,
        review.LEAKAGE_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": "distinct_cases",
            "rationale": "   "
        }),
    )

    with pytest.raises(
        review.ReviewCSVError,
        match="Decision rationale required",
    ):

        import_leakage(
            leakage_csv,
            cases,
            report,
            adjudications,
        )


@pytest.mark.parametrize(
    "column,value",
    [
        ("screening_sha256", "0" * 64),
        ("first_content_sha256", "0" * 64),
        ("second_content_sha256", "0" * 64),
        ("lexical_score", "0.10"),
        ("semantic_score", "0.10"),
    ],
)
def test_modified_leakage_evidence_rejected(
    leakage_csv, cases, report,
    adjudications, column, value
):

    edit_csv(
        leakage_csv,
        review.LEAKAGE_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            column: value
        }),
    )

    with pytest.raises(
        review.ReviewCSVError,
        match="Immutable CSV field changed",
    ):

        import_leakage(
            leakage_csv,
            cases,
            report,
            adjudications,
        )


def test_leakage_reimport_is_idempotent(
    leakage_csv, cases, report, adjudications
):

    edit_csv(
        leakage_csv,
        review.LEAKAGE_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": "distinct_cases",
            "rationale": "Different HTTP status codes."
        }),
    )

    first = import_leakage(
        leakage_csv,
        cases,
        report,
        adjudications,
    )

    second = import_leakage(
        leakage_csv,
        cases,
        report,
        first.adjudications,
    )

    assert second.changed_decisions == 0

    assert second.adjudications == (
        first.adjudications
    )


def test_completed_leakage_rationale_protected(
    leakage_csv, cases, report, adjudications
):

    item = adjudications.decisions[0]

    item.decision = "distinct_cases"
    item.rationale = "Original rationale."

    edit_csv(
        leakage_csv,
        review.LEAKAGE_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": "distinct_cases",
            "rationale": "Modified rationale."
        }),
    )

    with pytest.raises(
        review.ReviewCSVError,
        match="rationale cannot be changed",
    ):

        import_leakage(
            leakage_csv,
            cases,
            report,
            adjudications,
        )


def test_empty_leakage_import_supported(
    tmp_path, cases
):

    report = LeakageReport(
        total_cases=len(cases),
        compared_pairs=1,
    )

    adjudications = prepare_leakage_adjudications(
        cases,
        report,
        "Synthetic Reviewer",
    )

    path = tmp_path / "empty_leakage.csv"

    review.export_leakage_review_csv(
        path,
        cases,
        report,
        adjudications,
    )

    result = import_leakage(
        path,
        cases,
        report,
        adjudications,
    )

    assert result.total_records == 0

    assert result.changed_decisions == 0


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"value,value\r\nfirst,second\r\n",
        b"unexpected\r\nvalue\r\n",
        b"first,second\r\nonly_one\r\n",
        b"first,second\r\na,b,c\r\n",
        b"first,second\r\n\"unclosed,b\r\n",
        b"\xff\xfe",
        b"first,second\r\na,\x00b\r\n",
    ],
)
def test_invalid_csv_structure_rejected(
    tmp_path, content
):

    path = tmp_path / "invalid.csv"

    path.write_bytes(content)

    with pytest.raises(review.ReviewCSVError):

        importer.parse_review_csv(
            path,
            ("first", "second"),
        )


def test_formula_protected_content_import(
    tmp_path
):

    case = make_case(
        input_prompt="=1+1",
        reference_response="2",
    )

    package = prepare_review_package(
        "batch_formula_test",
        [case],
        "Synthetic Reviewer",
    )

    path = tmp_path / "formula_review.csv"

    review.export_dataset_review_csv(
        path,
        package,
        [case],
    )

    result = import_dataset(
        path,
        package,
        [case],
    )

    assert result.total_records == 1

    assert result.package.cases[0].content[
        "input_prompt"
    ] == "=1+1"


def test_failed_import_preserves_source_csv(
    dataset_csv, package, cases
):

    edit_csv(
        dataset_csv,
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[-1].update({
            "decision": "invalid"
        }),
    )

    original_csv = dataset_csv.read_bytes()

    original_package = package.to_dict()

    with pytest.raises(review.ReviewCSVError):

        import_dataset(
            dataset_csv, package, cases
        )

    assert dataset_csv.read_bytes() == original_csv

    assert package.to_dict() == original_package

@pytest.fixture
def transaction_environment(
    tmp_path,
    package,
    cases,
    report,
    adjudications,
    dataset_csv,
    leakage_csv,
):

    root = tmp_path / "review_artifacts"

    root.mkdir()

    batch = package.batch_name

    package_path = (
        root / f"{batch}_review_package.json"
    )

    adjudication_path = (
        root / f"{batch}_adjudications.json"
    )

    comments_path = (
        root / f"{batch}_comments.json"
    )

    package_path.write_bytes(
        tx.json_bytes(package.to_dict())
    )

    adjudication_path.write_bytes(
        tx.json_bytes(
            adjudications.model_dump(mode="json")
        )
    )

    return {
        "dataset_csv": dataset_csv,
        "leakage_csv": leakage_csv,
        "package_path": package_path,
        "adjudication_path": adjudication_path,
        "comments_path": comments_path,
        "candidate_cases": cases,
        "screening_cases": cases,
        "report": report,
    }


def edit_transaction_decisions(environment):

    edit_csv(
        environment["dataset_csv"],
        review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": "approved",
            "reviewer_comments": "Synthetic verification."
        }),
    )

    edit_csv(
        environment["leakage_csv"],
        review.LEAKAGE_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": "distinct_cases",
            "rationale": "Different HTTP status codes."
        }),
    )


def test_validated_csv_decisions_persisted(
    transaction_environment,
):

    env = transaction_environment

    edit_transaction_decisions(env)

    result = tx.persist_review_decisions(**env)

    assert result.status == "committed"

    assert result.dataset_decisions_changed == 1
    assert result.leakage_decisions_changed == 1
    assert result.comments_changed == 1

    assert not result.release_authorized

    from alfred_pro.datasets.review_store import (
        load_review_package,
        load_leakage_adjudications,
    )

    package = load_review_package(
        env["package_path"]
    )

    adjudications = load_leakage_adjudications(
        env["adjudication_path"]
    )

    assert any(
        item.decision == "approved"
        for item in package.reviews.decisions
    )

    assert adjudications.decisions[0].decision == (
        "distinct_cases"
    )


def test_comments_bound_to_case_fingerprints(
    transaction_environment,
):

    import json

    env = transaction_environment

    edit_transaction_decisions(env)

    tx.persist_review_decisions(**env)

    comments = json.loads(
        env["comments_path"].read_bytes()
    )

    rows = parse_csv(
        env["dataset_csv"].read_bytes()
    )

    first = rows[0]

    assert comments["comments"][
        first["test_case_id"]
    ]["content_sha256"] == first["content_sha256"]


def test_invalid_second_import_preserves_both_artifacts(
    transaction_environment,
):

    env = transaction_environment

    edit_transaction_decisions(env)

    edit_csv(
        env["leakage_csv"],
        review.LEAKAGE_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "rationale": ""
        }),
    )

    before = {
        path: path.read_bytes()
        for path in (
            env["package_path"],
            env["adjudication_path"],
        )
    }

    with pytest.raises(review.ReviewCSVError):

        tx.persist_review_decisions(**env)

    for path, original in before.items():

        assert path.read_bytes() == original

    assert not env["comments_path"].exists()

    assert not (
        tx.transaction_root(
            env["package_path"].parent
        ) / "pending.json"
    ).exists()


def test_repeated_persistence_is_idempotent(
    transaction_environment,
):

    env = transaction_environment

    edit_transaction_decisions(env)

    first = tx.persist_review_decisions(**env)

    second = tx.persist_review_decisions(**env)

    assert first.status == "committed"

    assert second.status == "verified"

    assert second.transaction_id is None

    history = (
        tx.transaction_root(
            env["package_path"].parent
        ) / "history"
    )

    assert len(list(history.glob("*.json"))) == 1


def test_unchanged_csv_creates_no_transaction(
    transaction_environment,
):

    env = transaction_environment

    result = tx.persist_review_decisions(**env)

    assert result.status == "verified"

    assert result.transaction_id is None

    assert not env["comments_path"].exists()


def test_original_csv_files_preserved(
    transaction_environment,
):

    env = transaction_environment

    edit_transaction_decisions(env)

    before = {
        path: path.read_bytes()
        for path in (
            env["dataset_csv"],
            env["leakage_csv"],
        )
    }

    tx.persist_review_decisions(**env)

    for path, original in before.items():

        assert path.read_bytes() == original


def test_stale_comments_block_persistence(
    transaction_environment,
):

    import json

    env = transaction_environment

    edit_transaction_decisions(env)

    tx.persist_review_decisions(**env)

    payload = json.loads(
        env["comments_path"].read_bytes()
    )

    payload["package_sha256"] = "0" * 64

    env["comments_path"].write_bytes(
        tx.json_bytes(payload)
    )

    with pytest.raises(
        tx.ReviewTransactionError,
        match="Stale or invalid comments",
    ):

        tx.persist_review_decisions(**env)
