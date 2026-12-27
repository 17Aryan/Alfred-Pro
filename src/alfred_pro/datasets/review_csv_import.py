"""Validated imports of human dataset review decisions."""

import csv
import io

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from alfred_pro.datasets.schema import GoldenTestCase

from alfred_pro.datasets.review_binding import (
    BoundReviewDecisions,
)

from alfred_pro.datasets.review_package import (
    ReviewPackage,
    validate_review_package,
)

from alfred_pro.datasets.adjudication import (
    LeakageAdjudications,
    validate_leakage_adjudications,
)

from alfred_pro.datasets.leakage import LeakageReport

from alfred_pro.datasets.review_csv import (
    DATASET_REVIEW_COLUMNS,
    LEAKAGE_REVIEW_COLUMNS,
    DATASET_EDITABLE_COLUMNS,
    LEAKAGE_EDITABLE_COLUMNS,
    ReviewCSVError,
    build_dataset_review_rows,
    build_leakage_review_rows,
    safe_csv_cell,
)


@dataclass
class DatasetReviewImportResult:
    """Validated dataset review decisions."""

    package: ReviewPackage

    reviewer_comments: dict[str, str]

    changed_decisions: int

    total_records: int


@dataclass
class LeakageReviewImportResult:
    """Validated leakage adjudication decisions."""

    adjudications: LeakageAdjudications

    changed_decisions: int

    total_records: int


def parse_review_csv(
    path: str | Path,
    columns: tuple[str, ...],
) -> list[dict[str, str]]:
    """Read CSV with strict structural validation."""

    path = Path(path)

    if path.suffix.lower() != ".csv":
        raise ReviewCSVError(
            "Review input must use a CSV extension"
        )

    try:

        content = path.read_bytes().decode(
            "utf-8-sig"
        )

        if "\x00" in content:
            raise ReviewCSVError(
                "CSV contains null characters"
            )

        reader = csv.DictReader(
            io.StringIO(content, newline=""),
            strict=True,
        )

        headers = reader.fieldnames

        if not headers:
            raise ReviewCSVError(
                "CSV header is missing"
            )

        if len(headers) != len(set(headers)):
            raise ReviewCSVError(
                "Duplicate CSV columns"
            )

        if set(headers) != set(columns):
            raise ReviewCSVError(
                "CSV columns do not match schema"
            )

        rows = []

        for row in reader:

            if None in row or any(
                value is None
                for value in row.values()
            ):
                raise ReviewCSVError(
                    f"Invalid CSV row at line "
                    f"{reader.line_num}"
                )

            rows.append(row)

        return rows

    except (OSError, UnicodeError, csv.Error) as exc:

        raise ReviewCSVError(
            f"Unable to parse review CSV: {path}"
        ) from exc


def index_review_rows(
    rows: list[dict[str, str]],
    identity_column: str,
) -> dict[str, dict[str, str]]:
    """Index rows without silently accepting duplicates."""

    indexed = {}

    for row in rows:

        identity = row.get(identity_column)

        if not identity or not identity.strip():
            raise ReviewCSVError(
                f"Missing row identity: "
                f"{identity_column}"
            )

        if identity in indexed:
            raise ReviewCSVError(
                f"Duplicate review row: {identity}"
            )

        indexed[identity] = row

    return indexed


def validate_immutable_rows(
    imported_rows: list[dict[str, str]],
    expected_rows: list[dict[str, str]],
    *,
    identity_column: str,
    editable_columns: set[str],
) -> dict[str, dict[str, str]]:
    """Compare imported rows against authoritative material."""

    imported = index_review_rows(
        imported_rows,
        identity_column,
    )

    expected = index_review_rows(
        expected_rows,
        identity_column,
    )

    missing = set(expected) - set(imported)

    unexpected = set(imported) - set(expected)

    if missing or unexpected:

        raise ReviewCSVError(
            "Review row identities do not match. "
            f"Missing: {sorted(missing)}; "
            f"Unexpected: {sorted(unexpected)}"
        )

    for identity, original in expected.items():

        current = imported[identity]

        if set(current) != set(original):
            raise ReviewCSVError(
                f"CSV row columns differ: {identity}"
            )

        for column, value in original.items():

            if column in editable_columns:
                continue

            if current[column] != value:
                raise ReviewCSVError(
                    f"Immutable CSV field changed: "
                    f"{identity}, column={column}"
                )

    return imported


def validate_decision_transition(
    existing: str,
    imported: str,
    allowed: set[str],
) -> str:
    """Reject invalid decisions and accidental reversals."""

    decision = imported.strip().lower()

    if existing not in allowed:
        raise ReviewCSVError(
            f"Invalid existing decision: {existing}"
        )

    if decision not in allowed:
        raise ReviewCSVError(
            f"Unsupported review decision: {imported}"
        )

    if existing != "pending" and decision != existing:

        raise ReviewCSVError(
            "Completed decision cannot be changed: "
            f"{existing} -> {decision}"
        )

    return decision


def import_dataset_review_csv(
    path: str | Path,
    package: ReviewPackage,
    cases: list[GoldenTestCase],
    *,
    existing_comments: dict[str, str] | None = None,
) -> DatasetReviewImportResult:
    """Validate dataset decisions without modifying source artifacts."""

    expected_rows = build_dataset_review_rows(
        package,
        cases,
    )

    imported_rows = parse_review_csv(
        path,
        DATASET_REVIEW_COLUMNS,
    )

    indexed = validate_immutable_rows(
        imported_rows,
        expected_rows,
        identity_column="test_case_id",
        editable_columns=DATASET_EDITABLE_COLUMNS,
    )

    updated = deepcopy(package)

    comments = dict(existing_comments or {})

    if set(comments) - set(indexed):
        raise ReviewCSVError(
            "Existing comments contain unknown case IDs"
        )

    changed = 0

    for item in updated.reviews.decisions:

        row = indexed[item.test_case_id]

        decision = validate_decision_transition(
            item.decision,
            row["decision"],
            {"pending", "approved", "rejected"},
        )

        if decision != item.decision:
            changed += 1

        item.decision = decision

        comment = row["reviewer_comments"].strip()

        # Blank cells must not erase existing feedback.
        if comment:

            previous = comments.get(
                item.test_case_id,
                "",
            )

            if previous and comment not in {
                previous,
                safe_csv_cell(previous),
            }:
                raise ReviewCSVError(
                    "Existing reviewer comment differs: "
                    f"{item.test_case_id}"
                )

            comments[item.test_case_id] = (
                previous or comment
            )

    # Revalidate editable Pydantic fields.
    updated.reviews = (
        BoundReviewDecisions.model_validate(
            updated.reviews.model_dump(mode="json")
        )
    )

    validate_review_package(
        updated,
        cases,
    )

    return DatasetReviewImportResult(
        package=updated,
        reviewer_comments=comments,
        changed_decisions=changed,
        total_records=len(indexed),
    )


def import_leakage_review_csv(
    path: str | Path,
    cases: list[GoldenTestCase],
    report: LeakageReport,
    adjudications: LeakageAdjudications,
) -> LeakageReviewImportResult:
    """Validate human leakage decisions without publishing."""

    expected_rows = build_leakage_review_rows(
        cases,
        report,
        adjudications,
    )

    imported_rows = parse_review_csv(
        path,
        LEAKAGE_REVIEW_COLUMNS,
    )

    indexed = validate_immutable_rows(
        imported_rows,
        expected_rows,
        identity_column="finding_id",
        editable_columns=LEAKAGE_EDITABLE_COLUMNS,
    )

    updated = adjudications.model_copy(
        deep=True
    )

    changed = 0

    for item in updated.decisions:

        row = indexed[item.finding_id]

        decision = validate_decision_transition(
            item.decision,
            row["decision"],
            {
                "pending",
                "distinct_cases",
                "confirmed_leakage",
            },
        )

        rationale = row["rationale"].strip()

        if item.decision != "pending":

            if rationale not in {
                item.rationale,
                safe_csv_cell(item.rationale),
            }:
                raise ReviewCSVError(
                    "Completed adjudication rationale "
                    f"cannot be changed: {item.finding_id}"
                )

            rationale = item.rationale

        elif (
            item.rationale
            and rationale == safe_csv_cell(item.rationale)
        ):
            rationale = item.rationale

        if decision != "pending" and not rationale:
            raise ReviewCSVError(
                f"Decision rationale required: "
                f"{item.finding_id}"
            )

        if decision != item.decision:
            changed += 1

        item.decision = decision
        item.rationale = rationale

    updated = LeakageAdjudications.model_validate(
        updated.model_dump(mode="json")
    )

    validate_leakage_adjudications(
        cases,
        report,
        updated,
        require_resolved=False,
    )

    return LeakageReviewImportResult(
        adjudications=updated,
        changed_decisions=changed,
        total_records=len(indexed),
    )
