"""Human-readable CSV exports for dataset review."""

import csv
import io
import json
import os
import tempfile

from pathlib import Path
from typing import Any

from alfred_pro.datasets.schema import GoldenTestCase

from alfred_pro.datasets.fingerprint import (
    calculate_case_fingerprint,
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


CSV_SCHEMA_VERSION = "1.0.0"


class ReviewCSVError(Exception):
    """Raised when CSV review processing fails."""


DATASET_REVIEW_COLUMNS = (
    "csv_schema_version",
    "batch_name",
    "package_sha256",
    "test_case_id",
    "content_sha256",
    "reviewer",
    "partition",
    "category",
    "difficulty",
    "severity",
    "input_prompt",
    "conversation",
    "reference_context",
    "reference_response",
    "acceptable_variations",
    "expected_facts",
    "prohibited_claims",
    "evaluation_criteria",
    "expected_behavior",
    "applicable_evaluators",
    "complete_case_content",
    "decision",
    "reviewer_comments",
)


LEAKAGE_REVIEW_COLUMNS = (
    "csv_schema_version",
    "screening_sha256",
    "finding_id",
    "reviewer",
    "first_case_id",
    "first_content_sha256",
    "first_partition",
    "first_case_content",
    "second_case_id",
    "second_content_sha256",
    "second_partition",
    "second_case_content",
    "cross_partition",
    "detection_methods",
    "lexical_score",
    "semantic_score",
    "severity",
    "decision",
    "rationale",
)


DATASET_EDITABLE_COLUMNS = {
    "decision",
    "reviewer_comments",
}


LEAKAGE_EDITABLE_COLUMNS = {
    "decision",
    "rationale",
}


def safe_csv_cell(value: Any) -> str:
    """Serialize values and protect spreadsheet cells."""

    if value is None:
        text = ""

    elif isinstance(value, str):
        text = value

    else:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )

    # Protect against formula interpretation,
    # including leading whitespace and control characters.
    stripped = text.lstrip()

    if (
        stripped.startswith(("=", "+", "-", "@"))
        or text.startswith(("\t", "\r", "\n", "'"))
    ):
        text = "'" + text

    return text


def build_dataset_review_rows(
    package: ReviewPackage,
    cases: list[GoldenTestCase],
) -> list[dict[str, str]]:
    """Build human-readable rows from validated review material."""

    validate_review_package(
        package,
        cases,
    )

    decisions = {
        item.test_case_id: item
        for item in package.reviews.decisions
    }

    rows = []

    for material in sorted(
        package.cases,
        key=lambda item: item.test_case_id,
    ):

        content = material.content

        decision = decisions[
            material.test_case_id
        ]

        row = {
            "csv_schema_version": CSV_SCHEMA_VERSION,
            "batch_name": package.batch_name,
            "package_sha256": package.package_sha256,
            "test_case_id": material.test_case_id,
            "content_sha256": material.content_sha256,
            "reviewer": package.reviews.reviewer,
            "complete_case_content": content,
            "decision": decision.decision,
            "reviewer_comments": "",
        }

        # Reuse existing case fields dynamically.
        for column in DATASET_REVIEW_COLUMNS:

            if column not in row:
                row[column] = content.get(column)

        rows.append({
            column: safe_csv_cell(row[column])
            for column in DATASET_REVIEW_COLUMNS
        })

    return rows


def build_leakage_review_rows(
    cases: list[GoldenTestCase],
    report: LeakageReport,
    adjudications: LeakageAdjudications,
) -> list[dict[str, str]]:
    """Build review rows for actual screening findings."""

    validate_leakage_adjudications(
        cases,
        report,
        adjudications,
        require_resolved=False,
    )

    case_map = {
        case.test_case_id: case
        for case in cases
    }

    findings = {
        tuple(sorted([
            item.first_case_id,
            item.second_case_id,
        ])): item
        for item in report.findings
    }

    rows = []

    for decision in sorted(
        adjudications.decisions,
        key=lambda item: item.finding_id,
    ):

        first = case_map[
            decision.first_case_id
        ]

        second = case_map[
            decision.second_case_id
        ]

        pair = tuple(sorted([
            first.test_case_id,
            second.test_case_id,
        ]))

        finding = findings[pair]

        row = {
            "csv_schema_version": CSV_SCHEMA_VERSION,
            "screening_sha256": (
                adjudications.screening_sha256
            ),
            "finding_id": decision.finding_id,
            "reviewer": adjudications.reviewer,
            "first_case_id": first.test_case_id,
            "first_content_sha256": (
                calculate_case_fingerprint(first)
            ),
            "first_partition": first.partition.value,
            "first_case_content": first.model_dump(
                mode="json",
                exclude={"review_status", "reviewer"},
            ),
            "second_case_id": second.test_case_id,
            "second_content_sha256": (
                calculate_case_fingerprint(second)
            ),
            "second_partition": second.partition.value,
            "second_case_content": second.model_dump(
                mode="json",
                exclude={"review_status", "reviewer"},
            ),
            "cross_partition": finding.cross_partition,
            "detection_methods": (
                finding.detection_methods
            ),
            "lexical_score": finding.lexical_score,
            "semantic_score": finding.semantic_score,
            "severity": finding.severity,
            "decision": decision.decision,
            "rationale": decision.rationale,
        }

        rows.append({
            column: safe_csv_cell(row[column])
            for column in LEAKAGE_REVIEW_COLUMNS
        })

    return rows


def serialize_review_csv(
    columns: tuple[str, ...],
    rows: list[dict[str, str]],
) -> bytes:
    """Serialize CSV using Excel-compatible UTF-8."""

    stream = io.StringIO(newline="")

    writer = csv.DictWriter(
        stream,
        fieldnames=columns,
        quoting=csv.QUOTE_ALL,
        lineterminator="\r\n",
    )

    writer.writeheader()

    expected = set(columns)

    for row in rows:

        if set(row) != expected:
            raise ReviewCSVError(
                "CSV row columns do not match schema"
            )

        writer.writerow(row)

    # UTF-8 BOM improves compatibility with Excel.
    return stream.getvalue().encode("utf-8-sig")


def publish_review_csv(
    path: str | Path,
    content: bytes,
) -> str:
    """Publish a CSV without overwriting human review work."""

    path = Path(path)

    if path.suffix.lower() != ".csv":
        raise ReviewCSVError(
            "Review output must use a CSV extension"
        )

    if not content:
        raise ReviewCSVError(
            "Cannot publish empty CSV content"
        )

    def verify_existing():

        if path.read_bytes() != content:
            raise ReviewCSVError(
                f"Existing CSV differs: {path}. "
                "Human review work has been preserved."
            )

        return "verified"

    if path.exists():
        return verify_existing()

    temp_path = None

    try:

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=".review_csv_",
            suffix=".tmp",
            delete=False,
        ) as file:

            temp_path = Path(file.name)

            file.write(content)
            file.flush()

            os.fsync(file.fileno())

        try:
            os.link(temp_path, path)

        except FileExistsError:
            return verify_existing()

        return "created"

    except OSError as exc:

        raise ReviewCSVError(
            f"CSV publication failed: {path}"
        ) from exc

    finally:

        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def export_dataset_review_csv(
    path: str | Path,
    package: ReviewPackage,
    cases: list[GoldenTestCase],
) -> str:
    """Export dataset review material safely."""

    rows = build_dataset_review_rows(
        package,
        cases,
    )

    content = serialize_review_csv(
        DATASET_REVIEW_COLUMNS,
        rows,
    )

    return publish_review_csv(
        path,
        content,
    )


def export_leakage_review_csv(
    path: str | Path,
    cases: list[GoldenTestCase],
    report: LeakageReport,
    adjudications: LeakageAdjudications,
) -> str:
    """Export leakage adjudication material safely."""

    rows = build_leakage_review_rows(
        cases,
        report,
        adjudications,
    )

    content = serialize_review_csv(
        LEAKAGE_REVIEW_COLUMNS,
        rows,
    )

    return publish_review_csv(
        path,
        content,
    )
