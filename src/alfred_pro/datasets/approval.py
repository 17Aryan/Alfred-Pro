"""Reusable human-reviewed dataset approval engine."""

import json
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from alfred_pro.datasets.schema import (
    GoldenTestCase,
    ReviewStatus,
)
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.integrity import (
    validate_dataset_integrity,
)
from alfred_pro.datasets.partitioning import (
    validate_partitions,
)


class DatasetApprovalError(Exception):
    """Raised when dataset approval requirements fail."""


class ReviewDecision(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    test_case_id: str = Field(min_length=1)
    decision: ReviewStatus


class ReviewDecisions(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    reviewer: str = Field(min_length=1)
    decisions: list[ReviewDecision] = Field(min_length=1)


def load_review_decisions(
    path: str | Path,
) -> ReviewDecisions:
    """Load and validate human review decisions."""

    try:
        return ReviewDecisions.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise DatasetApprovalError(
            f"Invalid review decision file: {exc}"
        ) from exc


def approve_cases(
    cases: list[GoldenTestCase],
    reviews: ReviewDecisions,
) -> list[GoldenTestCase]:
    """Apply explicit human approvals without changing drafts."""

    if not cases:
        raise DatasetApprovalError("No draft cases supplied")

    case_ids = [case.test_case_id for case in cases]

    if len(case_ids) != len(set(case_ids)):
        raise DatasetApprovalError(
            "Duplicate dataset case IDs"
        )

    decision_ids = [
        decision.test_case_id
        for decision in reviews.decisions
    ]

    if len(decision_ids) != len(set(decision_ids)):
        raise DatasetApprovalError(
            "Duplicate review decision IDs"
        )

    unknown = set(decision_ids) - set(case_ids)
    missing = set(case_ids) - set(decision_ids)

    if unknown:
        raise DatasetApprovalError(
            f"Unknown review IDs: {sorted(unknown)}"
        )

    if missing:
        raise DatasetApprovalError(
            f"Missing review decisions: {sorted(missing)}"
        )

    decisions = {
        decision.test_case_id: decision.decision
        for decision in reviews.decisions
    }

    approved = []

    for case in cases:
        if case.review_status != ReviewStatus.DRAFT:
            raise DatasetApprovalError(
                f"{case.test_case_id}: source is not a draft"
            )

        if decisions[case.test_case_id] != ReviewStatus.APPROVED:
            raise DatasetApprovalError(
                f"{case.test_case_id}: not approved"
            )

        record = case.model_dump(mode="json")

        record["review_status"] = ReviewStatus.APPROVED.value
        record["reviewer"] = reviews.reviewer

        approved.append(
            GoldenTestCase.model_validate(record)
        )

    # Validate each partition and version separately.
    groups = {}

    for case in approved:
        key = (
            case.partition.value,
            case.dataset_version,
        )
        groups.setdefault(key, []).append(case)

    for group in groups.values():
        report = validate_dataset_integrity(group)

        if not report.is_valid or report.warning_count:
            raise DatasetApprovalError(
                f"Integrity validation failed: {report.issues}"
            )

    partition_report = validate_partitions(approved)

    if not partition_report.is_valid:
        raise DatasetApprovalError(
            f"Partition leakage: "
            f"{partition_report.leakage_issues}"
        )

    return approved


def verify_existing_release(
    path: str | Path,
    cases: list[GoldenTestCase],
) -> bool:
    """Return False if missing; reject conflicting output."""

    path = Path(path)

    if not path.exists():
        return False

    try:
        existing = load_dataset(path)
    except Exception as exc:
        raise DatasetApprovalError(
            f"Existing release is invalid: {path}. "
            "No files overwritten."
        ) from exc

    actual = [
        case.model_dump(mode="json")
        for case in existing
    ]

    expected = [
        case.model_dump(mode="json")
        for case in cases
    ]

    if actual != expected:
        raise DatasetApprovalError(
            f"Existing release differs: {path}. "
            "No files overwritten."
        )

    return True


def save_approved_release(
    path: str | Path,
    cases: list[GoldenTestCase],
) -> str:
    """Safely publish or verify an approved dataset."""

    path = Path(path)

    if not cases:
        raise DatasetApprovalError(
            "Cannot publish an empty release"
        )

    if any(
        case.review_status != ReviewStatus.APPROVED
        or not case.reviewer
        or not case.reviewer.strip()
        for case in cases
    ):
        raise DatasetApprovalError(
            "Release contains unapproved records"
        )

    if verify_existing_release(path, cases):
        return "verified"

    path.parent.mkdir(parents=True, exist_ok=True)

    payload = json.dumps(
        [
            case.model_dump(mode="json")
            for case in cases
        ],
        indent=2,
        ensure_ascii=False,
    )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())

        # Publish without overwriting an existing target.
        try:
            os.link(temp_path, path)
        except FileExistsError:
            verify_existing_release(path, cases)
            return "verified"

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    verify_existing_release(path, cases)

    return "created"
