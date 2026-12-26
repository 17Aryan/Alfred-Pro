"""Content-bound human review validation."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.approval import (
    DatasetApprovalError,
    ReviewDecisions,
    approve_cases,
)
from alfred_pro.datasets.fingerprint import (
    FINGERPRINT_VERSION,
    calculate_collection_fingerprints,
)


class ReviewBindingError(DatasetApprovalError):
    """Raised when content-bound review validation fails."""


class BoundReviewDecision(BaseModel):
    """Human decision linked to exact case content."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    test_case_id: str = Field(min_length=1)

    decision: Literal[
        "pending",
        "approved",
        "rejected",
    ]

    content_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )


class BoundReviewDecisions(BaseModel):
    """Versioned collection of content-bound decisions."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    schema_version: Literal["2.0.0"] = "2.0.0"

    fingerprint_version: Literal["1.0.0"]

    reviewer: str = Field(min_length=1)

    decisions: list[BoundReviewDecision] = Field(
        min_length=1
    )


def load_bound_reviews(
    path: str | Path,
) -> BoundReviewDecisions:
    """Load and validate content-bound review metadata."""

    try:
        return BoundReviewDecisions.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )

    except (OSError, ValueError) as exc:
        raise ReviewBindingError(
            f"Invalid content-bound review file: {exc}"
        ) from exc


def prepare_review_template(
    cases: list[GoldenTestCase],
    reviewer: str,
) -> BoundReviewDecisions:
    """Prepare pending decisions without approving cases."""

    if not cases:
        raise ReviewBindingError(
            "Cannot prepare an empty review"
        )

    if any(
        case.review_status.value != "draft"
        for case in cases
    ):
        raise ReviewBindingError(
            "Review templates require draft records"
        )

    try:
        fingerprints = (
            calculate_collection_fingerprints(cases)
        )

        return BoundReviewDecisions(
            fingerprint_version=FINGERPRINT_VERSION,
            reviewer=reviewer,
            decisions=[
                BoundReviewDecision(
                    test_case_id=case_id,
                    decision="pending",
                    content_sha256=digest,
                )
                for case_id, digest in fingerprints.items()
            ],
        )

    except ValueError as exc:
        raise ReviewBindingError(
            f"Unable to prepare review: {exc}"
        ) from exc


def validate_review_bindings(
    cases: list[GoldenTestCase],
    reviews: BoundReviewDecisions,
) -> None:
    """Reject incomplete, duplicate or stale decisions."""

    if not cases:
        raise ReviewBindingError(
            "No cases supplied for review validation"
        )

    if reviews.fingerprint_version != FINGERPRINT_VERSION:
        raise ReviewBindingError(
            "Unsupported fingerprint version"
        )

    try:
        expected = (
            calculate_collection_fingerprints(cases)
        )

    except ValueError as exc:
        raise ReviewBindingError(str(exc)) from exc

    decision_ids = [
        item.test_case_id
        for item in reviews.decisions
    ]

    if len(decision_ids) != len(set(decision_ids)):
        raise ReviewBindingError(
            "Duplicate review decision IDs"
        )

    unknown = set(decision_ids) - set(expected)
    missing = set(expected) - set(decision_ids)

    if unknown:
        raise ReviewBindingError(
            f"Unknown review IDs: {sorted(unknown)}"
        )

    if missing:
        raise ReviewBindingError(
            f"Missing review decisions: {sorted(missing)}"
        )

    for item in reviews.decisions:

        case_id = item.test_case_id

        if item.content_sha256 != expected[case_id]:
            raise ReviewBindingError(
                f"{case_id}: stale review fingerprint. "
                "Human review is required again."
            )

        if item.decision != "approved":
            raise ReviewBindingError(
                f"{case_id}: not approved "
                f"({item.decision})"
            )


def approve_content_bound_cases(
    cases: list[GoldenTestCase],
    reviews: BoundReviewDecisions,
) -> list[GoldenTestCase]:
    """Validate content hashes before applying approvals."""

    validate_review_bindings(
        cases,
        reviews,
    )

    # Adapt validated decisions to the existing engine.
    legacy_reviews = ReviewDecisions.model_validate({
        "reviewer": reviews.reviewer,
        "decisions": [
            {
                "test_case_id": item.test_case_id,
                "decision": item.decision,
            }
            for item in reviews.decisions
        ],
    })

    # Reuse existing schema, integrity, review
    # and partition validation.
    approved = approve_cases(
        cases,
        legacy_reviews,
    )

    before = calculate_collection_fingerprints(
        cases
    )

    after = calculate_collection_fingerprints(
        approved
    )

    if before != after:
        raise ReviewBindingError(
            "Case content changed during approval"
        )

    return approved
