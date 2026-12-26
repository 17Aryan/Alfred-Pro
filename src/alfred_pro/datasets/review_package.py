"""Prepare content-bound human review packages."""

import hashlib
import json

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from alfred_pro.datasets.schema import (
    GoldenTestCase,
    ReviewStatus,
)
from alfred_pro.datasets.fingerprint import (
    FINGERPRINT_VERSION,
    calculate_case_fingerprint,
    canonical_case_content,
)
from alfred_pro.datasets.review_binding import (
    BoundReviewDecisions,
    prepare_review_template,
)
from alfred_pro.datasets.leakage import (
    LeakageReport,
)


PACKAGE_VERSION = "1.0.0"


class ReviewPackageError(Exception):
    """Raised when review package validation fails."""


@dataclass
class ReviewCaseMaterial:
    """Exact content presented to a human reviewer."""

    test_case_id: str
    content_sha256: str
    content: dict[str, Any]


@dataclass
class ReviewPackage:
    """Review material, decisions and screening evidence."""

    schema_version: str
    fingerprint_version: str

    batch_name: str
    total_cases: int

    partition_counts: dict[str, int]
    category_counts: dict[str, int]

    cases: list[ReviewCaseMaterial]

    reviews: BoundReviewDecisions

    leakage_report: dict[str, Any] | None

    package_sha256: str = ""

    def to_dict(self) -> dict:

        result = asdict(self)

        result["reviews"] = (
            self.reviews.model_dump(mode="json")
        )

        return result


def calculate_package_fingerprint(
    package: ReviewPackage,
) -> str:
    """Hash immutable review material and screening evidence."""

    payload = package.to_dict()

    # Human decisions are editable.
    # They are validated separately before approval.
    payload.pop("reviews")

    # A fingerprint must not include itself.
    payload.pop("package_sha256")

    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(
        serialized
    ).hexdigest()


def prepare_review_package(
    batch_name: str,
    cases: list[GoldenTestCase],
    reviewer: str,
    *,
    leakage_report: LeakageReport | None = None,
) -> ReviewPackage:
    """Prepare pending review decisions for draft records."""

    if not batch_name.strip():
        raise ReviewPackageError(
            "Batch name is required"
        )

    if not reviewer.strip():
        raise ReviewPackageError(
            "Reviewer is required"
        )

    if not cases:
        raise ReviewPackageError(
            "Cannot prepare an empty review package"
        )

    if any(
        case.review_status != ReviewStatus.DRAFT
        or case.reviewer is not None
        for case in cases
    ):
        raise ReviewPackageError(
            "Review packages require unreviewed drafts"
        )

    ids = [
        case.test_case_id
        for case in cases
    ]

    if len(ids) != len(set(ids)):
        raise ReviewPackageError(
            "Duplicate case IDs in review package"
        )

    # Stable ordering makes repeated preparation
    # independent of dataset loading order.
    ordered_cases = sorted(
        cases,
        key=lambda case: case.test_case_id,
    )

    reviews = prepare_review_template(
        ordered_cases,
        reviewer.strip(),
    )

    material = []

    for case in ordered_cases:

        canonical = json.loads(
            canonical_case_content(case)
        )

        material.append(
            ReviewCaseMaterial(
                test_case_id=case.test_case_id,
                content_sha256=(
                    calculate_case_fingerprint(case)
                ),
                content=canonical["case"],
            )
        )

    evidence = None

    if leakage_report is not None:

        evidence = leakage_report.to_dict()

        # Keep findings involving at least one
        # candidate case in this review package.
        candidate_ids = set(ids)

        evidence["findings"] = [
            finding
            for finding in evidence["findings"]
            if (
                finding["first_case_id"] in candidate_ids
                or finding["second_case_id"] in candidate_ids
            )
        ]

        evidence["cross_partition_findings"] = sum(
            finding["cross_partition"]
            for finding in evidence["findings"]
        )

        evidence["review_required"] = bool(
            evidence["findings"]
        )

    package = ReviewPackage(
        schema_version=PACKAGE_VERSION,
        fingerprint_version=FINGERPRINT_VERSION,
        batch_name=batch_name.strip(),
        total_cases=len(ordered_cases),
        partition_counts=dict(Counter(
            case.partition.value
            for case in ordered_cases
        )),
        category_counts=dict(Counter(
            case.category.value
            for case in ordered_cases
        )),
        cases=material,
        reviews=reviews,
        leakage_report=evidence,
    )

    package.package_sha256 = (
        calculate_package_fingerprint(package)
    )

    return package


def validate_review_package(
    package: ReviewPackage,
    cases: list[GoldenTestCase],
) -> None:
    """Validate review material against current draft content."""

    if package.schema_version != PACKAGE_VERSION:
        raise ReviewPackageError(
            "Unsupported package version"
        )

    if package.fingerprint_version != FINGERPRINT_VERSION:
        raise ReviewPackageError(
            "Unsupported fingerprint version"
        )

    if (
        calculate_package_fingerprint(package)
        != package.package_sha256
    ):
        raise ReviewPackageError(
            "Review package fingerprint mismatch"
        )

    if not cases:
        raise ReviewPackageError(
            "Current draft collection is empty"
        )

    if any(
        case.review_status != ReviewStatus.DRAFT
        or case.reviewer is not None
        for case in cases
    ):
        raise ReviewPackageError(
            "Current collection must contain unreviewed drafts"
        )

    expected = {
        case.test_case_id:
            calculate_case_fingerprint(case)
        for case in cases
    }

    if len(expected) != len(cases):
        raise ReviewPackageError(
            "Duplicate current case IDs"
        )

    recorded = {
        item.test_case_id: item.content_sha256
        for item in package.cases
    }

    if len(recorded) != len(package.cases):
        raise ReviewPackageError(
            "Duplicate package case IDs"
        )

    if package.total_cases != len(expected):
        raise ReviewPackageError(
            "Review package record count mismatch"
        )

    if expected != recorded:
        raise ReviewPackageError(
            "Current dataset differs from reviewed content"
        )

    # Verify the displayed review material itself.
    for item in package.cases:

        payload = {
            "fingerprint_version": FINGERPRINT_VERSION,
            "case": item.content,
        }

        digest = hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

        if digest != item.content_sha256:
            raise ReviewPackageError(
                f"Review material mismatch: "
                f"{item.test_case_id}"
            )

    decisions = package.reviews.decisions

    decision_ids = [
        item.test_case_id
        for item in decisions
    ]

    if len(decision_ids) != len(set(decision_ids)):
        raise ReviewPackageError(
            "Duplicate review decisions"
        )

    if set(decision_ids) != set(expected):
        raise ReviewPackageError(
            "Review decision IDs do not match dataset"
        )

    for item in decisions:

        if item.content_sha256 != expected[item.test_case_id]:
            raise ReviewPackageError(
                f"Stale review decision: "
                f"{item.test_case_id}"
            )
