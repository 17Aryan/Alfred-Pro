"""Atomic and idempotent review artifact storage."""

import json
import os
import tempfile

from pathlib import Path
from typing import Callable, Literal

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.review_binding import (
    BoundReviewDecisions,
)
from alfred_pro.datasets.review_package import (
    ReviewPackage,
    ReviewCaseMaterial,
    validate_review_package,
)
from alfred_pro.datasets.adjudication import (
    LeakageAdjudications,
    validate_leakage_adjudications,
)
from alfred_pro.datasets.leakage import LeakageReport


PublicationStatus = Literal["created", "verified"]


class ReviewStoreError(Exception):
    """Raised when review artifact storage fails."""


def read_json_artifact(path: str | Path) -> dict:
    """Read an existing JSON artifact without modifying it."""

    path = Path(path)

    try:
        payload = json.loads(
            path.read_text(encoding="utf-8")
        )

    except (OSError, ValueError) as exc:
        raise ReviewStoreError(
            f"Unable to read review artifact: {path}"
        ) from exc

    if not isinstance(payload, dict):
        raise ReviewStoreError(
            f"Review artifact must be a JSON object: {path}"
        )

    return payload


def atomic_publish_json(
    path: str | Path,
    payload: dict,
    verify_existing: Callable[[Path], None],
) -> PublicationStatus:
    """Publish complete JSON without replacing existing files."""

    path = Path(path)

    if path.exists():
        verify_existing(path)
        return "verified"

    # Serialize before creating any filesystem artifacts.
    try:
        content = (
            json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ) + "\n"
        ).encode("utf-8")

    except (TypeError, ValueError) as exc:
        raise ReviewStoreError(
            "Review artifact serialization failed"
        ) from exc

    temp_path = None

    try:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=".review_write_",
            suffix=".tmp",
            delete=False,
        ) as file:

            temp_path = Path(file.name)

            file.write(content)
            file.flush()

            os.fsync(file.fileno())

        try:
            # Atomic, non-overwriting publication.
            os.link(temp_path, path)

        except FileExistsError:

            # Another writer may have published first.
            verify_existing(path)

            return "verified"

        return "created"

    except OSError as exc:
        raise ReviewStoreError(
            f"Review artifact publication failed: {path}"
        ) from exc

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def load_review_package(
    path: str | Path,
) -> ReviewPackage:
    """Restore a persisted review package."""

    payload = read_json_artifact(path)

    try:
        payload["cases"] = [
            ReviewCaseMaterial(**item)
            for item in payload["cases"]
        ]

        payload["reviews"] = (
            BoundReviewDecisions.model_validate(
                payload["reviews"]
            )
        )

        return ReviewPackage(**payload)

    except (KeyError, TypeError, ValueError) as exc:
        raise ReviewStoreError(
            f"Invalid review package structure: {path}"
        ) from exc


def load_leakage_adjudications(
    path: str | Path,
) -> LeakageAdjudications:
    """Restore persisted human adjudication decisions."""

    payload = read_json_artifact(path)

    try:
        return LeakageAdjudications.model_validate(
            payload
        )

    except ValueError as exc:
        raise ReviewStoreError(
            f"Invalid leakage adjudication artifact: {path}"
        ) from exc


def publish_review_package(
    path: str | Path,
    package: ReviewPackage,
    cases: list[GoldenTestCase],
) -> PublicationStatus:
    """Publish pending review material or verify existing work."""

    # Revalidate editable fields before publication.
    try:
        BoundReviewDecisions.model_validate(
            package.reviews.model_dump(mode="json")
        )

        validate_review_package(package, cases)

    except ValueError as exc:
        raise ReviewStoreError(
            "Invalid review decisions"
        ) from exc

    # Preparation must not introduce automatic approvals.
    if any(
        item.decision != "pending"
        for item in package.reviews.decisions
    ):
        raise ReviewStoreError(
            "New review packages must contain pending decisions"
        )

    def verify_existing(existing_path: Path):

        existing = load_review_package(
            existing_path
        )

        validate_review_package(
            existing,
            cases,
        )

        if (
            existing.package_sha256
            != package.package_sha256
        ):
            raise ReviewStoreError(
                "Existing review package differs. "
                "No files overwritten."
            )

        if (
            existing.reviews.reviewer
            != package.reviews.reviewer
        ):
            raise ReviewStoreError(
                "Existing review package reviewer differs"
            )

    return atomic_publish_json(
        path,
        package.to_dict(),
        verify_existing,
    )


def publish_leakage_adjudications(
    path: str | Path,
    adjudications: LeakageAdjudications,
    cases: list[GoldenTestCase],
    report: LeakageReport,
) -> PublicationStatus:
    """Publish pending adjudications or preserve existing decisions."""

    validate_leakage_adjudications(
        cases,
        report,
        adjudications,
        require_resolved=False,
    )

    if any(
        item.decision != "pending"
        or item.rationale.strip()
        for item in adjudications.decisions
    ):
        raise ReviewStoreError(
            "New adjudications must contain pending decisions"
        )

    def verify_existing(existing_path: Path):

        existing = load_leakage_adjudications(
            existing_path
        )

        validate_leakage_adjudications(
            cases,
            report,
            existing,
            require_resolved=False,
        )

        if (
            existing.screening_sha256
            != adjudications.screening_sha256
        ):
            raise ReviewStoreError(
                "Existing screening evidence differs"
            )

        if (
            existing.reviewer
            != adjudications.reviewer
        ):
            raise ReviewStoreError(
                "Existing adjudication reviewer differs"
            )

    return atomic_publish_json(
        path,
        adjudications.model_dump(mode="json"),
        verify_existing,
    )
