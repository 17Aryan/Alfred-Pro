"""Safe preparation of approved dataset releases."""

import os
import tempfile
from pathlib import Path

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.integrity import (
    validate_dataset_integrity,
)
from alfred_pro.datasets.review import validate_reviews
from alfred_pro.datasets.versioning import (
    DatasetManifest,
    create_manifest,
    verify_manifest,
)


class DatasetReleaseError(Exception):
    """Raised when release preparation fails."""


def validate_approved_dataset(
    dataset_path: str | Path,
):
    """Validate a dataset before manifest publication."""

    path = Path(dataset_path)
    cases = load_dataset(path)

    if not cases:
        raise DatasetReleaseError(
            f"Empty dataset: {path}"
        )

    review = validate_reviews(cases)

    if not review.is_valid:
        raise DatasetReleaseError(
            f"Review validation failed: {review.issues}"
        )

    integrity = validate_dataset_integrity(cases)

    if not integrity.is_valid or integrity.warning_count:
        raise DatasetReleaseError(
            f"Integrity validation failed: "
            f"{integrity.issues}"
        )

    if any(
        case.partition.value != path.parent.name
        for case in cases
    ):
        raise DatasetReleaseError(
            f"Partition mismatch: {path}"
        )

    return cases


def verify_release_manifest(
    dataset_path: str | Path,
    manifest_path: str | Path,
) -> DatasetManifest:
    """Validate an existing release manifest."""

    dataset_path = Path(dataset_path)
    manifest_path = Path(manifest_path)

    try:
        if verify_manifest(
            dataset_path,
            manifest_path,
        ) is not True:
            raise DatasetReleaseError(
                "Manifest verification returned false"
            )

        return DatasetManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )

    except Exception as exc:
        raise DatasetReleaseError(
            f"Manifest verification failed: "
            f"{manifest_path}: {exc}. "
            "No existing files overwritten."
        ) from exc


def prepare_release_manifest(
    dataset_path: str | Path,
    manifest_path: str | Path,
    dataset_name: str,
    source: str,
    description: str,
) -> tuple[DatasetManifest, str]:
    """Create or verify a manifest without overwriting."""

    dataset_path = Path(dataset_path)
    manifest_path = Path(manifest_path)

    if dataset_path.resolve() == manifest_path.resolve():
        raise DatasetReleaseError(
            "Dataset and manifest paths must differ"
        )

    validate_approved_dataset(dataset_path)

    # Existing-file verification comes first.
    if manifest_path.exists():
        manifest = verify_release_manifest(
            dataset_path,
            manifest_path,
        )
        return manifest, "verified"

    manifest = create_manifest(
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        source=source,
        description=description,
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = None

    try:
        # Write complete JSON before publishing.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = Path(file.name)

            file.write(
                manifest.model_dump_json(indent=2)
            )

            file.flush()
            os.fsync(file.fileno())

        # Verify the temporary manifest before publication.
        verify_release_manifest(
            dataset_path,
            temp_path,
        )

        try:
            # Atomic publication without overwriting.
            os.link(temp_path, manifest_path)

        except FileExistsError:
            existing = verify_release_manifest(
                dataset_path,
                manifest_path,
            )
            return existing, "verified"

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    verified = verify_release_manifest(
        dataset_path,
        manifest_path,
    )

    return verified, "created"
