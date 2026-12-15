"""Dataset versioning, provenance and integrity verification."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.integrity import (
    validate_dataset_integrity,
)


class DatasetVersionError(Exception):
    """Raised when a dataset snapshot fails verification."""


class DatasetManifest(BaseModel):
    """Metadata describing an immutable dataset snapshot."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(
        pattern=r"^\d+\.\d+\.\d+$"
    )
    dataset_file: str = Field(min_length=1)
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    record_count: int = Field(ge=1)
    created_at: datetime
    source: str = Field(min_length=1)
    description: str = Field(min_length=1)


def calculate_sha256(file_path: str | Path) -> str:
    """Calculate a file's SHA-256 checksum."""

    digest = hashlib.sha256()

    with Path(file_path).open("rb") as file:
        for chunk in iter(
            lambda: file.read(65536), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def create_manifest(
    dataset_path: str | Path,
    dataset_name: str,
    source: str,
    description: str,
) -> DatasetManifest:
    """Create metadata for a validated dataset."""

    path = Path(dataset_path)
    cases = load_dataset(path)

    report = validate_dataset_integrity(cases)

    if not report.is_valid:
        raise DatasetVersionError(
            f"Dataset has {report.error_count} integrity errors"
        )

    versions = {case.dataset_version for case in cases}

    if len(versions) != 1:
        raise DatasetVersionError(
            "Dataset must contain exactly one version"
        )

    return DatasetManifest(
        dataset_name=dataset_name,
        dataset_version=versions.pop(),
        dataset_file=path.name,
        sha256=calculate_sha256(path),
        record_count=len(cases),
        created_at=datetime.now(timezone.utc),
        source=source,
        description=description,
    )


def save_manifest(
    manifest: DatasetManifest,
    output_path: str | Path,
) -> None:
    """Save a dataset manifest as JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Prevent accidental replacement of existing snapshots.
    with path.open("x", encoding="utf-8") as file:
        file.write(
            manifest.model_dump_json(indent=2)
        )


def verify_manifest(
    dataset_path: str | Path,
    manifest_path: str | Path,
) -> bool:
    """Verify dataset content against its manifest."""

    dataset_path = Path(dataset_path)
    manifest_path = Path(manifest_path)

    try:
        manifest = DatasetManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )

        if dataset_path.name != manifest.dataset_file:
            raise DatasetVersionError(
                "Dataset filename does not match manifest"
            )

        actual_hash = calculate_sha256(dataset_path)

        if actual_hash != manifest.sha256:
            raise DatasetVersionError(
                "Dataset checksum mismatch"
            )

        cases = load_dataset(dataset_path)

        if len(cases) != manifest.record_count:
            raise DatasetVersionError(
                "Dataset record count mismatch"
            )

        if any(
            case.dataset_version != manifest.dataset_version
            for case in cases
        ):
            raise DatasetVersionError(
                "Dataset version mismatch"
            )

        report = validate_dataset_integrity(cases)

        if not report.is_valid:
            raise DatasetVersionError(
                f"Dataset integrity failed: "
                f"{report.error_count} errors"
            )

    except (OSError, ValueError) as exc:
        raise DatasetVersionError(
            f"Dataset verification failed: {exc}"
        ) from exc

    return True
