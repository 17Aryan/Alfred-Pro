"""Explicit, verified selection of Alfred Pro evaluation datasets."""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from alfred_pro.datasets.integrity import validate_dataset_integrity
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.partitioning import validate_partitions
from alfred_pro.datasets.schema import DatasetPartition, GoldenTestCase, ReviewStatus
from alfred_pro.datasets.versioning import DatasetManifest, verify_manifest


class RegistryError(ValueError):
    """A registered dataset is missing, unsafe, or invalid."""


class ReleaseEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    manifest: str = Field(min_length=1)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")


class DatasetRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0.0"]
    active: dict[DatasetPartition, list[ReleaseEntry]]
    drafts: dict[DatasetPartition, list[str]] = Field(default_factory=dict)
    archived: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class RegistrySummary:
    active_counts: dict[str, int]
    draft_counts: dict[str, int]

    @property
    def total_active(self) -> int:
        return sum(self.active_counts.values())

    @property
    def total_drafts(self) -> int:
        return sum(self.draft_counts.values())


def load_registry(path: str | Path) -> DatasetRegistry:
    """Load strict registry metadata without searching directories."""
    location = Path(path)
    try:
        return DatasetRegistry.model_validate_json(
            location.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise RegistryError(f"Invalid registry {location}: {exc}") from exc


def _resolve_path(root: Path, relative: str, partition: str | None) -> Path:
    """Resolve only a local file under datasets/, optionally within a partition."""
    posix = PurePosixPath(relative)
    windows = PureWindowsPath(relative)
    if (
        not relative
        or "\\" in relative
        or posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or ".." in posix.parts
        or "." in posix.parts
        or (partition and (not posix.parts or posix.parts[0] != partition))
    ):
        raise RegistryError(f"Unsafe or misplaced dataset path: {relative!r}")
    try:
        resolved = (root / relative).resolve(strict=True)
        if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
            raise RegistryError(f"Path leaves the dataset root: {relative}")
    except OSError as exc:
        raise RegistryError(f"Registered file unavailable: {relative}: {exc}") from exc
    return resolved


def _check_cases(cases: list[GoldenTestCase], partition: str, label: str) -> None:
    if not cases:
        raise RegistryError(f"Empty registered dataset: {label}")
    if any(case.partition.value != partition for case in cases):
        raise RegistryError(f"Wrong partition metadata in: {label}")
    report = validate_dataset_integrity(cases)
    if not report.is_valid or report.warning_count:
        raise RegistryError(f"Dataset integrity failed in {label}: {report.issues}")


def validate_registry(registry: DatasetRegistry, root: Path) -> RegistrySummary:
    """Validate exactly the selected active releases and staged drafts."""
    registered_paths: set[Path] = set()
    combined: list[GoldenTestCase] = []
    active_counts = {item.value: 0 for item in DatasetPartition}
    draft_counts = {item.value: 0 for item in DatasetPartition}

    def register_file(path: Path, label: str) -> None:
        if path in registered_paths:
            raise RegistryError(f"File registered more than once: {label}")
        registered_paths.add(path)

    for partition, releases in registry.active.items():
        for entry in releases:
            dataset = _resolve_path(root, entry.path, partition.value)
            manifest = _resolve_path(root, entry.manifest, partition.value)
            register_file(dataset, entry.path)
            try:
                if not verify_manifest(dataset, manifest):
                    raise RegistryError("Manifest verifier returned False")
                metadata = DatasetManifest.model_validate_json(
                    manifest.read_text(encoding="utf-8")
                )
            except Exception as exc:
                raise RegistryError(
                    f"Invalid manifest for {entry.path}: {exc}"
                ) from exc
            if metadata.dataset_version != entry.version:
                raise RegistryError(f"Registry/manifest version mismatch: {entry.path}")
            cases = load_dataset(dataset)
            _check_cases(cases, partition.value, entry.path)
            if any(case.review_status != ReviewStatus.APPROVED for case in cases):
                raise RegistryError(f"Unapproved case in active release: {entry.path}")
            active_counts[partition.value] += len(cases)
            combined.extend(cases)

    for partition, paths in registry.drafts.items():
        for name in paths:
            dataset = _resolve_path(root, name, partition.value)
            register_file(dataset, name)
            cases = load_dataset(dataset)
            _check_cases(cases, partition.value, name)
            if any(
                case.review_status not in (ReviewStatus.DRAFT, ReviewStatus.IN_REVIEW)
                for case in cases
            ):
                raise RegistryError(f"Approved/rejected case in draft: {name}")
            draft_counts[partition.value] += len(cases)
            combined.extend(cases)

    ids: set[str] = set()
    for case in combined:
        if case.test_case_id in ids:
            raise RegistryError(f"Duplicate selected case ID: {case.test_case_id}")
        ids.add(case.test_case_id)

    leakage = validate_partitions(combined)
    if not leakage.is_valid:
        raise RegistryError(f"Cross-partition leakage: {leakage.leakage_issues}")

    for name in registry.archived:
        archived = _resolve_path(root, name, None)
        if archived in registered_paths:
            raise RegistryError(f"Archived file is also selected: {name}")

    return RegistrySummary(active_counts=active_counts, draft_counts=draft_counts)


def verify_registry(path: str | Path) -> RegistrySummary:
    location = Path(path)
    return validate_registry(load_registry(location), location.parent)


def load_active_cases(path: str | Path, partition: DatasetPartition) -> list[GoldenTestCase]:
    """Load approved cases only, after verifying the complete registry."""
    location = Path(path)
    registry = load_registry(location)
    validate_registry(registry, location.parent)
    releases = registry.active.get(partition, [])
    if not releases:
        raise RegistryError(f"No approved active releases in {partition.value}")
    return [
        case
        for release in releases
        for case in load_dataset(_resolve_path(location.parent, release.path, partition.value))
    ]


def registered_paths(path: str | Path, include_drafts: bool = True) -> list[Path]:
    """Return explicitly registered files, never backups or archived files."""
    location = Path(path)
    registry = load_registry(location)
    validate_registry(registry, location.parent)
    files = [
        _resolve_path(location.parent, entry.path, partition.value)
        for partition, releases in registry.active.items()
        for entry in releases
    ]
    if include_drafts:
        files.extend(
            _resolve_path(location.parent, name, partition.value)
            for partition, names in registry.drafts.items()
            for name in names
        )
    return files


def create_registry_if_missing(path: str | Path, registry: DatasetRegistry) -> bool:
    """Atomically publish a new registry; verify existing files, never overwrite."""
    location = Path(path)
    if location.exists():
        verify_registry(location)
        return False
    validate_registry(registry, location.parent)
    location.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=location.parent,
            prefix=".registry-", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(registry.model_dump_json(indent=2))
            handle.flush()
            os.fsync(handle.fileno())
        # An atomic hard-link creates the destination only if absent.
        os.link(temporary, location)
    except FileExistsError:
        verify_registry(location)
        return False
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    verify_registry(location)
    return True
