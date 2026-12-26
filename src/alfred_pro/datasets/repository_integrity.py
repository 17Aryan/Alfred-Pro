"""Repository-level dataset integrity verification."""

import hashlib
import re

from dataclasses import asdict, dataclass, field
from pathlib import Path

from alfred_pro.datasets.readiness import (
    check_release_readiness,
)


BACKUP_PATTERN = re.compile(
    r"^registry_([0-9a-f]{64})\.json$"
)


@dataclass
class RepositoryIntegrityReport:
    """Structured repository integrity results."""

    valid: bool = False
    active_cases: int = 0
    approved_cases: int = 0

    partition_counts: dict[str, int] = field(
        default_factory=dict
    )

    verified_backups: int = 0

    errors: list[str] = field(
        default_factory=list
    )

    warnings: list[str] = field(
        default_factory=list
    )

    def to_dict(self) -> dict:
        return asdict(self)


def verify_registry_backups(
    history_path: str | Path,
) -> tuple[int, list[str]]:
    """Verify content-addressed registry revisions."""

    history = Path(history_path)

    verified = 0
    errors = []

    if not history.exists():
        return verified, errors

    if not history.is_dir():
        return 0, [
            f"Registry history is not a directory: {history}"
        ]

    for path in sorted(history.glob("registry_*.json")):

        match = BACKUP_PATTERN.fullmatch(
            path.name
        )

        if match is None:
            errors.append(
                f"Invalid backup filename: {path.name}"
            )
            continue

        expected_hash = match.group(1)

        try:
            actual_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

        except OSError as exc:
            errors.append(
                f"Unable to read backup: {path.name}: {exc}"
            )
            continue

        if actual_hash != expected_hash:
            errors.append(
                f"Backup checksum mismatch: {path.name}"
            )
            continue

        verified += 1

    return verified, errors


def find_temporary_artifacts(
    dataset_root: str | Path,
) -> list[Path]:
    """Identify temporary registry files and locks."""

    root = Path(dataset_root)

    patterns = (
        "*.tmp",
        "*.lock",
        ".registry_preview_*.json",
        ".registry_write_*",
    )

    artifacts = set()

    for pattern in patterns:
        artifacts.update(
            path
            for path in root.rglob(pattern)
            if path.is_file()
        )

    return sorted(artifacts)


def verify_repository_integrity(
    project_root: str | Path,
    *,
    require_history: bool = False,
) -> RepositoryIntegrityReport:
    """Validate active releases and repository artifacts."""

    root = Path(project_root).resolve()

    dataset_root = root / "datasets"
    registry = dataset_root / "registry.json"

    report = RepositoryIntegrityReport()

    if not registry.is_file():
        report.errors.append(
            f"Dataset registry missing: {registry}"
        )
        return report

    try:
        readiness = check_release_readiness(
            registry,
            profile="mvp",
        )

        report.active_cases = readiness.total_cases
        report.approved_cases = readiness.approved_cases

        report.partition_counts = (
            readiness.partition_counts
        )

        report.errors.extend(readiness.errors)
        report.warnings.extend(readiness.warnings)

        if not readiness.ready:
            report.errors.append(
                "Active dataset readiness failed"
            )

    except Exception as exc:
        report.errors.append(
            f"Dataset validation failed: {exc}"
        )

    verified, backup_errors = verify_registry_backups(
        dataset_root / "registry_history"
    )

    report.verified_backups = verified
    report.errors.extend(backup_errors)

    if require_history and verified == 0:
        report.errors.append(
            "No verified registry revision backups"
        )

    artifacts = find_temporary_artifacts(
        dataset_root
    )

    for artifact in artifacts:
        report.errors.append(
            f"Temporary artifact detected: "
            f"{artifact.relative_to(root)}"
        )

    report.valid = not report.errors

    return report
