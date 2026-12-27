"""Production release safeguards and historical CLI protection."""

from pathlib import Path

from alfred_pro.datasets.repository_integrity import (
    RepositoryIntegrityReport,
    verify_repository_integrity,
)


class ReleaseGuardError(RuntimeError):
    """Raised when release safety requirements fail."""


def require_repository_integrity(
    registry_path: str | Path,
) -> RepositoryIntegrityReport:
    """Require a valid repository before production approval."""

    registry = Path(registry_path).resolve()

    # The existing integrity verifier expects:
    # project_root/datasets/registry.json
    if (
        registry.name != "registry.json"
        or registry.parent.name != "datasets"
    ):
        raise ReleaseGuardError(
            "Unsupported production registry location"
        )

    project_root = registry.parent.parent

    report = verify_repository_integrity(
        project_root,
        require_history=True,
    )

    if not report.valid:
        raise ReleaseGuardError(
            "Repository integrity failed: "
            + "; ".join(report.errors)
        )

    if report.warnings:
        raise ReleaseGuardError(
            "Repository integrity warnings: "
            + "; ".join(report.warnings)
        )

    if report.active_cases <= 0:
        raise ReleaseGuardError(
            "No active approved evaluation records"
        )

    if report.active_cases != report.approved_cases:
        raise ReleaseGuardError(
            "Active collection contains unapproved records"
        )

    if report.verified_backups <= 0:
        raise ReleaseGuardError(
            "No verified registry history"
        )

    return report


def block_legacy_publication(
    operation: str,
) -> None:
    """Prevent historical scripts from publishing new releases."""

    raise ReleaseGuardError(
        f"Legacy publication disabled: {operation}. "
        "New releases require strict content-bound approval, "
        "semantic screening and leakage adjudication. "
        "Use the controlled release workflow."
    )


def verify_approval_snapshot(
    source_checksums: dict[str, str],
) -> None:
    """Reject changes to files captured during approval."""

    import hashlib

    if not source_checksums:
        raise ReleaseGuardError(
            "Approval source snapshot is empty"
        )

    for filename, expected in source_checksums.items():

        path = Path(filename)

        if not path.is_file():
            raise ReleaseGuardError(
                f"Approval source missing: {path}"
            )

        actual = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual != expected:
            raise ReleaseGuardError(
                f"Approval source changed: {path}"
            )
