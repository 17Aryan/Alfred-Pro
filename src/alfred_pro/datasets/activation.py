"""Orchestrate safe dataset registry activation."""

from dataclasses import asdict, dataclass
from pathlib import Path

from alfred_pro.datasets.promotion import (
    PromotionSpec,
    build_promotion,
)
from alfred_pro.datasets.registry_store import (
    RegistryConflictError,
    read_registry_snapshot,
    publish_registry,
)


@dataclass(frozen=True)
class ActivationResult:
    """Structured result of preview or activation."""

    mode: str
    success: bool
    changes_required: bool
    registry_modified: bool
    promoted_releases: int
    active_cases: int
    partition_counts: dict[str, int]
    previous_sha256: str
    current_sha256: str
    backup_path: str | None = None

    def to_dict(self) -> dict:
        """Convert activation results into JSON-ready data."""
        return asdict(self)


def activate_releases(
    registry_path: str | Path,
    promotions: list[PromotionSpec],
    *,
    apply: bool = False,
    expected_sha256: str | None = None,
) -> ActivationResult:
    """Preview or safely activate approved releases."""

    registry_path = Path(registry_path).resolve()

    # Capture the exact registry revision.
    snapshot = read_registry_snapshot(
        registry_path
    )

    # Optional protection against changes since preview.
    if (
        expected_sha256 is not None
        and snapshot.sha256 != expected_sha256
    ):
        raise RegistryConflictError(
            "Registry fingerprint differs from the "
            "expected preview revision."
        )

    # Build and validate the complete proposal.
    proposal = build_promotion(
        registry_path,
        promotions,
    )

    # Detect changes during proposal preparation.
    current = read_registry_snapshot(
        registry_path
    )

    if current.sha256 != snapshot.sha256:
        raise RegistryConflictError(
            "Registry changed during promotion "
            "preparation. Rebuild the proposal."
        )

    # Preview is the default, non-destructive operation.
    if not apply:
        return ActivationResult(
            mode="preview",
            success=True,
            changes_required=proposal.changed,
            registry_modified=False,
            promoted_releases=(
                proposal.promoted_releases
            ),
            active_cases=proposal.active_cases,
            partition_counts=(
                proposal.partition_counts
            ),
            previous_sha256=snapshot.sha256,
            current_sha256=snapshot.sha256,
            backup_path=None,
        )

    # Delegate locking, validation, backup,
    # atomic publication and rollback to storage.
    update = publish_registry(
        registry_path=registry_path,
        proposal=proposal.registry,
        expected_sha256=snapshot.sha256,
    )

    return ActivationResult(
        mode="apply",
        success=True,
        changes_required=proposal.changed,
        registry_modified=update.changed,
        promoted_releases=(
            proposal.promoted_releases
            if update.changed else 0
        ),
        active_cases=update.active_cases,
        partition_counts=update.partition_counts,
        previous_sha256=update.previous_sha256,
        current_sha256=update.current_sha256,
        backup_path=(
            str(update.backup_path)
            if update.backup_path is not None
            else None
        ),
    )
