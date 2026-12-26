"""Atomic dataset registry storage and revision protection."""

import hashlib
import json
import os
import tempfile

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from alfred_pro.datasets.promotion import (
    validate_registry_proposal,
)


class RegistryUpdateError(Exception):
    """Raised when a registry update cannot be completed."""


class RegistryConflictError(RegistryUpdateError):
    """Raised when the registry has changed unexpectedly."""


class RegistryLockedError(RegistryUpdateError):
    """Raised when another registry writer holds the lock."""


@dataclass(frozen=True)
class RegistrySnapshot:
    """Exact registry contents and their fingerprint."""

    content: bytes
    sha256: str


@dataclass(frozen=True)
class RegistryUpdateResult:
    """Result of a registry publication operation."""

    changed: bool
    previous_sha256: str
    current_sha256: str
    backup_path: Path | None
    active_cases: int
    partition_counts: dict[str, int]


def calculate_fingerprint(content: bytes) -> str:
    """Calculate a SHA-256 fingerprint."""

    return hashlib.sha256(content).hexdigest()


def read_registry_snapshot(
    registry_path: str | Path,
) -> RegistrySnapshot:
    """Read the exact bytes of an existing registry."""

    path = Path(registry_path)

    try:
        content = path.read_bytes()

        data = json.loads(
            content.decode("utf-8")
        )

        if not isinstance(data, dict):
            raise ValueError(
                "Registry must be a JSON object"
            )

    except (OSError, ValueError) as exc:
        raise RegistryUpdateError(
            f"Unable to read registry: {path}: {exc}"
        ) from exc

    return RegistrySnapshot(
        content=content,
        sha256=calculate_fingerprint(content),
    )


@contextmanager
def registry_write_lock(
    registry_path: str | Path,
):
    """Prevent concurrent cooperating registry writers."""

    path = Path(registry_path)

    lock_path = path.with_name(
        path.name + ".lock"
    )

    try:
        descriptor = os.open(
            lock_path,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )

    except FileExistsError as exc:
        raise RegistryLockedError(
            f"Registry is locked: {lock_path}. "
            "Check for another running update."
        ) from exc

    try:
        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
        ) as file:
            file.write(
                f"pid={os.getpid()}\n"
            )

        yield

    finally:
        lock_path.unlink(missing_ok=True)


def write_temporary_file(
    directory: Path,
    content: bytes,
) -> Path:
    """Write complete content before publication."""

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=directory,
            prefix=".registry_write_",
            suffix=".tmp",
            delete=False,
        ) as file:

            temp_path = Path(file.name)

            file.write(content)
            file.flush()
            os.fsync(file.fileno())

        return temp_path

    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

        raise


def preserve_registry_backup(
    registry_path: Path,
    snapshot: RegistrySnapshot,
) -> Path:
    """Preserve an immutable content-addressed backup."""

    history = (
        registry_path.parent / "registry_history"
    )

    history.mkdir(
        parents=True,
        exist_ok=True,
    )

    backup = history / (
        f"registry_{snapshot.sha256}.json"
    )

    # Reuse an existing identical backup.
    if backup.exists():
        if backup.read_bytes() != snapshot.content:
            raise RegistryUpdateError(
                f"Conflicting registry backup: {backup}"
            )

        return backup

    temp_path = write_temporary_file(
        history,
        snapshot.content,
    )

    try:
        try:
            # Publish without overwriting.
            os.link(temp_path, backup)

        except FileExistsError:
            if backup.read_bytes() != snapshot.content:
                raise RegistryUpdateError(
                    f"Conflicting backup: {backup}"
                )

    finally:
        temp_path.unlink(missing_ok=True)

    if backup.read_bytes() != snapshot.content:
        raise RegistryUpdateError(
            "Registry backup verification failed"
        )

    return backup


def atomic_replace_registry(
    registry_path: Path,
    content: bytes,
) -> None:
    """Replace the registry with complete file contents."""

    temp_path = write_temporary_file(
        registry_path.parent,
        content,
    )

    try:
        os.replace(
            temp_path,
            registry_path,
        )

    finally:
        temp_path.unlink(missing_ok=True)


def verify_published_registry(
    registry_path: Path,
    expected_content: bytes,
) -> tuple[int, dict[str, int]]:
    """Verify published bytes and registry validity."""

    actual = registry_path.read_bytes()

    if actual != expected_content:
        raise RegistryUpdateError(
            "Published registry content mismatch"
        )

    data = json.loads(
        actual.decode("utf-8")
    )

    return validate_registry_proposal(
        registry_path,
        data,
    )


def publish_registry(
    registry_path: str | Path,
    proposal: dict,
    expected_sha256: str,
) -> RegistryUpdateResult:
    """Validate and safely publish a registry proposal."""

    registry_path = Path(
        registry_path
    ).resolve()

    with registry_write_lock(registry_path):

        original = read_registry_snapshot(
            registry_path
        )

        if original.sha256 != expected_sha256:
            raise RegistryConflictError(
                "Registry changed after the proposal "
                "was prepared. Rebuild the proposal."
            )

        try:
            payload = (
                json.dumps(
                    proposal,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            ).encode("utf-8")

            # Validate the exact serialized proposal.
            proposed_data = json.loads(
                payload.decode("utf-8")
            )

            active_cases, counts = (
                validate_registry_proposal(
                    registry_path,
                    proposed_data,
                )
            )

        except Exception as exc:
            raise RegistryUpdateError(
                f"Registry proposal rejected: {exc}"
            ) from exc

        original_data = json.loads(
            original.content.decode("utf-8")
        )

        # No-op updates must not create new revisions.
        if original_data == proposed_data:
            if (
                registry_path.read_bytes()
                != original.content
            ):
                raise RegistryConflictError(
                    "Registry changed during validation"
                )

            return RegistryUpdateResult(
                changed=False,
                previous_sha256=original.sha256,
                current_sha256=original.sha256,
                backup_path=None,
                active_cases=active_cases,
                partition_counts=counts,
            )

        backup = preserve_registry_backup(
            registry_path,
            original,
        )

        # Check again immediately before publication.
        if (
            registry_path.read_bytes()
            != original.content
        ):
            raise RegistryConflictError(
                "Registry changed during preparation"
            )

        try:
            atomic_replace_registry(
                registry_path,
                payload,
            )

        except OSError as exc:
            raise RegistryUpdateError(
                "Registry publication failed. "
                f"Backup preserved at: {backup}"
            ) from exc

        try:
            active_cases, counts = (
                verify_published_registry(
                    registry_path,
                    payload,
                )
            )

        except Exception as publication_error:

            try:
                # Avoid overwriting an unexpected external edit.
                if registry_path.read_bytes() != payload:
                    raise RegistryConflictError(
                        "Registry changed after publication. "
                        "Automatic rollback is unsafe."
                    )

                atomic_replace_registry(
                    registry_path,
                    original.content,
                )

                restored = read_registry_snapshot(
                    registry_path
                )

                if restored.sha256 != original.sha256:
                    raise RegistryUpdateError(
                        "Rollback fingerprint mismatch"
                    )

            except Exception as rollback_error:
                raise RegistryUpdateError(
                    "Automatic rollback could not be "
                    "completed safely. "
                    f"Recovery backup: {backup}. "
                    f"Rollback error: {rollback_error}"
                ) from publication_error

            raise RegistryUpdateError(
                "Post-publication validation failed. "
                "Original registry restored successfully."
            ) from publication_error

        return RegistryUpdateResult(
            changed=True,
            previous_sha256=original.sha256,
            current_sha256=calculate_fingerprint(
                payload
            ),
            backup_path=backup,
            active_cases=active_cases,
            partition_counts=counts,
        )
