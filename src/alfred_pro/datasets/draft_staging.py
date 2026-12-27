"""Controlled preparation of dataset draft staging proposals."""

import hashlib
import json

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from alfred_pro.datasets.loader import load_dataset

from alfred_pro.datasets.registry import (
    DatasetRegistry,
    validate_registry,
)

from alfred_pro.datasets.registry_store import (
    read_registry_snapshot,
)

from alfred_pro.datasets.schema import (
    DatasetPartition,
    ReviewStatus,
)
from collections import Counter

from alfred_pro.datasets.expansion import (
    build_expansion_plan,
    load_expansion_config,
)

from alfred_pro.datasets.registry_store import (
    publish_registry,
)

class DraftStagingError(ValueError):
    """Raised when a draft cannot be safely staged."""


@dataclass(frozen=True)
class DraftStagingProposal:

    registry_path: Path
    expected_sha256: str
    proposal: dict
    source_checksums: dict[Path, str]

    changed: bool
    active_cases: int
    staged_cases: int
    projected_cases: int

    partition_counts: dict[str, int]

    release_authorized: bool = False


def file_checksum(path: Path) -> str:

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def input_key(case) -> tuple:
    """Normalize single-turn and multi-turn inputs."""

    def normalize(value):

        return " ".join(
            (value or "").casefold().split()
        )

    return (
        normalize(case.input_prompt),
        tuple(
            (
                message.role,
                normalize(message.content),
            )
            for message in case.conversation
        ),
    )


def prepare_draft_staging(
    registry_path: str | Path,
    candidate_paths: list[str | Path],
    *,
    target_total: int,
    max_batch_size: int,
) -> DraftStagingProposal:
    """Prepare a validated draft-only registry proposal."""

    registry_path = Path(registry_path).resolve()

    root = registry_path.parent

    if target_total <= 0 or max_batch_size <= 0:

        raise DraftStagingError(
            "Invalid expansion limits"
        )

    if not candidate_paths:

        raise DraftStagingError(
            "At least one candidate is required"
        )

    snapshot = read_registry_snapshot(
        registry_path
    )

    original = json.loads(snapshot.content)

    registry = DatasetRegistry.model_validate(
        original
    )

    current = validate_registry(
        registry,
        root,
    )

    proposal = deepcopy(original)

    active_paths = {
        (root / entry.path).resolve()
        for entries in registry.active.values()
        for entry in entries
    }

    archived_paths = {
        (root / name).resolve()
        for name in registry.archived
    }

    staged_paths = {
        (root / name).resolve()
        for names in registry.drafts.values()
        for name in names
    }

    selected = active_paths | staged_paths

    tracked = selected | {
        (root / entry.manifest).resolve()
        for entries in registry.active.values()
        for entry in entries
    }

    checksums = {
        path: file_checksum(path)
        for path in tracked
    }

    existing_inputs = {
        input_key(case)
        for path in selected
        for case in load_dataset(path)
    }

    seen_paths = set()

    new_cases = 0

    for candidate in candidate_paths:

        path = Path(candidate).resolve()

        if path in seen_paths:

            raise DraftStagingError(
                f"Duplicate candidate path: {path}"
            )

        seen_paths.add(path)

        if not path.is_relative_to(root):

            raise DraftStagingError(
                f"Candidate outside dataset root: {path}"
            )

        if not path.is_file():

            raise DraftStagingError(
                f"Candidate file missing: {path}"
            )

        if not path.name.endswith("_draft.json"):

            raise DraftStagingError(
                f"Invalid draft filename: {path.name}"
            )

        if path in active_paths:

            raise DraftStagingError(
                "Active release cannot be staged"
            )

        if path in archived_paths:

            raise DraftStagingError(
                "Archived dataset cannot be staged"
            )

        relative = path.relative_to(root)

        if len(relative.parts) != 2:

            raise DraftStagingError(
                "Candidate must be inside a partition"
            )

        partition = relative.parts[0]

        if partition not in {
            item.value for item in DatasetPartition
        }:

            raise DraftStagingError(
                f"Invalid partition: {partition}"
            )

        checksums[path] = file_checksum(path)

        cases = load_dataset(path)

        if not cases:

            raise DraftStagingError(
                "Candidate dataset is empty"
            )

        if any(
            case.partition.value != partition
            for case in cases
        ):

            raise DraftStagingError(
                "Candidate partition mismatch"
            )

        if any(
            case.review_status != ReviewStatus.DRAFT
            for case in cases
        ):

            raise DraftStagingError(
                "Only draft records can be staged"
            )

        # Already registered drafts are verified,
        # not registered a second time.
        if path in staged_paths:
            continue

        for case in cases:

            key = input_key(case)

            if key in existing_inputs:

                raise DraftStagingError(
                    "Duplicate evaluation input: "
                    f"{case.test_case_id}"
                )

            existing_inputs.add(key)

        proposal.setdefault(
            "drafts", {}
        ).setdefault(
            partition, []
        ).append(relative.as_posix())

        new_cases += len(cases)

    if new_cases > max_batch_size:

        raise DraftStagingError(
            "Batch exceeds configured maximum size"
        )

    proposed_registry = (
        DatasetRegistry.model_validate(proposal)
    )

    summary = validate_registry(
        proposed_registry,
        root,
    )

    projected = (
        summary.total_active
        + summary.total_drafts
    )

    if projected > target_total:

        raise DraftStagingError(
            "Projected collection exceeds target"
        )

    if (
        proposal["active"] != original["active"]
        or proposal.get("archived", [])
        != original.get("archived", [])
    ):

        raise DraftStagingError(
            "Draft staging cannot modify releases"
        )

    if summary.total_active != current.total_active:

        raise DraftStagingError(
            "Active record count changed"
        )

    if (
        registry_path.read_bytes()
        != snapshot.content
    ):

        raise DraftStagingError(
            "Registry changed during preparation"
        )

    for path, expected in checksums.items():

        if file_checksum(path) != expected:

            raise DraftStagingError(
                f"Dataset source changed: {path}"
            )

    return DraftStagingProposal(
        registry_path=registry_path,
        expected_sha256=snapshot.sha256,
        proposal=proposal,
        source_checksums=checksums,
        changed=proposal != original,
        active_cases=summary.total_active,
        staged_cases=summary.total_drafts,
        projected_cases=projected,
        partition_counts={
            partition.value: (
                summary.active_counts[partition.value]
                + summary.draft_counts[partition.value]
            )
            for partition in DatasetPartition
        },
    )


def verify_staging_snapshot(
    proposal: DraftStagingProposal,
) -> None:
    """Reject stale registry or dataset evidence."""

    snapshot = read_registry_snapshot(
        proposal.registry_path
    )

    if snapshot.sha256 != proposal.expected_sha256:

        raise DraftStagingError(
            "Registry changed after staging preview"
        )

    for path, expected in (
        proposal.source_checksums.items()
    ):

        if not path.is_file():

            raise DraftStagingError(
                f"Staging source missing: {path}"
            )

        if file_checksum(path) != expected:

            raise DraftStagingError(
                f"Staging source changed: {path}"
            )
def validate_staging_allocation(
    proposal: DraftStagingProposal,
    config_path: str | Path,
) -> dict:
    """Validate newly staged records against the expansion plan."""

    verify_staging_snapshot(proposal)

    config = load_expansion_config(config_path)

    snapshot = read_registry_snapshot(
        proposal.registry_path
    )

    original = json.loads(snapshot.content)

    root = proposal.registry_path.parent

    existing_paths = {
        name
        for paths in original.get("drafts", {}).values()
        for name in paths
    }

    proposed_paths = {
        name
        for paths in proposal.proposal.get(
            "drafts", {}
        ).values()
        for name in paths
    }

    if not existing_paths.issubset(proposed_paths):

        raise DraftStagingError(
            "Existing staged drafts cannot be removed"
        )

    new_paths = proposed_paths - existing_paths

    cases = [
        case
        for name in sorted(new_paths)
        for case in load_dataset(root / name)
    ]

    actual = {
        "partitions": dict(Counter(
            case.partition.value for case in cases
        )),
        "categories": dict(Counter(
            case.category.value for case in cases
        )),
        "difficulties": dict(Counter(
            case.difficulty.value for case in cases
        )),
    }

    if not cases:
        return actual

    plan = build_expansion_plan(
        proposal.registry_path,
        config,
    )

    if len(cases) != plan.next_batch_size:

        raise DraftStagingError(
            "Batch size does not match expansion plan: "
            f"expected={plan.next_batch_size}, "
            f"actual={len(cases)}"
        )

    expected = {
        "partitions": plan.next_batch_partitions,
        "categories": plan.next_batch_categories,
        "difficulties": plan.next_batch_difficulties,
    }

    for dimension, counts in expected.items():

        required = {
            key: value
            for key, value in counts.items()
            if value > 0
        }

        if actual[dimension] != required:

            raise DraftStagingError(
                f"Allocation mismatch: {dimension}. "
                f"Expected={required}; "
                f"Actual={actual[dimension]}"
            )

    verify_staging_snapshot(proposal)

    return actual


def staging_proposal_fingerprint(
    proposal: DraftStagingProposal,
    config_path: str | Path,
) -> str:
    """Bind preview evidence to exact sources and configuration."""

    config_path = Path(config_path).resolve()

    payload = {
        "registry_path": str(proposal.registry_path),
        "registry_sha256": proposal.expected_sha256,
        "proposal": proposal.proposal,
        "source_checksums": {
            str(path): checksum
            for path, checksum in sorted(
                proposal.source_checksums.items()
            )
        },
        "config_path": str(config_path),
        "config_sha256": file_checksum(config_path),
    }

    content = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(content).hexdigest()
def apply_draft_staging(
    proposal: DraftStagingProposal,
    config_path: str | Path,
    *,
    expected_registry_sha256: str,
    expected_proposal_sha256: str,
) -> dict:
    """Publish a validated draft-only registry update."""

    verify_staging_snapshot(proposal)

    if proposal.expected_sha256 != expected_registry_sha256:

        raise DraftStagingError(
            "Registry checksum differs from preview"
        )

    actual_fingerprint = staging_proposal_fingerprint(
        proposal,
        config_path,
    )

    if actual_fingerprint != expected_proposal_sha256:

        raise DraftStagingError(
            "Staging proposal differs from preview"
        )

    original = json.loads(
        read_registry_snapshot(
            proposal.registry_path
        ).content
    )

    for section in (
        "schema_version",
        "active",
        "archived",
    ):

        if proposal.proposal.get(section) != original.get(
            section
        ):

            raise DraftStagingError(
                f"Protected registry section changed: "
                f"{section}"
            )

    # Revalidate the proposal before publication.
    validate_registry(
        DatasetRegistry.model_validate(
            proposal.proposal
        ),
        proposal.registry_path.parent,
    )

    allocation = validate_staging_allocation(
        proposal,
        config_path,
    )

    verify_staging_snapshot(proposal)

    if staging_proposal_fingerprint(
        proposal,
        config_path,
    ) != expected_proposal_sha256:

        raise DraftStagingError(
            "Staging evidence changed during validation"
        )

    result = publish_registry(
        registry_path=proposal.registry_path,
        proposal=proposal.proposal,
        expected_sha256=expected_registry_sha256,
    )

    return {
        "status": (
            "staged" if result.changed else "verified"
        ),
        "registry_modified": result.changed,
        "previous_sha256": result.previous_sha256,
        "current_sha256": result.current_sha256,
        "backup_path": (
            str(result.backup_path)
            if result.backup_path else None
        ),
        "active_cases": result.active_cases,
        "staged_cases": proposal.staged_cases,
        "projected_cases": proposal.projected_cases,
        "partition_counts": proposal.partition_counts,
        "allocation": allocation,
        "release_authorized": False,
    }
