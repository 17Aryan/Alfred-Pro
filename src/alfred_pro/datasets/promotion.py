"""Build and validate dataset registry promotion proposals."""

import json
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.partitioning import validate_partitions
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.release import (
    validate_approved_dataset,
    verify_release_manifest,
)


class DatasetPromotionError(Exception):
    """Raised when registry promotion requirements fail."""


@dataclass(frozen=True)
class PromotionSpec:
    """Describe a draft-to-approved release transition."""

    partition: str
    draft: str
    approved: str
    manifest: str


@dataclass
class PromotionResult:
    """Validated registry proposal and execution metadata."""

    registry: dict
    changed: bool
    promoted_releases: int
    active_cases: int
    partition_counts: dict[str, int]


PARTITIONS = {"golden", "calibration", "holdout"}


def resolve_dataset_path(
    root: Path,
    relative_path: str,
    partition: str,
) -> Path:
    """Resolve a safe partition-relative dataset path."""

    if partition not in PARTITIONS:
        raise DatasetPromotionError(
            f"Unsupported partition: {partition}"
        )

    relative = PurePosixPath(relative_path)

    if (
        relative.is_absolute()
        or ".." in relative.parts
        or "\\" in relative_path
        or ":" in relative_path
        or len(relative.parts) != 2
        or relative.parts[0] != partition
        or relative.suffix.lower() != ".json"
    ):
        raise DatasetPromotionError(
            f"Invalid dataset path: {relative_path}"
        )

    path = (root / relative_path).resolve()

    if not path.is_relative_to(root.resolve()):
        raise DatasetPromotionError(
            f"Path escapes dataset root: {relative_path}"
        )

    return path


def verify_draft_release_match(
    draft_path: Path,
    approved_path: Path,
) -> None:
    """Ensure approval did not change reviewed case content."""

    drafts = load_dataset(draft_path)
    approved = validate_approved_dataset(approved_path)

    if any(
        case.review_status.value != "draft"
        for case in drafts
    ):
        raise DatasetPromotionError(
            f"Source contains non-draft records: {draft_path}"
        )

    def content_by_id(cases):
        result = {}

        for case in cases:
            if case.test_case_id in result:
                raise DatasetPromotionError(
                    f"Duplicate ID: {case.test_case_id}"
                )

            record = case.model_dump(
                mode="json",
                exclude={"review_status", "reviewer"},
            )

            result[case.test_case_id] = record

        return result

    if content_by_id(drafts) != content_by_id(approved):
        raise DatasetPromotionError(
            "Approved release differs from its draft: "
            f"{approved_path}"
        )


def validate_registry_proposal(
    registry_path: Path,
    proposal: dict,
) -> tuple[int, dict[str, int]]:
    """Validate a proposed registry without publishing it."""

    temp_path = None

    try:
        # Keep the temporary registry in the same directory
        # so relative dataset paths resolve correctly.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=registry_path.parent,
            prefix=".registry_preview_",
            suffix=".json",
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            json.dump(proposal, file, indent=2)

        # Validate active and staged entries together.
        registered_paths(
            temp_path,
            include_drafts=True,
        )

        active_paths = registered_paths(
            temp_path,
            include_drafts=False,
        )

        all_cases = []
        counts = {
            partition: 0
            for partition in sorted(PARTITIONS)
        }

        for path in active_paths:
            cases = validate_approved_dataset(path)

            for case in cases:
                counts[case.partition.value] += 1

            all_cases.extend(cases)

        ids = [
            case.test_case_id
            for case in all_cases
        ]

        if len(ids) != len(set(ids)):
            raise DatasetPromotionError(
                "Duplicate active case IDs"
            )

        partition_report = validate_partitions(
            all_cases
        )

        if not partition_report.is_valid:
            raise DatasetPromotionError(
                "Cross-partition leakage: "
                f"{partition_report.leakage_issues}"
            )

        return len(all_cases), counts

    except DatasetPromotionError:
        raise

    except Exception as exc:
        raise DatasetPromotionError(
            f"Proposed registry validation failed: {exc}"
        ) from exc

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def build_promotion(
    registry_path: str | Path,
    promotions: list[PromotionSpec],
) -> PromotionResult:
    """Build a validated registry proposal without writing it."""

    registry_path = Path(registry_path).resolve()
    root = registry_path.parent

    if not promotions:
        raise DatasetPromotionError(
            "No promotions supplied"
        )

    try:
        # Validate the current registry first.
        registered_paths(
            registry_path,
            include_drafts=True,
        )

        original = json.loads(
            registry_path.read_text(encoding="utf-8")
        )

    except Exception as exc:
        raise DatasetPromotionError(
            f"Current registry validation failed: {exc}"
        ) from exc

    proposal = deepcopy(original)
    promoted = 0

    seen_drafts = set()
    seen_releases = set()

    for spec in promotions:

        if (
            spec.draft in seen_drafts
            or spec.approved in seen_releases
        ):
            raise DatasetPromotionError(
                "Duplicate promotion specification"
            )

        seen_drafts.add(spec.draft)
        seen_releases.add(spec.approved)

        draft_path = resolve_dataset_path(
            root, spec.draft, spec.partition
        )

        approved_path = resolve_dataset_path(
            root, spec.approved, spec.partition
        )

        manifest_path = resolve_dataset_path(
            root, spec.manifest, spec.partition
        )

        if len({
            draft_path,
            approved_path,
            manifest_path,
        }) != 3:
            raise DatasetPromotionError(
                "Promotion paths must be distinct"
            )

        try:
            verify_draft_release_match(
                draft_path,
                approved_path,
            )

            manifest = verify_release_manifest(
                approved_path,
                manifest_path,
            )

        except Exception as exc:
            raise DatasetPromotionError(
                f"Release preflight failed: {exc}"
            ) from exc

        active = proposal["active"][spec.partition]
        drafts = proposal["drafts"][spec.partition]
        archived = proposal["archived"]

        entry = {
            "path": spec.approved,
            "manifest": spec.manifest,
            "version": manifest.dataset_version,
        }

        existing = [
            item for item in active
            if item["path"] == spec.approved
        ]

        # Handle repeated promotion safely.
        if existing:
            if (
                existing != [entry]
                or spec.draft in drafts
                or spec.draft not in archived
            ):
                raise DatasetPromotionError(
                    "Conflicting existing promotion: "
                    f"{spec.approved}"
                )

            continue

        if spec.draft not in drafts:
            raise DatasetPromotionError(
                f"Draft is not registered: {spec.draft}"
            )

        if spec.approved in archived:
            raise DatasetPromotionError(
                "Approved release is archived: "
                f"{spec.approved}"
            )

        active.append(entry)
        drafts.remove(spec.draft)

        if spec.draft not in archived:
            archived.append(spec.draft)

        promoted += 1

    total, counts = validate_registry_proposal(
        registry_path,
        proposal,
    )

    return PromotionResult(
        registry=proposal,
        changed=proposal != original,
        promoted_releases=promoted,
        active_cases=total,
        partition_counts=counts,
    )
