"""Configuration-driven evaluation dataset expansion."""

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.partitioning import validate_partitions
from alfred_pro.datasets.schema import (
    Category,
    DatasetPartition,
    ReviewStatus,
)


class DatasetExpansionError(Exception):
    """Raised when dataset expansion planning fails."""


class ExpansionConfig(BaseModel):
    """Validated dataset expansion policy."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    schema_version: str
    target_total_cases: int = Field(gt=0)
    max_batch_size: int = Field(gt=0)

    partition_targets: dict[str, int]
    category_targets: dict[str, int]
    difficulty_targets: dict[str, int]

    @model_validator(mode="after")
    def validate_targets(self):

        if self.schema_version != "1.0.0":
            raise ValueError(
                "Unsupported expansion schema version"
            )

        expected_keys = {
            "partition_targets": {
                item.value
                for item in DatasetPartition
            },
            "category_targets": {
                item.value
                for item in Category
            },
            "difficulty_targets": {
                "easy",
                "medium",
                "hard",
            },
        }

        for field_name, supported in expected_keys.items():

            targets = getattr(self, field_name)

            if set(targets) != supported:
                raise ValueError(
                    f"{field_name}: unsupported or "
                    f"missing keys. Expected: "
                    f"{sorted(supported)}"
                )

            if any(
                count < 0
                for count in targets.values()
            ):
                raise ValueError(
                    f"{field_name}: negative target"
                )

            if sum(targets.values()) != (
                self.target_total_cases
            ):
                raise ValueError(
                    f"{field_name}: targets must sum "
                    f"to {self.target_total_cases}"
                )

        if self.max_batch_size > (
            self.target_total_cases
        ):
            raise ValueError(
                "Batch size exceeds total target"
            )

        return self


@dataclass(frozen=True)
class CoverageGap:
    """Current coverage against a configured target."""

    current: int
    target: int
    remaining: int
    surplus: int


@dataclass
class ExpansionPlan:
    """Structured dataset expansion plan."""

    target_total: int
    current_active: int
    staged_drafts: int
    projected_total: int
    remaining_to_approve: int
    remaining_to_generate: int
    next_batch_size: int

    partition_coverage: dict[str, CoverageGap]
    category_coverage: dict[str, CoverageGap]
    difficulty_coverage: dict[str, CoverageGap]

    next_batch_partitions: dict[str, int]
    next_batch_categories: dict[str, int]
    next_batch_difficulties: dict[str, int]

    warnings: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def load_expansion_config(
    path: str | Path,
) -> ExpansionConfig:
    """Load and validate expansion configuration."""

    try:
        return ExpansionConfig.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )

    except (OSError, ValueError) as exc:
        raise DatasetExpansionError(
            f"Invalid expansion configuration: {exc}"
        ) from exc


def calculate_coverage(
    current: dict[str, int],
    targets: dict[str, int],
) -> dict[str, CoverageGap]:
    """Calculate coverage deficits and surpluses."""

    return {
        name: CoverageGap(
            current=current.get(name, 0),
            target=target,
            remaining=max(
                target - current.get(name, 0),
                0,
            ),
            surplus=max(
                current.get(name, 0) - target,
                0,
            ),
        )
        for name, target in targets.items()
    }


def allocate_batch(
    coverage: dict[str, CoverageGap],
    batch_size: int,
) -> dict[str, int]:
    """Allocate a batch proportionally to remaining deficits."""

    if batch_size < 0:
        raise DatasetExpansionError(
            "Batch size cannot be negative"
        )

    remaining = {
        name: gap.remaining
        for name, gap in coverage.items()
    }

    total_deficit = sum(remaining.values())

    if batch_size > total_deficit:
        raise DatasetExpansionError(
            "Batch size exceeds remaining coverage deficit"
        )

    allocation = {
        name: 0
        for name in remaining
    }

    if batch_size == 0:
        return allocation

    # Largest-remainder proportional allocation.
    # Integer arithmetic avoids floating-point errors.
    remainders = {}

    for name, deficit in remaining.items():

        numerator = deficit * batch_size

        allocation[name] = (
            numerator // total_deficit
        )

        remainders[name] = (
            numerator % total_deficit
        )

    unallocated = (
        batch_size - sum(allocation.values())
    )

    priority = sorted(
        remaining,
        key=lambda name: (
            -remainders[name],
            -remaining[name],
            name,
        ),
    )

    for name in priority:

        if unallocated == 0:
            break

        if allocation[name] < remaining[name]:
            allocation[name] += 1
            unallocated -= 1

    if unallocated:
        raise DatasetExpansionError(
            "Unable to allocate complete batch"
        )

    return allocation


def build_expansion_plan(
    registry_path: str | Path,
    config: ExpansionConfig,
) -> ExpansionPlan:
    """Plan expansion using active and staged registry records."""

    registry_path = Path(registry_path)

    active_paths = {
        Path(path).resolve()
        for path in registered_paths(
            registry_path,
            include_drafts=False,
        )
    }

    selected_paths = {
        Path(path).resolve()
        for path in registered_paths(
            registry_path,
            include_drafts=True,
        )
    }

    if not active_paths.issubset(selected_paths):
        raise DatasetExpansionError(
            "Registry selection is inconsistent"
        )

    draft_paths = selected_paths - active_paths

    active_cases = [
        case
        for path in sorted(active_paths)
        for case in load_dataset(path)
    ]

    draft_cases = [
        case
        for path in sorted(draft_paths)
        for case in load_dataset(path)
    ]

    if any(
        case.review_status != ReviewStatus.APPROVED
        or not case.reviewer
        or not case.reviewer.strip()
        for case in active_cases
    ):
        raise DatasetExpansionError(
            "Active collection contains unapproved records"
        )

    if any(
        case.review_status != ReviewStatus.DRAFT
        for case in draft_cases
    ):
        raise DatasetExpansionError(
            "Staged collection contains non-draft records"
        )

    combined = active_cases + draft_cases

    ids = [
        case.test_case_id
        for case in combined
    ]

    if len(ids) != len(set(ids)):
        raise DatasetExpansionError(
            "Duplicate case IDs in expansion collection"
        )

    partition_report = validate_partitions(combined)

    if not partition_report.is_valid:
        raise DatasetExpansionError(
            f"Partition leakage: "
            f"{partition_report.leakage_issues}"
        )

    partition_counts = Counter(
        case.partition.value
        for case in combined
    )

    category_counts = Counter(
        case.category.value
        for case in combined
    )

    difficulty_counts = Counter(
        case.difficulty.value
        for case in combined
    )

    partition_coverage = calculate_coverage(
        partition_counts,
        config.partition_targets,
    )

    category_coverage = calculate_coverage(
        category_counts,
        config.category_targets,
    )

    difficulty_coverage = calculate_coverage(
        difficulty_counts,
        config.difficulty_targets,
    )

    remaining_to_generate = max(
        config.target_total_cases - len(combined),
        0,
    )

    next_batch_size = min(
        config.max_batch_size,
        remaining_to_generate,
    )

    warnings = []

    for dimension, coverage in (
        ("partition", partition_coverage),
        ("category", category_coverage),
        ("difficulty", difficulty_coverage),
    ):
        for name, gap in coverage.items():

            if gap.surplus:
                warnings.append(
                    f"{dimension}/{name}: exceeds "
                    f"target by {gap.surplus}"
                )

    if len(combined) > config.target_total_cases:
        warnings.append(
            "Projected dataset exceeds total target"
        )

    if draft_cases:
        warnings.append(
            "Staged drafts count toward projected "
            "coverage, not approved coverage"
        )

    return ExpansionPlan(
        target_total=config.target_total_cases,
        current_active=len(active_cases),
        staged_drafts=len(draft_cases),
        projected_total=len(combined),
        remaining_to_approve=max(
            config.target_total_cases
            - len(active_cases),
            0,
        ),
        remaining_to_generate=remaining_to_generate,
        next_batch_size=next_batch_size,
        partition_coverage=partition_coverage,
        category_coverage=category_coverage,
        difficulty_coverage=difficulty_coverage,
        next_batch_partitions=allocate_batch(
            partition_coverage,
            next_batch_size,
        ),
        next_batch_categories=allocate_batch(
            category_coverage,
            next_batch_size,
        ),
        next_batch_difficulties=allocate_batch(
            difficulty_coverage,
            next_batch_size,
        ),
        warnings=warnings,
    )
