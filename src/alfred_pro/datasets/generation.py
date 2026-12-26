"""Configuration-driven draft dataset generation."""

import hashlib
import json
import os
import re
import tempfile

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from alfred_pro.datasets.schema import (
    GoldenTestCase,
    ReviewStatus,
)
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.integrity import (
    validate_dataset_integrity,
)
from alfred_pro.datasets.partitioning import (
    validate_partitions,
)
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.expansion import ExpansionPlan


class DatasetGenerationError(Exception):
    """Raised when dataset generation requirements fail."""


class ScenarioCatalog(BaseModel):
    """Curated evaluation scenarios for a generation batch."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    batch_name: str = Field(
        pattern=r"^batch_[a-z0-9_]+$"
    )

    dataset_version: str = Field(
        pattern=r"^\d+\.\d+\.\d+$"
    )

    scenarios: list[dict] = Field(
        min_length=1
    )


@dataclass
class GenerationResult:
    """Structured dataset generation results."""

    batch_name: str
    total_cases: int
    partition_counts: dict[str, int]
    category_counts: dict[str, int]
    difficulty_counts: dict[str, int]
    outputs: dict[str, str]
    statuses: dict[str, str]
    registry_modified: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def load_scenario_catalog(
    path: str | Path,
) -> ScenarioCatalog:
    """Load and validate a curated scenario catalog."""

    try:
        return ScenarioCatalog.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )

    except (OSError, ValueError) as exc:
        raise DatasetGenerationError(
            f"Invalid scenario catalog: {exc}"
        ) from exc


def generate_case_id(
    batch_name: str,
    partition: str,
    scenario_key: str,
) -> str:
    """Generate a deterministic, schema-compatible case ID."""

    if not re.fullmatch(
        r"[a-z0-9_-]+",
        scenario_key,
    ):
        raise DatasetGenerationError(
            f"Invalid scenario key: {scenario_key}"
        )

    prefixes = {
        "golden": "GOLD",
        "calibration": "CAL",
        "holdout": "HOLD",
    }

    if partition not in prefixes:
        raise DatasetGenerationError(
            f"Unsupported partition: {partition}"
        )

    identity = json.dumps(
        [batch_name, partition, scenario_key],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")

    # Generate a deterministic 64-bit identity.
    digest = hashlib.sha256(identity).digest()[:8]

    # Convert binary hash into a numeric identifier.
    numeric_id = int.from_bytes(
        digest,
        byteorder="big",
        signed=False,
    )

    # Preserve the existing GoldenTestCase ID contract.
    return f"AP-{prefixes[partition]}-{numeric_id:020d}"



def build_draft_cases(
    catalog: ScenarioCatalog,
) -> list[GoldenTestCase]:
    """Convert curated scenarios into validated drafts."""

    cases = []
    seen_keys = set()

    protected_fields = {
        "test_case_id",
        "review_status",
        "reviewer",
        "dataset_version",
    }

    supported_fields = set(
        GoldenTestCase.model_fields
    )

    for scenario in catalog.scenarios:

        record = dict(scenario)

        scenario_key = record.pop(
            "scenario_key",
            None,
        )

        if not isinstance(scenario_key, str):
            raise DatasetGenerationError(
                "Scenario key is required"
            )

        if scenario_key in seen_keys:
            raise DatasetGenerationError(
                f"Duplicate scenario key: {scenario_key}"
            )

        seen_keys.add(scenario_key)

        supplied_protected = (
            protected_fields & set(record)
        )

        if supplied_protected:
            raise DatasetGenerationError(
                "Scenario contains protected fields: "
                f"{sorted(supplied_protected)}"
            )

        unknown = set(record) - supported_fields

        if unknown:
            raise DatasetGenerationError(
                f"Unsupported scenario fields: "
                f"{sorted(unknown)}"
            )

        partition = record.get("partition")

        if not isinstance(partition, str):
            raise DatasetGenerationError(
                f"{scenario_key}: partition is required"
            )

        record.update({
            "test_case_id": generate_case_id(
                catalog.batch_name,
                partition,
                scenario_key,
            ),
            "dataset_version": catalog.dataset_version,
            "review_status": ReviewStatus.DRAFT.value,
            "reviewer": None,
        })

        try:
            case = GoldenTestCase.model_validate(
                record
            )

        except ValueError as exc:
            raise DatasetGenerationError(
                f"{scenario_key}: schema validation "
                f"failed: {exc}"
            ) from exc

        cases.append(case)

    return cases


def calculate_distributions(
    cases: list[GoldenTestCase],
) -> dict[str, dict[str, int]]:
    """Calculate actual scenario distributions."""

    return {
        "partition": dict(Counter(
            case.partition.value
            for case in cases
        )),
        "category": dict(Counter(
            case.category.value
            for case in cases
        )),
        "difficulty": dict(Counter(
            case.difficulty.value
            for case in cases
        )),
    }


def validate_batch_distribution(
    cases: list[GoldenTestCase],
    plan: ExpansionPlan,
) -> None:
    """Enforce the planned batch size and allocations."""

    if len(cases) != plan.next_batch_size:
        raise DatasetGenerationError(
            f"Batch size mismatch: expected "
            f"{plan.next_batch_size}, "
            f"received {len(cases)}"
        )

    actual = calculate_distributions(cases)

    expected = {
        "partition": plan.next_batch_partitions,
        "category": plan.next_batch_categories,
        "difficulty": plan.next_batch_difficulties,
    }

    for dimension, targets in expected.items():

        # Counter equality treats absent keys as zero.
        if Counter(actual[dimension]) != Counter(targets):
            raise DatasetGenerationError(
                f"{dimension} distribution mismatch: "
                f"expected {targets}, "
                f"received {actual[dimension]}"
            )


def validate_generation_collection(
    existing: list[GoldenTestCase],
    new_cases: list[GoldenTestCase],
) -> None:
    """Validate IDs, integrity and partition isolation."""

    if not new_cases:
        raise DatasetGenerationError(
            "Cannot generate an empty batch"
        )

    if any(
        case.review_status != ReviewStatus.DRAFT
        or case.reviewer is not None
        for case in new_cases
    ):
        raise DatasetGenerationError(
            "Generated records must be unreviewed drafts"
        )

    combined = existing + new_cases

    ids = [
        case.test_case_id
        for case in combined
    ]

    if len(ids) != len(set(ids)):
        raise DatasetGenerationError(
            "Duplicate case IDs in generation collection"
        )

    groups = {}

    for case in new_cases:
        key = (
            case.partition.value,
            case.dataset_version,
        )
        groups.setdefault(key, []).append(case)

    for group in groups.values():

        report = validate_dataset_integrity(group)

        if not report.is_valid or report.warning_count:
            raise DatasetGenerationError(
                f"Dataset integrity failed: {report.issues}"
            )

    partition_report = validate_partitions(
        combined
    )

    if not partition_report.is_valid:
        raise DatasetGenerationError(
            "Cross-partition leakage: "
            f"{partition_report.leakage_issues}"
        )

    # Detect exact duplicate inputs even within
    # the same partition.
    seen_inputs = {}

    for case in combined:

        record = case.model_dump(mode="json")

        input_payload = {
            "input_prompt": record.get("input_prompt"),
            "conversation": record.get("conversation"),
        }

        signature = json.dumps(
            input_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

        if signature in seen_inputs:
            raise DatasetGenerationError(
                "Duplicate evaluation input: "
                f"{seen_inputs[signature]} and "
                f"{case.test_case_id}"
            )

        seen_inputs[signature] = case.test_case_id


def verify_existing_batch(
    path: str | Path,
    expected: list[GoldenTestCase],
) -> bool:
    """Verify existing output without overwriting it."""

    path = Path(path)

    if not path.exists():
        return False

    try:
        actual = load_dataset(path)

    except Exception as exc:
        raise DatasetGenerationError(
            f"Existing batch is invalid: {path}. "
            "No files overwritten."
        ) from exc

    actual_records = [
        case.model_dump(mode="json")
        for case in actual
    ]

    expected_records = [
        case.model_dump(mode="json")
        for case in expected
    ]

    if actual_records != expected_records:
        raise DatasetGenerationError(
            f"Existing batch differs: {path}. "
            "No files overwritten."
        )

    return True


def save_draft_batch(
    path: str | Path,
    cases: list[GoldenTestCase],
) -> str:
    """Atomically publish or verify a draft batch."""

    path = Path(path)

    if not cases:
        raise DatasetGenerationError(
            "Cannot save an empty batch"
        )

    if any(
        case.review_status != ReviewStatus.DRAFT
        or case.reviewer is not None
        for case in cases
    ):
        raise DatasetGenerationError(
            "Only unreviewed draft records can be saved"
        )

    if verify_existing_batch(path, cases):
        return "verified"

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = json.dumps(
        [
            case.model_dump(mode="json")
            for case in cases
        ],
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:

            temp_path = Path(file.name)

            file.write(payload)
            file.flush()
            os.fsync(file.fileno())

        try:
            os.link(temp_path, path)

        except FileExistsError:
            verify_existing_batch(path, cases)
            return "verified"

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    verify_existing_batch(path, cases)

    return "created"


def generate_dataset_batch(
    registry_path: str | Path,
    catalog: ScenarioCatalog,
    plan: ExpansionPlan,
    *,
    preview: bool = True,
) -> GenerationResult:
    """Generate validated draft batches without activation."""

    registry_path = Path(
        registry_path
    ).resolve()

    root = registry_path.parent

    original_registry = registry_path.read_bytes()

    cases = build_draft_cases(catalog)

    validate_batch_distribution(
        cases,
        plan,
    )

    groups = {}

    for case in cases:
        groups.setdefault(
            case.partition.value,
            [],
        ).append(case)

    outputs = {}

    for partition in sorted(groups):

        target = (
            root / partition
            / f"{catalog.batch_name}_draft.json"
        ).resolve()

        if not target.is_relative_to(root):
            raise DatasetGenerationError(
                f"Output escapes dataset root: {target}"
            )

        outputs[partition] = target

    registered = {
        Path(path).resolve()
        for path in registered_paths(
            registry_path,
            include_drafts=True,
        )
    }

    # Registered outputs belong to a different lifecycle
    # stage and must not be regenerated.
    if set(outputs.values()) & registered:
        raise DatasetGenerationError(
            "Batch is already registered. "
            "Rebuild the expansion plan for a new batch."
        )

    existing = [
        case
        for path in sorted(registered)
        for case in load_dataset(path)
    ]

    validate_generation_collection(
        existing,
        cases,
    )

    statuses = {}

    # Preflight all output files before writing any.
    for partition, target in outputs.items():

        exists = verify_existing_batch(
            target,
            groups[partition],
        )

        statuses[partition] = (
            "verified" if exists else "planned"
        )

    if registry_path.read_bytes() != original_registry:
        raise DatasetGenerationError(
            "Registry changed during generation planning"
        )

    if not preview:

        for partition, target in outputs.items():

            statuses[partition] = save_draft_batch(
                target,
                groups[partition],
            )

    distributions = calculate_distributions(cases)

    return GenerationResult(
        batch_name=catalog.batch_name,
        total_cases=len(cases),
        partition_counts=distributions["partition"],
        category_counts=distributions["category"],
        difficulty_counts=distributions["difficulty"],
        outputs={
            partition: str(path)
            for partition, path in outputs.items()
        },
        statuses=statuses,
        registry_modified=False,
    )
