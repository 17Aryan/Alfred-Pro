"""Orchestrate dataset review preparation and validation."""

import re

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from alfred_pro.datasets.schema import ReviewStatus
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.embeddings import EmbeddingProvider
from alfred_pro.datasets.leakage import (
    LeakageConfig,
    detect_dataset_leakage,
)
from alfred_pro.datasets.review_package import (
    prepare_review_package,
    validate_review_package,
)
from alfred_pro.datasets.adjudication import (
    prepare_leakage_adjudications,
    validate_leakage_adjudications,
)
from alfred_pro.datasets.review_store import (
    load_review_package,
    load_leakage_adjudications,
    publish_review_package,
    publish_leakage_adjudications,
)
from alfred_pro.datasets.screening_provenance import (
    execute_protected_screening,
)
from alfred_pro.datasets.review_transaction import (
    require_no_pending_transaction,
)

WorkflowMode = Literal["preview", "apply", "validate"]


class ReviewWorkflowError(Exception):
    """Raised when review orchestration fails."""


@dataclass
class ReviewWorkflowResult:
    """Structured review workflow summary."""

    batch_name: str
    mode: str

    candidate_cases: int
    screening_cases: int
    compared_pairs: int

    semantic_enabled: bool

    leakage_findings: int
    candidate_leakage_findings: int
    cross_partition_findings: int

    review_counts: dict[str, int]
    adjudication_counts: dict[str, int]

    review_package_path: str
    adjudication_path: str

    review_package_status: str
    adjudication_status: str

    package_sha256: str
    screening_sha256: str

    human_validation_complete: bool

    registry_modified: bool = False
    release_authorized: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def execute_review_workflow(
    registry_path: str | Path,
    candidate_paths: list[str | Path],
    output_root: str | Path,
    batch_name: str,
    reviewer: str,
    config: LeakageConfig,
    *,
    mode: WorkflowMode = "preview",
    provider: EmbeddingProvider | None = None,
) -> ReviewWorkflowResult:
    """Prepare or inspect human review artifacts."""

    if mode not in {"preview", "apply", "validate"}:
        raise ReviewWorkflowError(
            f"Unsupported workflow mode: {mode}"
        )

    if not re.fullmatch(
        r"batch_[a-z0-9_]+",
        batch_name,
    ):
        raise ReviewWorkflowError(
            "Invalid batch name"
        )

    if not reviewer.strip():
        raise ReviewWorkflowError(
            "Reviewer is required"
        )

    if not candidate_paths:
        raise ReviewWorkflowError(
            "At least one candidate dataset is required"
        )

    registry_path = Path(registry_path).resolve()
    original_registry = registry_path.read_bytes()

    candidates = [
        Path(path).resolve()
        for path in candidate_paths
    ]

    if len(candidates) != len(set(candidates)):
        raise ReviewWorkflowError(
            "Duplicate candidate dataset paths"
        )

    candidate_cases = [
        case
        for path in sorted(candidates)
        for case in load_dataset(path)
    ]

    if not candidate_cases:
        raise ReviewWorkflowError(
            "Candidate collection is empty"
        )

    if any(
        case.review_status != ReviewStatus.DRAFT
        or case.reviewer is not None
        for case in candidate_cases
    ):
        raise ReviewWorkflowError(
            "Candidate records must be unreviewed drafts"
        )

    registered = {
        Path(path).resolve()
        for path in registered_paths(
            registry_path,
            include_drafts=True,
        )
    }

    # Avoid loading registered candidate files twice.
    screening_paths = registered | set(candidates)

    screening_cases = [
        case
        for path in sorted(screening_paths)
        for case in load_dataset(path)
    ]

    candidate_ids = {
        case.test_case_id
        for case in candidate_cases
    }

    if len(candidate_ids) != len(candidate_cases):
        raise ReviewWorkflowError(
            "Duplicate candidate case IDs"
        )

    screening_ids = {
        case.test_case_id
        for case in screening_cases
    }

    if len(screening_ids) != len(screening_cases):
        raise ReviewWorkflowError(
            "Duplicate screening case IDs"
        )

    # Confirm that candidates have not changed between
    # the candidate load and complete collection load.
    from alfred_pro.datasets.fingerprint import (
        calculate_collection_fingerprints,
    )

    candidate_hashes = (
        calculate_collection_fingerprints(
            candidate_cases
        )
    )

    screening_hashes = (
        calculate_collection_fingerprints(
            screening_cases
        )
    )

    if any(
        screening_hashes.get(case_id) != digest
        for case_id, digest in candidate_hashes.items()
    ):
        raise ReviewWorkflowError(
            "Candidate content changed during loading"
        )

    report = execute_protected_screening(
        screening_cases,
        config,
        provider=provider,
    )

    package = prepare_review_package(
        batch_name,
        candidate_cases,
        reviewer,
        leakage_report=report,
    )

    adjudications = prepare_leakage_adjudications(
        screening_cases,
        report,
        reviewer,
    )

    root = Path(output_root).resolve()
    require_no_pending_transaction(root)

    package_path = (
        root / f"{batch_name}_review_package.json"
    )

    adjudication_path = (
        root / f"{batch_name}_adjudications.json"
    )

    if (
        registry_path.read_bytes()
        != original_registry
    ):
        raise ReviewWorkflowError(
            "Registry changed during review preparation"
        )

    package_status = "planned"
    adjudication_status = "planned"

    def inspect_existing_package():
        existing = load_review_package(package_path)

        validate_review_package(
            existing,
            candidate_cases,
        )

        if existing.package_sha256 != package.package_sha256:
            raise ReviewWorkflowError(
                "Existing review package differs"
            )

        if existing.reviews.reviewer != package.reviews.reviewer:
            raise ReviewWorkflowError(
                "Existing review package reviewer differs"
            )

        return existing

    def inspect_existing_adjudications():
        existing = load_leakage_adjudications(
            adjudication_path
        )

        validate_leakage_adjudications(
            screening_cases,
            report,
            existing,
            require_resolved=False,
        )

        if existing.reviewer != adjudications.reviewer:
            raise ReviewWorkflowError(
                "Existing adjudication reviewer differs"
            )

        return existing

    # Preflight both artifacts before publishing either.
    if package_path.exists():
        inspect_existing_package()
        package_status = "verified"

    if adjudication_path.exists():
        inspect_existing_adjudications()
        adjudication_status = "verified"

    if mode == "apply":

        package_status = publish_review_package(
            package_path,
            package,
            candidate_cases,
        )

        adjudication_status = (
            publish_leakage_adjudications(
                adjudication_path,
                adjudications,
                screening_cases,
                report,
            )
        )

    if mode in {"apply", "validate"}:

        if not (
            package_path.is_file()
            and adjudication_path.is_file()
        ):
            raise ReviewWorkflowError(
                "Both review artifacts are required"
            )

        package = inspect_existing_package()

        adjudications = (
            inspect_existing_adjudications()
        )

        if mode == "validate":
            package_status = "verified"
            adjudication_status = "verified"

    elif mode == "preview":

        # Show existing human decisions where available.
        if package_path.exists():
            package = inspect_existing_package()

        if adjudication_path.exists():
            adjudications = (
                inspect_existing_adjudications()
            )

    review_counts = Counter(
        item.decision
        for item in package.reviews.decisions
    )

    adjudication_counts = Counter(
        item.decision
        for item in adjudications.decisions
    )

    human_validation_complete = (
        package_path.is_file()
        and adjudication_path.is_file()
        and all(
            item.decision == "approved"
            for item in package.reviews.decisions
        )
        and all(
            item.decision == "distinct_cases"
            and bool(item.rationale.strip())
            for item in adjudications.decisions
        )
    )

    if (
        registry_path.read_bytes()
        != original_registry
    ):
        raise ReviewWorkflowError(
            "Registry changed during review workflow"
        )
    require_no_pending_transaction(root)
    
    return ReviewWorkflowResult(
        batch_name=batch_name,
        mode=mode,
        candidate_cases=len(candidate_cases),
        screening_cases=len(screening_cases),
        compared_pairs=report.compared_pairs,
        semantic_enabled=report.semantic_enabled,
        leakage_findings=len(report.findings),
        candidate_leakage_findings=sum(
            finding.first_case_id in candidate_ids
            or finding.second_case_id in candidate_ids
            for finding in report.findings
        ),
        cross_partition_findings=(
            report.cross_partition_findings
        ),
        review_counts=dict(review_counts),
        adjudication_counts=dict(adjudication_counts),
        review_package_path=str(package_path),
        adjudication_path=str(adjudication_path),
        review_package_status=package_status,
        adjudication_status=adjudication_status,
        package_sha256=package.package_sha256,
        screening_sha256=(
            adjudications.screening_sha256
        ),
        human_validation_complete=(
            human_validation_complete
        ),
        registry_modified=False,
        release_authorized=False,
    )
