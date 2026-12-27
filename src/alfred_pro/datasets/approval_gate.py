"""Fail-closed approval validation for expansion datasets."""

import hashlib
import re

from dataclasses import asdict, dataclass
from pathlib import Path

from alfred_pro.datasets.schema import (
    GoldenTestCase,
    ReviewStatus,
)
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.generation import (
    validate_generation_collection,
)
from alfred_pro.datasets.fingerprint import (
    calculate_collection_fingerprints,
)
from alfred_pro.datasets.leakage import (
    LeakageConfig,
    detect_dataset_leakage,
)
from alfred_pro.datasets.embeddings import (
    EmbeddingProvider,
)
from alfred_pro.datasets.review_package import (
    prepare_review_package,
    validate_review_package,
)
from alfred_pro.datasets.review_binding import (
    approve_content_bound_cases,
)
from alfred_pro.datasets.adjudication import (
    validate_leakage_adjudications,
    hash_payload,
)
from alfred_pro.datasets.review_store import (
    load_review_package,
    load_leakage_adjudications,
)
from alfred_pro.datasets.screening_provenance import (
    ScreeningProvenance,
    execute_protected_screening,
    validate_screening_provenance,
)
from alfred_pro.datasets.release_guard import (
    require_repository_integrity,
    verify_approval_snapshot,
)
from alfred_pro.datasets.review_transaction import (
    require_no_pending_transaction,
)

class ApprovalGateError(Exception):
    """Raised when mandatory approval requirements fail."""


@dataclass
class ApprovalGateResult:
    """Validated approval result without filesystem publication."""

    batch_name: str
    approved_cases: list[GoldenTestCase]

    candidate_count: int
    screening_count: int
    compared_pairs: int
    leakage_findings: int

    package_sha256: str
    screening_sha256: str
    policy_sha256: str
    provenance_sha256: str
    embedding_digest: str

    source_checksums: dict[str, str]

    registry_modified: bool = False
    artifacts_published: bool = False

    def to_dict(self) -> dict:

        result = asdict(self)

        result["approved_cases"] = [
            case.model_dump(mode="json")
            for case in self.approved_cases
        ]

        return result


def snapshot_files(
    paths: set[Path],
) -> dict[str, str]:
    """Capture exact file checksums."""

    return {
        str(path): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(paths)
    }


def validate_dataset_approval(
    registry_path: str | Path,
    candidate_paths: list[str | Path],
    review_package_path: str | Path,
    adjudication_path: str | Path,
    batch_name: str,
    reviewer: str,
    config: LeakageConfig,
    *,
    provider: EmbeddingProvider | None = None,
) -> ApprovalGateResult:
    """Validate all mandatory approval requirements."""

    if not re.fullmatch(
        r"batch_[a-z0-9_]+",
        batch_name,
    ):
        raise ApprovalGateError(
            "Invalid batch name"
        )

    if not reviewer.strip():
        raise ApprovalGateError(
            "Reviewer is required"
        )

    if not config.semantic_enabled:
        raise ApprovalGateError(
            "Semantic screening is mandatory"
        )

    if not config.compare_within_partition:
        raise ApprovalGateError(
            "Within-partition screening is mandatory"
        )

    if provider is None:
        raise ApprovalGateError(
            "Embedding provider is required"
        )

    if not candidate_paths:
        raise ApprovalGateError(
            "Candidate datasets are required"
        )

    registry_path = Path(registry_path).resolve()

    package_path = Path(
        review_package_path
    ).resolve()

    adjudication_path = Path(
        adjudication_path
    ).resolve()

    candidates = [
        Path(path).resolve()
        for path in candidate_paths
    ]

    candidate_set = set(candidates)

    if len(candidate_set) != len(candidates):
        raise ApprovalGateError(
            "Duplicate candidate paths"
        )

    try:

        require_no_pending_transaction(
            package_path.parent
        )

        require_no_pending_transaction(
            adjudication_path.parent
        )
        registry_before = snapshot_files(
            {registry_path}
        )

        require_repository_integrity(
            registry_path
        )

        active_paths = {
            Path(path).resolve()
            for path in registered_paths(
                registry_path,
                include_drafts=False,
            )
        }

        registered = {
            Path(path).resolve()
            for path in registered_paths(
                registry_path,
                include_drafts=True,
            )
        }

        if not active_paths.issubset(registered):
            raise ApprovalGateError(
                "Inconsistent registry selection"
            )

        if candidate_set & active_paths:
            raise ApprovalGateError(
                "Active releases cannot be candidates"
            )

        dataset_paths = registered | candidate_set

        artifact_paths = {
            package_path,
            adjudication_path,
        }

        if (
            len(artifact_paths) != 2
            or artifact_paths & dataset_paths
            or registry_path in artifact_paths
        ):
            raise ApprovalGateError(
                "Invalid review artifact paths"
            )

        tracked_paths = (
            dataset_paths
            | artifact_paths
            | {registry_path}
        )

        before = snapshot_files(tracked_paths)

        if before[str(registry_path)] != (
            registry_before[str(registry_path)]
        ):
            raise ApprovalGateError(
                "Registry changed during loading"
            )

        # Load each dataset only once.
        loaded = {
            path: load_dataset(path)
            for path in sorted(dataset_paths)
        }

        candidates_cases = [
            case
            for path in sorted(candidate_set)
            for case in loaded[path]
        ]

        if not candidates_cases:
            raise ApprovalGateError(
                "Candidate collection is empty"
            )

        if any(
            case.review_status != ReviewStatus.DRAFT
            or case.reviewer is not None
            for case in candidates_cases
        ):
            raise ApprovalGateError(
                "Candidates must be unreviewed drafts"
            )

        existing = [
            case
            for path in sorted(
                registered - candidate_set
            )
            for case in loaded[path]
        ]

        # Reuse existing exact duplicate, integrity
        # and cross-partition validation.
        validate_generation_collection(
            existing,
            candidates_cases,
        )

        screening_cases = [
            case
            for path in sorted(dataset_paths)
            for case in loaded[path]
        ]

        # Never trust a supplied historical report.
        report = execute_protected_screening(
            screening_cases,
            config,
            provider=provider,
        )

        expected_pairs = (
            len(screening_cases)
            * (len(screening_cases) - 1)
            // 2
        )

        if (
            report.total_cases != len(screening_cases)
            or report.compared_pairs != expected_pairs
            or not report.semantic_enabled
        ):
            raise ApprovalGateError(
                "Incomplete screening coverage"
            )

        package = load_review_package(
            package_path
        )

        adjudications = load_leakage_adjudications(
            adjudication_path
        )

        if package.batch_name != batch_name:
            raise ApprovalGateError(
                "Review package batch mismatch"
            )

        if (
            package.reviews.reviewer != reviewer.strip()
            or adjudications.reviewer != reviewer.strip()
        ):
            raise ApprovalGateError(
                "Reviewer mismatch"
            )

        validate_review_package(
            package,
            candidates_cases,
        )
        
        if not isinstance(package.leakage_report, dict):
            raise ApprovalGateError(
                "Review package screening evidence is missing"
            )

        recorded_data = package.leakage_report.get(
            "provenance"
        )

        if not isinstance(recorded_data, dict):
            raise ApprovalGateError(
                "Review package screening provenance is missing"
            )

        if report.provenance is None:
            raise ApprovalGateError(
                "Current screening provenance is missing"
            )

        recorded_provenance = (
            ScreeningProvenance.model_validate(
                recorded_data
            )
        )

        current_provenance = (
            ScreeningProvenance.model_validate(
                report.provenance
            )
        )

        if not recorded_provenance.semantic_enabled:
            raise ApprovalGateError(
                "Recorded review requires semantic screening"
            )

        if not recorded_provenance.embedding_digest:
            raise ApprovalGateError(
                "Recorded embedding model digest is missing"
            )

        validate_screening_provenance(
            recorded_provenance,
            current_provenance,
        )

        # Reconstruct expected immutable review material
        # from fresh screening results.
        expected_package = prepare_review_package(
            batch_name,
            candidates_cases,
            reviewer,
            leakage_report=report,
        )

        if (
            package.package_sha256
            != expected_package.package_sha256
        ):
            raise ApprovalGateError(
                "Stale review package screening evidence"
            )

        # Pending and confirmed leakage findings
        # must block approval.
        validate_leakage_adjudications(
            screening_cases,
            report,
            adjudications,
            require_resolved=True,
        )

        original_hashes = (
            calculate_collection_fingerprints(
                candidates_cases
            )
        )

        # Strict content-bound approval only.
        approved = approve_content_bound_cases(
            candidates_cases,
            package.reviews,
        )

        if (
            calculate_collection_fingerprints(approved)
            != original_hashes
        ):
            raise ApprovalGateError(
                "Content changed during approval"
            )

        if any(
            case.review_status != ReviewStatus.APPROVED
            or case.reviewer != reviewer.strip()
            for case in approved
        ):
            raise ApprovalGateError(
                "Invalid approved record metadata"
            )

        require_repository_integrity(
            registry_path
        )

        after = snapshot_files(tracked_paths)

        if before != after:
            raise ApprovalGateError(
                "Source files changed during approval"
            )

        verify_approval_snapshot(before)

        require_no_pending_transaction(
            package_path.parent
        )

        require_no_pending_transaction(
            adjudication_path.parent
        )
        return ApprovalGateResult(
            batch_name=batch_name,
            approved_cases=approved,
            candidate_count=len(approved),
            screening_count=len(screening_cases),
            compared_pairs=report.compared_pairs,
            leakage_findings=len(report.findings),
            package_sha256=package.package_sha256,
            screening_sha256=(
                adjudications.screening_sha256
            ),
            policy_sha256=hash_payload(
                config.model_dump(mode="json")
            ),
            provenance_sha256=current_provenance.fingerprint(),
            embedding_digest=current_provenance.embedding_digest,
            source_checksums=before,
        )

    except ApprovalGateError:
        raise

    except Exception as exc:
        raise ApprovalGateError(
            f"Approval blocked: {exc}"
        ) from exc
