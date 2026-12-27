"""Human review management, reporting and documentation."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.leakage import (
    LeakageConfig,
    LeakageReport,
)
from alfred_pro.datasets.embeddings import EmbeddingProvider
from alfred_pro.datasets.screening_provenance import (
    execute_protected_screening,
)
from alfred_pro.datasets.review_package import (
    ReviewPackage,
    prepare_review_package,
    validate_review_package,
)
from alfred_pro.datasets.adjudication import (
    LeakageAdjudications,
    validate_leakage_adjudications,
)
from alfred_pro.datasets.review_store import (
    load_review_package,
    load_leakage_adjudications,
)
from alfred_pro.datasets.review_csv import (
    DATASET_REVIEW_COLUMNS,
    LEAKAGE_REVIEW_COLUMNS,
    build_dataset_review_rows,
    build_leakage_review_rows,
    serialize_review_csv,
    publish_review_csv,
    safe_csv_cell,
)
from alfred_pro.datasets.review_csv_import import (
    import_dataset_review_csv,
    import_leakage_review_csv,
)
from alfred_pro.datasets.review_transaction import (
    atomic_write_bytes,
    json_bytes,
    load_existing_comments,
    persist_review_decisions,
    require_no_pending_transaction,
)
from alfred_pro.datasets.release_guard import (
    require_repository_integrity,
)


class HumanReviewError(RuntimeError):
    """Raised when human review management fails."""


@dataclass
class HumanReviewContext:

    registry_path: Path

    candidate_cases: list[GoldenTestCase]
    screening_cases: list[GoldenTestCase]

    report: LeakageReport

    package: ReviewPackage
    adjudications: LeakageAdjudications

    package_path: Path
    adjudication_path: Path
    comments_path: Path

    comments: dict[str, str]

    source_snapshot: dict[Path, bytes | None]


def verify_source_snapshot(context):

    for path, original in context.source_snapshot.items():

        current = (
            path.read_bytes()
            if path.exists()
            else None
        )

        if current != original:

            raise HumanReviewError(
                f"Review source changed: {path}"
            )


def load_human_review_context(
    registry_path,
    candidate_paths,
    package_path,
    adjudication_path,
    config: LeakageConfig,
    *,
    provider: EmbeddingProvider | None = None,
) -> HumanReviewContext:

    registry_path = Path(registry_path).resolve()
    package_path = Path(package_path).resolve()

    adjudication_path = Path(
        adjudication_path
    ).resolve()

    if package_path.parent != adjudication_path.parent:

        raise HumanReviewError(
            "Review artifacts must share a directory"
        )

    root = package_path.parent

    require_no_pending_transaction(root)

    if not config.semantic_enabled:

        raise HumanReviewError(
            "Semantic screening is required"
        )

    if not config.compare_within_partition:

        raise HumanReviewError(
            "Complete pairwise screening is required"
        )

    if provider is None:

        raise HumanReviewError(
            "Embedding provider is required"
        )

    registry_before = registry_path.read_bytes()

    require_repository_integrity(registry_path)

    candidates = [
        Path(path).resolve()
        for path in candidate_paths
    ]

    if not candidates:

        raise HumanReviewError(
            "Candidate datasets are required"
        )

    if len(candidates) != len(set(candidates)):

        raise HumanReviewError(
            "Duplicate candidate paths"
        )

    active = {
        Path(path).resolve()
        for path in registered_paths(
            registry_path,
            include_drafts=False,
        )
    }

    if active & set(candidates):

        raise HumanReviewError(
            "Active releases cannot be candidates"
        )

    registered = {
        Path(path).resolve()
        for path in registered_paths(
            registry_path,
            include_drafts=True,
        )
    }

    screening_paths = registered | set(candidates)

    suffix = "_review_package.json"

    if not package_path.name.endswith(suffix):

        raise HumanReviewError(
            "Invalid review package filename"
        )

    batch = package_path.name.removesuffix(suffix)

    if adjudication_path.name != (
        f"{batch}_adjudications.json"
    ):

        raise HumanReviewError(
            "Review artifact batch mismatch"
        )

    comments_path = root / f"{batch}_comments.json"

    source_paths = screening_paths | {
        registry_path,
        package_path,
        adjudication_path,
        comments_path,
    }

    snapshot = {
        path: (
            path.read_bytes()
            if path.exists()
            else None
        )
        for path in source_paths
    }

    if snapshot[registry_path] != registry_before:

        raise HumanReviewError(
            "Registry changed during loading"
        )

    loaded = {
        path: load_dataset(path)
        for path in sorted(screening_paths)
    }

    candidate_cases = [
        case
        for path in sorted(candidates)
        for case in loaded[path]
    ]

    screening_cases = [
        case
        for path in sorted(screening_paths)
        for case in loaded[path]
    ]

    package = load_review_package(package_path)

    adjudications = load_leakage_adjudications(
        adjudication_path
    )

    if package.batch_name != batch:

        raise HumanReviewError(
            "Review package batch mismatch"
        )

    if package.reviews.reviewer != adjudications.reviewer:

        raise HumanReviewError(
            "Review artifact reviewer mismatch"
        )

    validate_review_package(
        package,
        candidate_cases,
    )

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
        or not report.provenance
    ):

        raise HumanReviewError(
            "Incomplete protected screening"
        )

    expected = prepare_review_package(
        package.batch_name,
        candidate_cases,
        package.reviews.reviewer,
        leakage_report=report,
    )

    if expected.package_sha256 != package.package_sha256:

        raise HumanReviewError(
            "Stale review package evidence"
        )

    validate_leakage_adjudications(
        screening_cases,
        report,
        adjudications,
        require_resolved=False,
    )

    comments = load_existing_comments(
        comments_path,
        package,
    )

    context = HumanReviewContext(
        registry_path=registry_path,
        candidate_cases=candidate_cases,
        screening_cases=screening_cases,
        report=report,
        package=package,
        adjudications=adjudications,
        package_path=package_path,
        adjudication_path=adjudication_path,
        comments_path=comments_path,
        comments=comments,
        source_snapshot=snapshot,
    )

    verify_source_snapshot(context)

    require_no_pending_transaction(root)

    return context


def build_review_summary(
    package,
    adjudications,
    comments=None,
) -> dict:

    comments = comments or {}

    reviews = Counter(
        item.decision
        for item in package.reviews.decisions
    )

    leakage = Counter(
        item.decision
        for item in adjudications.decisions
    )

    total_cases = len(package.reviews.decisions)

    total_findings = len(adjudications.decisions)

    blockers = []

    for item in package.reviews.decisions:

        if item.decision != "approved":

            blockers.append({
                "type": "dataset_review",
                "id": item.test_case_id,
                "reason": item.decision,
            })

    for item in adjudications.decisions:

        if (
            item.decision != "distinct_cases"
            or not item.rationale.strip()
        ):

            blockers.append({
                "type": "leakage_adjudication",
                "id": item.finding_id,
                "reason": (
                    item.decision
                    if item.decision != "distinct_cases"
                    else "missing_rationale"
                ),
            })

    approved = reviews.get("approved", 0)

    reviewed = (
        approved + reviews.get("rejected", 0)
    )

    resolved = (
        leakage.get("distinct_cases", 0)
        + leakage.get("confirmed_leakage", 0)
    )

    return {
        "schema_version": "1.0.0",
        "batch_name": package.batch_name,
        "reviewer": package.reviews.reviewer,
        "package_sha256": package.package_sha256,
        "screening_sha256": (
            adjudications.screening_sha256
        ),
        "total_cases": total_cases,
        "total_leakage_findings": total_findings,
        "dataset_review_counts": {
            name: reviews.get(name, 0)
            for name in (
                "pending", "approved", "rejected"
            )
        },
        "leakage_review_counts": {
            name: leakage.get(name, 0)
            for name in (
                "pending",
                "distinct_cases",
                "confirmed_leakage",
            )
        },
        "dataset_review_completion_percent": (
            round(100 * reviewed / total_cases, 2)
            if total_cases else 0.0
        ),
        "dataset_approval_percent": (
            round(100 * approved / total_cases, 2)
            if total_cases else 0.0
        ),
        "leakage_review_completion_percent": (
            round(100 * resolved / total_findings, 2)
            if total_findings else 100.0
        ),
        "reviewer_comments_count": len(comments),
        "blocker_count": len(blockers),
        "blockers": blockers,
        "human_validation_complete": (
            total_cases > 0 and not blockers
        ),
        "release_authorized": False,
        "registry_modified": False,
    }


def build_validation_guide(summary: dict) -> str:

    return f"""# Alfred Pro — Human Validation Guide

Batch: {summary['batch_name']}
Reviewer: {summary['reviewer']}

## Review scope

- Dataset records: {summary['total_cases']}
- Leakage findings: {summary['total_leakage_findings']}

## Dataset review

Open dataset_human_review.csv.

Validate the prompt or conversation, reference answer,
reference context, expected behavior, evaluation criteria,
applicable evaluators and assigned partition.

Edit only:
- decision
- reviewer_comments

Allowed decisions:
- pending: further investigation required.
- approved: content and evaluation criteria are correct.
- rejected: content requires correction.

Do not correct the reference answer directly in the CSV.
Record the required correction in reviewer_comments.

## Leakage adjudication

Open leakage_adjudication_review.csv.

Compare both cases, their expected answers, evaluation
objectives, partitions and similarity scores.

Edit only:
- decision
- rationale

Allowed decisions:
- pending: investigation is incomplete.
- distinct_cases: cases evaluate meaningfully different
  behavior and do not represent prohibited leakage.
- confirmed_leakage: overlapping evaluation content
  requires corrective action.

A meaningful rationale is mandatory for resolved findings.

Do not dismiss a finding solely because its similarity
score is below an arbitrary personal threshold.

## Spreadsheet safety

Import the CSV using Excel Data > From Text/CSV.
Select UTF-8 and comma as the delimiter.
Disable automatic type detection or set all columns to Text.

Preserve identifiers, hashes, apostrophes, multiline
content and all immutable fields.

Do not enable formulas or external links.

If Excel changes immutable values during saving,
use a text-preserving CSV editor instead.

Save a separate edited CSV copy. Keep the original export.

## Completion

1. Complete the required human decisions.
2. Run preview-import.
3. Resolve validation errors.
4. Run import.
5. Run status.
6. Complete the independent strict approval gate.

Rejected records and confirmed leakage block release.

A successful import is not release authorization.

Keep these files private. They may contain holdout
evaluation answers and sensitive review material.
"""


def export_human_review(
    context: HumanReviewContext,
    output_root,
) -> dict:

    verify_source_snapshot(context)

    require_no_pending_transaction(
        context.package_path.parent
    )

    output = Path(output_root).resolve()

    dataset_rows = build_dataset_review_rows(
        context.package,
        context.candidate_cases,
    )

    for row in dataset_rows:

        row["reviewer_comments"] = safe_csv_cell(
            context.comments.get(
                row["test_case_id"],
                "",
            )
        )

    leakage_rows = build_leakage_review_rows(
        context.screening_cases,
        context.report,
        context.adjudications,
    )

    for row in dataset_rows + leakage_rows:

        if any(len(value) > 32767 for value in row.values()):

            raise HumanReviewError(
                "Review content exceeds Excel cell limit. "
                "Supplemental review material is required."
            )

    dataset_content = serialize_review_csv(
        DATASET_REVIEW_COLUMNS,
        dataset_rows,
    )

    leakage_content = serialize_review_csv(
        LEAKAGE_REVIEW_COLUMNS,
        leakage_rows,
    )

    dataset_path = output / "dataset_human_review.csv"

    leakage_path = (
        output / "leakage_adjudication_review.csv"
    )

    # Check both destinations before publishing either.
    for path, content in (
        (dataset_path, dataset_content),
        (leakage_path, leakage_content),
    ):

        if path.exists() and path.read_bytes() != content:

            raise HumanReviewError(
                f"Existing review CSV differs: {path}. "
                "Use a new export directory."
            )

    summary = build_review_summary(
        context.package,
        context.adjudications,
        context.comments,
    )

    verify_source_snapshot(context)

    dataset_status = publish_review_csv(
        dataset_path,
        dataset_content,
    )

    leakage_status = publish_review_csv(
        leakage_path,
        leakage_content,
    )

    atomic_write_bytes(
        output / "human_validation_guide.md",
        build_validation_guide(summary).encode("utf-8"),
    )

    atomic_write_bytes(
        output / "human_validation_summary.json",
        json_bytes(summary),
    )

    verify_source_snapshot(context)

    require_no_pending_transaction(
        context.package_path.parent
    )

    return {
        "dataset_csv_status": dataset_status,
        "leakage_csv_status": leakage_status,
        "output_directory": str(output),
        "summary": summary,
    }


def preview_human_review_import(
    context,
    dataset_csv,
    leakage_csv,
) -> dict:

    verify_source_snapshot(context)

    require_no_pending_transaction(
        context.package_path.parent
    )

    dataset_result = import_dataset_review_csv(
        dataset_csv,
        context.package,
        context.candidate_cases,
        existing_comments=context.comments,
    )

    leakage_result = import_leakage_review_csv(
        leakage_csv,
        context.screening_cases,
        context.report,
        context.adjudications,
    )

    verify_source_snapshot(context)

    require_no_pending_transaction(
        context.package_path.parent
    )

    return {
        "status": "preview",
        "dataset_decisions_changed": (
            dataset_result.changed_decisions
        ),
        "leakage_decisions_changed": (
            leakage_result.changed_decisions
        ),
        "summary": build_review_summary(
            dataset_result.package,
            leakage_result.adjudications,
            dataset_result.reviewer_comments,
        ),
        "artifacts_modified": False,
        "release_authorized": False,
    }


def apply_human_review_import(
    context,
    dataset_csv,
    leakage_csv,
) -> dict:

    verify_source_snapshot(context)

    require_no_pending_transaction(
        context.package_path.parent
    )

    result = persist_review_decisions(
        dataset_csv=dataset_csv,
        leakage_csv=leakage_csv,
        package_path=context.package_path,
        adjudication_path=context.adjudication_path,
        comments_path=context.comments_path,
        candidate_cases=context.candidate_cases,
        screening_cases=context.screening_cases,
        report=context.report,
    )

    return result.to_dict()
