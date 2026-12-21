
"""Dataset release-readiness quality gates."""

from dataclasses import dataclass, field
from pathlib import Path

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.integrity import validate_dataset_integrity
from alfred_pro.datasets.partitioning import validate_partitions
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.schema import ReviewStatus
from alfred_pro.datasets.versioning import verify_manifest


REQUIRED_PARTITIONS = {"golden", "calibration", "holdout"}


@dataclass
class ReadinessReport:
    profile: str
    ready: bool = False
    total_cases: int = 0
    approved_cases: int = 0
    partition_counts: dict[str, int] = field(
        default_factory=dict
    )
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "profile": self.profile,
            "ready": self.ready,
            "total_cases": self.total_cases,
            "approved_cases": self.approved_cases,
            "partition_counts": self.partition_counts,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def manifest_for(path: Path) -> Path:
    """Return the manifest path for an approved release."""
    return path.with_name(
        path.stem + "_manifest.json"
    )


def check_release_readiness(
    registry_path: str | Path,
    profile: str = "mvp",
) -> ReadinessReport:
    """Validate active releases without modifying datasets."""

    if profile not in {"mvp", "phase2_full"}:
        raise ValueError(
            f"Unsupported readiness profile: {profile}"
        )

    report = ReadinessReport(profile=profile)
    registry_path = Path(registry_path)

    try:
        paths = registered_paths(
            registry_path,
            include_drafts=False,
        )
    except Exception as exc:
        report.errors.append(
            f"Registry validation failed: {exc}"
        )
        return report

    if not paths:
        report.errors.append(
            "No active approved datasets registered"
        )
        return report

    all_cases = []
    seen_ids = set()

    for path in paths:
        path = Path(path)

        try:
            cases = load_dataset(path)
        except Exception as exc:
            report.errors.append(
                f"{path.name}: loading failed: {exc}"
            )
            continue

        if not cases:
            report.errors.append(
                f"{path.name}: dataset is empty"
            )
            continue

        versions = {
            case.dataset_version for case in cases
        }

        if len(versions) != 1:
            report.errors.append(
                f"{path.name}: mixed dataset versions"
            )

        integrity = validate_dataset_integrity(cases)

        if not integrity.is_valid:
            report.errors.append(
                f"{path.name}: integrity errors: "
                f"{integrity.issues}"
            )

        if integrity.warning_count:
            report.warnings.append(
                f"{path.name}: integrity warnings: "
                f"{integrity.issues}"
            )

        manifest = manifest_for(path)

        if not manifest.is_file():
            report.errors.append(
                f"{path.name}: release manifest missing"
            )
        else:
            try:
                if verify_manifest(path, manifest) is not True:
                    report.errors.append(
                        f"{path.name}: manifest invalid"
                    )
            except Exception as exc:
                report.errors.append(
                    f"{path.name}: manifest invalid: {exc}"
                )

        for case in cases:
            report.total_cases += 1

            partition = case.partition.value

            report.partition_counts[partition] = (
                report.partition_counts.get(partition, 0) + 1
            )

            if partition != path.parent.name:
                report.errors.append(
                    f"{case.test_case_id}: partition mismatch"
                )

            if case.test_case_id in seen_ids:
                report.errors.append(
                    f"{case.test_case_id}: duplicate active ID"
                )

            seen_ids.add(case.test_case_id)

            if (
                case.review_status == ReviewStatus.APPROVED
                and case.reviewer
                and case.reviewer.strip()
            ):
                report.approved_cases += 1
            else:
                report.errors.append(
                    f"{case.test_case_id}: not approved"
                )

        all_cases.extend(cases)

    if all_cases:
        partition_report = validate_partitions(all_cases)

        if not partition_report.is_valid:
            report.errors.extend(
                partition_report.leakage_issues
            )

    if profile == "phase2_full":
        if report.approved_cases < 100:
            report.errors.append(
                "Full Phase 2 requires at least "
                "100 approved cases"
            )

        missing = REQUIRED_PARTITIONS - set(
            report.partition_counts
        )

        if missing:
            report.errors.append(
                f"Required partitions missing: "
                f"{sorted(missing)}"
            )

    report.ready = (
        report.total_cases > 0
        and report.approved_cases == report.total_cases
        and not report.errors
    )

    return report
