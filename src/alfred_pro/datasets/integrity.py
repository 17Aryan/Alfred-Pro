"""Collection-level integrity checks for golden datasets."""

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum

from alfred_pro.datasets.schema import GoldenTestCase


class IssueSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


class IssueCode(str, Enum):
    DUPLICATE_ID = "duplicate_id"
    DUPLICATE_CASE = "duplicate_case"
    CONFLICTING_REFERENCE = "conflicting_reference"
    MIXED_VERSIONS = "mixed_versions"
    EMPTY_RULE = "empty_rule"


@dataclass(frozen=True)
class IntegrityIssue:
    code: IssueCode
    severity: IssueSeverity
    message: str
    case_ids: tuple[str, ...] = ()


@dataclass
class IntegrityReport:
    total_cases: int
    issues: list[IntegrityIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not any(
            issue.severity == IssueSeverity.ERROR
            for issue in self.issues
        )

    @property
    def error_count(self) -> int:
        return sum(
            issue.severity == IssueSeverity.ERROR
            for issue in self.issues
        )

    @property
    def warning_count(self) -> int:
        return sum(
            issue.severity == IssueSeverity.WARNING
            for issue in self.issues
        )


def _normalize(text: str) -> str:
    """Normalize whitespace and case for comparisons."""
    return " ".join(text.casefold().split())


def _input_key(case: GoldenTestCase) -> tuple:
    """Build a comparable representation of the test input."""
    return (
        _normalize(case.input_prompt or ""),
        tuple(
            (message.role, _normalize(message.content))
            for message in case.conversation
        ),
    )


def _reference_key(case: GoldenTestCase) -> str:
    """Normalize the reference answer."""
    return _normalize(case.reference_response or "")


def validate_dataset_integrity(
    cases: list[GoldenTestCase],
) -> IntegrityReport:
    """Validate relationships across dataset records."""

    report = IntegrityReport(total_cases=len(cases))

    by_id = defaultdict(list)
    by_input = defaultdict(list)
    versions = set()

    for case in cases:
        by_id[case.test_case_id].append(case)
        by_input[_input_key(case)].append(case)
        versions.add(case.dataset_version)

        rules = (
            case.evaluation_criteria
            + case.applicable_evaluators
        )

        if any(not rule.strip() for rule in rules):
            report.issues.append(
                IntegrityIssue(
                    code=IssueCode.EMPTY_RULE,
                    severity=IssueSeverity.ERROR,
                    message="Empty evaluation rule detected.",
                    case_ids=(case.test_case_id,),
                )
            )

    for case_id, group in by_id.items():
        if len(group) > 1:
            report.issues.append(
                IntegrityIssue(
                    code=IssueCode.DUPLICATE_ID,
                    severity=IssueSeverity.ERROR,
                    message=f"Duplicate case ID: {case_id}",
                    case_ids=(case_id,),
                )
            )

    for group in by_input.values():
        if len(group) < 2:
            continue

        references = {
            _reference_key(case)
            for case in group
        }

        case_ids = tuple(
            case.test_case_id for case in group
        )

        if len(references) > 1:
            report.issues.append(
                IntegrityIssue(
                    code=IssueCode.CONFLICTING_REFERENCE,
                    severity=IssueSeverity.ERROR,
                    message=(
                        "Identical inputs have different "
                        "reference responses."
                    ),
                    case_ids=case_ids,
                )
            )
        else:
            report.issues.append(
                IntegrityIssue(
                    code=IssueCode.DUPLICATE_CASE,
                    severity=IssueSeverity.WARNING,
                    message=(
                        "Potential duplicate evaluation cases."
                    ),
                    case_ids=case_ids,
                )
            )

    if len(versions) > 1:
        report.issues.append(
            IntegrityIssue(
                code=IssueCode.MIXED_VERSIONS,
                severity=IssueSeverity.ERROR,
                message=(
                    "Dataset contains multiple versions: "
                    + ", ".join(sorted(versions))
                ),
            )
        )

    return report
