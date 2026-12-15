"""Human review eligibility checks."""

from dataclasses import dataclass, field

from alfred_pro.datasets.schema import (
    GoldenTestCase,
    ReviewStatus,
)


@dataclass
class ReviewReport:
    total_cases: int
    approved_cases: int
    issues: list[str] = field(default_factory=list)

    @property
    def approval_rate(self) -> float:
        if self.total_cases == 0:
            return 0.0
        return self.approved_cases / self.total_cases

    @property
    def is_valid(self) -> bool:
        return not self.issues


def validate_reviews(
    cases: list[GoldenTestCase],
) -> ReviewReport:
    """Check whether cases are approved for trusted use."""

    issues = []
    approved = 0

    for case in cases:
        if case.review_status == ReviewStatus.APPROVED:
            if not case.reviewer or not case.reviewer.strip():
                issues.append(
                    f"{case.test_case_id}: reviewer missing"
                )
            else:
                approved += 1
        else:
            issues.append(
                f"{case.test_case_id}: not approved "
                f"({case.review_status.value})"
            )

    return ReviewReport(
        total_cases=len(cases),
        approved_cases=approved,
        issues=issues,
    )
