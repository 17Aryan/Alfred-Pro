"""Dataset partitioning and leakage validation."""

from collections import defaultdict
from dataclasses import dataclass, field

from alfred_pro.datasets.schema import GoldenTestCase


@dataclass
class PartitionReport:
    total_cases: int
    partition_counts: dict[str, int]
    leakage_issues: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.leakage_issues


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _input_signature(case: GoldenTestCase) -> tuple:
    return (
        _normalize(case.input_prompt or ""),
        tuple(
            (message.role, _normalize(message.content))
            for message in case.conversation
        ),
    )


def validate_partitions(
    cases: list[GoldenTestCase],
) -> PartitionReport:
    """Detect IDs and identical inputs crossing partitions."""

    counts = defaultdict(int)
    by_id = defaultdict(set)
    by_input = defaultdict(set)

    for case in cases:
        partition = case.partition.value
        counts[partition] += 1

        by_id[case.test_case_id].add(partition)
        by_input[_input_signature(case)].add(partition)

    issues = []

    for case_id, partitions in by_id.items():
        if len(partitions) > 1:
            issues.append(
                f"Case {case_id} appears across partitions: "
                f"{sorted(partitions)}"
            )

    for signature, partitions in by_input.items():
        if len(partitions) > 1:
            issues.append(
                "Identical input appears across partitions: "
                f"{sorted(partitions)}"
            )

    return PartitionReport(
        total_cases=len(cases),
        partition_counts=dict(counts),
        leakage_issues=issues,
    )
