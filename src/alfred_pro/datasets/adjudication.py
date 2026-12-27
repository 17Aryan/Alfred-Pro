"""Content-bound human adjudication of leakage findings."""

import hashlib
import json

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.fingerprint import (
    FINGERPRINT_VERSION,
    calculate_collection_fingerprints,
)
from alfred_pro.datasets.leakage import LeakageReport


ADJUDICATION_VERSION = "1.0.0"


class AdjudicationError(Exception):
    """Raised when leakage adjudication validation fails."""


class LeakageDecision(BaseModel):
    """Human decision bound to two evaluation cases."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    finding_id: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )

    first_case_id: str = Field(min_length=1)
    second_case_id: str = Field(min_length=1)

    first_content_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )

    second_content_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )

    decision: Literal[
        "pending",
        "confirmed_leakage",
        "distinct_cases",
    ] = "pending"

    rationale: str = ""


class LeakageAdjudications(BaseModel):
    """Versioned collection of human leakage decisions."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    schema_version: Literal["1.0.0"] = "1.0.0"

    fingerprint_version: Literal["1.0.0"]

    reviewer: str = Field(min_length=1)

    screening_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )

    decisions: list[LeakageDecision]


def hash_payload(payload: dict) -> str:
    """Generate a deterministic SHA-256 fingerprint."""

    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(
        serialized
    ).hexdigest()


def calculate_finding_id(
    first_case_id: str,
    second_case_id: str,
    first_sha256: str,
    second_sha256: str,
) -> str:
    """Generate an order-independent case-pair identity."""

    if first_case_id == second_case_id:
        raise AdjudicationError(
            "A case cannot be compared with itself"
        )

    pair = sorted([
        (first_case_id, first_sha256),
        (second_case_id, second_sha256),
    ])

    return hash_payload({
        "schema_version": ADJUDICATION_VERSION,
        "fingerprint_version": FINGERPRINT_VERSION,
        "pair": pair,
    })


def build_screening_evidence(
    cases: list[GoldenTestCase],
    report: LeakageReport,
) -> tuple[str, list[dict]]:
    """Bind screening evidence to current case content."""

    try:
        fingerprints = (
            calculate_collection_fingerprints(cases)
        )

    except ValueError as exc:
        raise AdjudicationError(str(exc)) from exc

    if report.total_cases != len(cases):
        raise AdjudicationError(
            "Screening collection count mismatch"
        )

    partitions = {
        case.test_case_id: case.partition.value
        for case in cases
    }

    evidence = []
    seen = set()

    for finding in report.findings:

        first = finding.first_case_id
        second = finding.second_case_id

        if (
            first not in fingerprints
            or second not in fingerprints
        ):
            raise AdjudicationError(
                "Unknown case ID in leakage finding"
            )

        if (
            finding.first_partition != partitions[first]
            or finding.second_partition != partitions[second]
            or finding.cross_partition
            != (partitions[first] != partitions[second])
        ):
            raise AdjudicationError(
                "Leakage finding partition mismatch"
            )

        finding_id = calculate_finding_id(
            first,
            second,
            fingerprints[first],
            fingerprints[second],
        )

        if finding_id in seen:
            raise AdjudicationError(
                "Duplicate leakage finding"
            )

        seen.add(finding_id)

        first, second = sorted([first, second])

        evidence.append({
            "finding_id": finding_id,
            "first_case_id": first,
            "second_case_id": second,
            "first_content_sha256": fingerprints[first],
            "second_content_sha256": fingerprints[second],
            "first_partition": partitions[first],
            "second_partition": partitions[second],
            "detection_methods": sorted(
                finding.detection_methods
            ),
            "lexical_score": finding.lexical_score,
            "semantic_score": finding.semantic_score,
            "severity": finding.severity,
        })

    evidence.sort(
        key=lambda item: item["finding_id"]
    )

    screening_payload = {
        "schema_version": ADJUDICATION_VERSION,
        "fingerprint_version": FINGERPRINT_VERSION,
        "collection": fingerprints,
        "total_cases": report.total_cases,
        "compared_pairs": report.compared_pairs,
        "semantic_enabled": report.semantic_enabled,
        "findings": evidence,
    }

    # Bind screening policy and model identity when available.
    if report.provenance is not None:
        screening_payload["provenance"] = (
            report.provenance
        )

    screening_sha256 = hash_payload(
        screening_payload
    )

    return screening_sha256, evidence



def prepare_leakage_adjudications(
    cases: list[GoldenTestCase],
    report: LeakageReport,
    reviewer: str,
) -> LeakageAdjudications:
    """Prepare pending human decisions."""

    if not cases:
        raise AdjudicationError(
            "Screening collection cannot be empty"
        )

    if not reviewer.strip():
        raise AdjudicationError(
            "Reviewer is required"
        )

    screening_sha256, evidence = (
        build_screening_evidence(cases, report)
    )

    decisions = [
        LeakageDecision(
            finding_id=item["finding_id"],
            first_case_id=item["first_case_id"],
            second_case_id=item["second_case_id"],
            first_content_sha256=(
                item["first_content_sha256"]
            ),
            second_content_sha256=(
                item["second_content_sha256"]
            ),
            decision="pending",
            rationale="",
        )
        for item in evidence
    ]

    return LeakageAdjudications(
        fingerprint_version=FINGERPRINT_VERSION,
        reviewer=reviewer.strip(),
        screening_sha256=screening_sha256,
        decisions=decisions,
    )


def validate_leakage_adjudications(
    cases: list[GoldenTestCase],
    report: LeakageReport,
    adjudications: LeakageAdjudications,
    *,
    require_resolved: bool = True,
) -> None:
    """Validate human decisions against current evidence."""

    # Revalidate editable model fields.
    try:
        adjudications = (
            LeakageAdjudications.model_validate(
                adjudications.model_dump(mode="json")
            )
        )

    except ValueError as exc:
        raise AdjudicationError(
            f"Invalid adjudication data: {exc}"
        ) from exc

    expected = prepare_leakage_adjudications(
        cases,
        report,
        adjudications.reviewer,
    )

    if (
        adjudications.screening_sha256
        != expected.screening_sha256
    ):
        raise AdjudicationError(
            "Stale screening evidence. "
            "Leakage screening and review are required again."
        )

    expected_decisions = {
        item.finding_id: item
        for item in expected.decisions
    }

    actual_decisions = {
        item.finding_id: item
        for item in adjudications.decisions
    }

    if len(actual_decisions) != len(
        adjudications.decisions
    ):
        raise AdjudicationError(
            "Duplicate adjudication decisions"
        )

    if set(actual_decisions) != set(expected_decisions):
        raise AdjudicationError(
            "Adjudication findings do not match screening"
        )

    for finding_id, actual in actual_decisions.items():

        original = expected_decisions[finding_id]

        immutable_fields = (
            "first_case_id",
            "second_case_id",
            "first_content_sha256",
            "second_content_sha256",
        )

        for field in immutable_fields:

            if getattr(actual, field) != getattr(
                original, field
            ):
                raise AdjudicationError(
                    f"Stale case binding: {finding_id}"
                )

        if actual.decision != "pending":

            if not actual.rationale.strip():
                raise AdjudicationError(
                    f"Decision rationale required: "
                    f"{finding_id}"
                )

        if require_resolved:

            if actual.decision == "pending":
                raise AdjudicationError(
                    f"Pending leakage adjudication: "
                    f"{finding_id}"
                )

            if actual.decision == "confirmed_leakage":
                raise AdjudicationError(
                    f"Confirmed leakage blocks release: "
                    f"{finding_id}"
                )
