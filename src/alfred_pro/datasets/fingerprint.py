"""Deterministic fingerprints for evaluation dataset records."""

import hashlib
import json

from alfred_pro.datasets.schema import GoldenTestCase


FINGERPRINT_VERSION = "1.0.0"

REVIEW_METADATA_FIELDS = frozenset({
    "review_status",
    "reviewer",
})


def canonical_case_content(
    case: GoldenTestCase,
) -> bytes:
    """Serialize reviewed content deterministically."""

    record = case.model_dump(
        mode="json",
        exclude=REVIEW_METADATA_FIELDS,
    )

    payload = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "case": record,
    }

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def calculate_case_fingerprint(
    case: GoldenTestCase,
) -> str:
    """Calculate the SHA-256 hash of reviewed content."""

    content = canonical_case_content(case)

    return hashlib.sha256(
        content
    ).hexdigest()


def calculate_collection_fingerprints(
    cases: list[GoldenTestCase],
) -> dict[str, str]:
    """Generate fingerprints indexed by unique case ID."""

    fingerprints = {}

    for case in cases:

        case_id = case.test_case_id

        if case_id in fingerprints:
            raise ValueError(
                f"Duplicate case ID: {case_id}"
            )

        fingerprints[case_id] = (
            calculate_case_fingerprint(case)
        )

    return fingerprints
