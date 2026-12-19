
"""Safely restore and verify the original golden draft."""

import json
from pathlib import Path

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.schema import ReviewStatus
from alfred_pro.datasets.integrity import validate_dataset_integrity


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "datasets" / "golden"
    / "batch_001_approved_v1.json"
)

TARGET = (
    ROOT / "datasets" / "golden"
    / "batch_001_draft.json"
)


def build_expected_records():
    """Reconstruct draft records from the approved release."""

    approved_cases = load_dataset(SOURCE)

    if len(approved_cases) != 10:
        raise RuntimeError(
            "Expected 10 approved source records."
        )

    records = []

    for case in approved_cases:
        record = case.model_dump(mode="json")

        record["review_status"] = ReviewStatus.DRAFT.value
        record["reviewer"] = None
        record["partition"] = "golden"

        records.append(record)

    return records


def validate_existing_target(expected_records):
    """Check an existing draft without modifying it."""

    try:
        existing_cases = load_dataset(TARGET)
    except Exception as exc:
        raise RuntimeError(
            f"Existing target cannot be validated: {TARGET}. "
            "Preserve or back up the file before recovery."
        ) from exc

    actual_records = [
        case.model_dump(mode="json")
        for case in existing_cases
    ]

    if actual_records != expected_records:
        raise RuntimeError(
            "Existing draft differs from the expected "
            "10-record golden dataset.\n"
            f"File: {TARGET}\n"
            "No files were overwritten.\n"
            "Inspect or rename the incorrect file first."
        )

    print("Existing golden draft found.")
    print("Dataset matches the expected records.")
    print("No changes required.")


def main():
    expected_records = build_expected_records()

    # Handle existing files safely.
    if TARGET.exists():
        validate_existing_target(expected_records)

    else:
        TARGET.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Exclusive creation prevents accidental overwrites.
        with TARGET.open("x", encoding="utf-8") as file:
            json.dump(
                expected_records,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print("Golden draft restored successfully.")

    # Final verification.
    restored = load_dataset(TARGET)

    report = validate_dataset_integrity(restored)

    if not report.is_valid:
        raise RuntimeError(
            f"Restored dataset integrity failed: "
            f"{report.issues}"
        )

    if len(restored) != len(expected_records):
        raise RuntimeError(
            "Restored dataset record count mismatch."
        )

    if any(
        case.partition.value != "golden"
        for case in restored
    ):
        raise RuntimeError(
            "Incorrect partition found in golden draft."
        )

    print(f"Verified records: {len(restored)}")
    print("Partition: golden")
    print("Review status: draft")
    print("Integrity validation: PASSED")
    print("Golden draft recovery: SUCCESS")


if __name__ == "__main__":
    main()
