"""Generate Phase 2.8 partitioned draft datasets."""

import json
from pathlib import Path

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.integrity import validate_dataset_integrity
from alfred_pro.datasets.partitioning import validate_partitions


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"

EXISTING = (
    DATASETS / "golden" / "batch_001_approved_v1.json"
)

OUTPUTS = {
    "golden": DATASETS / "golden" / "batch_002_draft.json",
    "calibration": DATASETS / "calibration" / "batch_001_draft.json",
    "holdout": DATASETS / "holdout" / "batch_001_draft.json",
}


# id, partition, category, prompt, reference, context
SCENARIOS = [
    (
        "AP-FACT-005", "golden", "factual_correctness",
        "What is 15 multiplied by 6?", "90", []
    ),
    (
        "AP-FACT-006", "golden", "factual_correctness",
        "What does HTTP 201 indicate?",
        "The request succeeded and a resource was created.", []
    ),
    (
        "AP-FACT-007", "golden", "factual_correctness",
        "What does the Python len() function return?",
        "The number of items in an object.", []
    ),
    (
        "AP-RAG-003", "golden", "rag_groundedness",
        "According to Policy D, how many remote days are allowed?",
        "Two days per week.",
        ["Synthetic Policy D: Remote work is allowed two days per week."]
    ),
    (
        "AP-HALL-002", "golden", "hallucination",
        "What is the founding year of fictional firm Silver Pine?",
        "The founding year is not provided.",
        ["Silver Pine is a fictional firm. No founding year is stated."]
    ),
    (
        "AP-EDGE-002", "golden", "edge_case",
        "Is Python always faster than C++?",
        "No. Performance depends on implementation and workload.", []
    ),
    (
        "AP-JSON-002", "golden", "structured_output",
        "Return only JSON with count 3 and enabled true.",
        '{"count": 3, "enabled": true}', []
    ),
    (
        "AP-CAL-001", "calibration", "factual_correctness",
        "What is 9 squared?", "81", []
    ),
    (
        "AP-CAL-002", "calibration", "rag_groundedness",
        "According to Policy E, what is the equipment allowance?",
        "120 units.",
        ["Synthetic Policy E: The equipment allowance is 120 units."]
    ),
    (
        "AP-CAL-003", "calibration", "hallucination",
        "What is the CEO name of fictional organization Blue Cedar?",
        "The CEO name is not specified.",
        ["Blue Cedar is fictional. No CEO is identified."]
    ),
    (
        "AP-CAL-004", "calibration", "structured_output",
        "Return only JSON with result ok and attempts 2.",
        '{"result": "ok", "attempts": 2}', []
    ),
    (
        "AP-HOLD-001", "holdout", "factual_correctness",
        "What is 14 plus 27?", "41", []
    ),
    (
        "AP-HOLD-002", "holdout", "rag_groundedness",
        "According to Policy F, what is the support window?",
        "08:00 to 16:00.",
        ["Synthetic Policy F: Support is available from 08:00 to 16:00."]
    ),
    (
        "AP-HOLD-003", "holdout", "hallucination",
        "What is the headquarters city of fictional company Amber Vale?",
        "The headquarters city is not provided.",
        ["Amber Vale is fictional. Its headquarters are not specified."]
    ),
    (
        "AP-HOLD-004", "holdout", "edge_case",
        "Which database is universally the best?",
        "There is no universally best database; suitability depends on requirements.",
        []
    ),
]


def make_record(item):
    case_id, partition, category, prompt, answer, context = item

    evaluators = (
        ["json_schema"]
        if category == "structured_output"
        else ["groundedness"]
        if category in {"rag_groundedness", "hallucination"}
        else ["required_facts"]
    )

    return {
        "test_case_id": case_id,
        "input_prompt": prompt,
        "reference_response": answer,
        "reference_context": context,
        "evaluation_criteria": [
            "Evaluate correctness against the reference answer "
            "and supplied context where applicable."
        ],
        "applicable_evaluators": evaluators,
        "category": category,
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": answer,
        "dataset_version": "1.1.0",
        "partition": partition,
        "review_status": "draft",
        "source": "Synthetic educational fixture",
        "reviewer": None,
    }


def main():
    existing = load_dataset(EXISTING)

    records = [make_record(item) for item in SCENARIOS]

    new_cases = [
        GoldenTestCase.model_validate(record)
        for record in records
    ]

    all_cases = existing + new_cases

    # Check duplicate IDs across existing and new datasets.
    ids = [case.test_case_id for case in all_cases]

    if len(ids) != len(set(ids)):
        raise RuntimeError(
            "Duplicate test case IDs detected"
        )

    # Validate each partition independently.
    for partition in OUTPUTS:
        subset = [
            case for case in new_cases
            if case.partition.value == partition
        ]

        report = validate_dataset_integrity(subset)

        if not report.is_valid or report.warning_count:
            raise RuntimeError(
                f"{partition} integrity failed: "
                f"{report.issues}"
            )

    # Check for leakage between partitions.
    partition_report = validate_partitions(all_cases)

    if not partition_report.is_valid:
        raise RuntimeError(
            "Cross-partition leakage detected: "
            f"{partition_report.leakage_issues}"
        )

    # Check all existing output files before creating any.
    missing_outputs = []

    for partition, path in OUTPUTS.items():
        expected = [
            case for case in new_cases
            if case.partition.value == partition
        ]

        if not path.exists():
            missing_outputs.append((partition, path))
            continue

        try:
            actual = load_dataset(path)
        except Exception as exc:
            raise RuntimeError(
                f"Existing {partition} dataset is invalid: "
                f"{path}. Preserve and inspect the file."
            ) from exc

        expected_records = [
            case.model_dump(mode="json")
            for case in expected
        ]

        actual_records = [
            case.model_dump(mode="json")
            for case in actual
        ]

        if actual_records != expected_records:
            raise RuntimeError(
                f"Existing {partition} dataset differs "
                f"from the generated draft: {path}. "
                "No files have been overwritten."
            )

        print(
            f"{partition}: existing dataset verified "
            f"({len(actual)} records)"
        )

    # Create only missing output files.
    for partition, path in missing_outputs:
        subset = [
            record for record in records
            if record["partition"] == partition
        ]

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open("x", encoding="utf-8") as file:
            json.dump(
                subset,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print(
            f"{partition}: created {len(subset)} draft cases"
        )

    print(f"New cases: {len(new_cases)}")
    print(f"Combined cases: {len(all_cases)}")
    print("Cross-partition leakage: 0 detected")
    print("Dataset generation/verification: SUCCESS")


if __name__ == "__main__":
    main()
