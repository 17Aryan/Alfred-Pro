"""Create or verify an explicit Alfred Pro dataset registry."""

from pathlib import Path

from alfred_pro.datasets.registry import (
    DatasetRegistry,
    create_registry_if_missing,
    verify_registry,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "datasets" / "registry.json"

INITIAL = {
    "schema_version": "1.0.0",
    "active": {
        "golden": [{
            "path": "golden/batch_001_approved_v1.json",
            "manifest": "golden/batch_001_approved_v1_manifest.json",
            "version": "1.0.0",
        }],
        "calibration": [],
        "holdout": [],
    },
    "drafts": {
        "golden": ["golden/batch_002_draft.json"],
        "calibration": ["calibration/batch_001_draft.json"],
        "holdout": ["holdout/batch_001_draft.json"],
    },
    "archived": [
        "golden/batch_001_draft.json",
        "golden/sample_v1.json",
    ],
}


def main() -> None:
    if REGISTRY.exists():
        print("Registry already exists. Verifying without overwriting...")
        report = verify_registry(REGISTRY)
    else:
        registry = DatasetRegistry.model_validate(INITIAL)
        created = create_registry_if_missing(REGISTRY, registry)
        print("Registry created." if created else "Existing registry verified.")
        report = verify_registry(REGISTRY)

    print(f"Active approved cases: {report.total_active}")
    print(f"Staged draft cases: {report.total_drafts}")
    print(f"Active by partition: {report.active_counts}")
    print(f"Drafts by partition: {report.draft_counts}")
    print("Dataset registry validation: SUCCESS")


if __name__ == "__main__":
    main()
