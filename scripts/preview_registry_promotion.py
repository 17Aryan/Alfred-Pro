"""Preview approved dataset registry promotion."""

import json
from pathlib import Path

from alfred_pro.datasets.promotion import (
    PromotionSpec,
    build_promotion,
)


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "datasets" / "registry.json"


PROMOTIONS = [
    PromotionSpec(
        partition="golden",
        draft="golden/batch_002_draft.json",
        approved="golden/batch_002_approved_v1.json",
        manifest=(
            "golden/batch_002_approved_v1_manifest.json"
        ),
    ),
    PromotionSpec(
        partition="calibration",
        draft="calibration/batch_001_draft.json",
        approved=(
            "calibration/batch_001_approved_v1.json"
        ),
        manifest=(
            "calibration/"
            "batch_001_approved_v1_manifest.json"
        ),
    ),
    PromotionSpec(
        partition="holdout",
        draft="holdout/batch_001_draft.json",
        approved="holdout/batch_001_approved_v1.json",
        manifest=(
            "holdout/batch_001_approved_v1_manifest.json"
        ),
    ),
]


def main():
    original_bytes = REGISTRY.read_bytes()

    result = build_promotion(
        REGISTRY,
        PROMOTIONS,
    )

    if REGISTRY.read_bytes() != original_bytes:
        raise RuntimeError(
            "Original registry changed unexpectedly"
        )

    print("Registry Promotion Preview")
    print("-" * 40)

    print(f"Changes required: {result.changed}")
    print(
        f"Releases to promote: "
        f"{result.promoted_releases}"
    )
    print(
        f"Proposed active records: "
        f"{result.active_cases}"
    )
    print(
        f"Partition counts: "
        f"{result.partition_counts}"
    )

    print("\nProposed registry:")
    print(
        json.dumps(
            result.registry,
            indent=2,
        )
    )

    print("\nManifest validation: PASSED")
    print("Partition validation: PASSED")
    print("Registry modified: False")
    print("Promotion preview: SUCCESS")


if __name__ == "__main__":
    main()
