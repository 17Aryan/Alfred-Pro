"""Preview or activate approved Alfred Pro releases."""

import argparse
import json
import sys
from pathlib import Path

from alfred_pro.datasets.activation import (
    activate_releases,
)
from alfred_pro.datasets.promotion import (
    PromotionSpec,
    DatasetPromotionError,
)
from alfred_pro.datasets.registry_store import (
    RegistryUpdateError,
)
from alfred_pro.datasets.release_guard import (
    ReleaseGuardError,
    block_legacy_publication,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "datasets" / "registry.json"


PROMOTIONS = [
    PromotionSpec(
        partition="golden",
        draft="golden/batch_002_draft.json",
        approved="golden/batch_002_approved_v1.json",
        manifest=(
            "golden/"
            "batch_002_approved_v1_manifest.json"
        ),
    ),
    PromotionSpec(
        partition="calibration",
        draft="calibration/batch_001_draft.json",
        approved=(
            "calibration/"
            "batch_001_approved_v1.json"
        ),
        manifest=(
            "calibration/"
            "batch_001_approved_v1_manifest.json"
        ),
    ),
    PromotionSpec(
        partition="holdout",
        draft="holdout/batch_001_draft.json",
        approved=(
            "holdout/"
            "batch_001_approved_v1.json"
        ),
        manifest=(
            "holdout/"
            "batch_001_approved_v1_manifest.json"
        ),
    ),
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Safely activate approved "
            "Alfred Pro dataset releases"
        )
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--preview",
        action="store_true",
        help="Preview changes without modifying registry",
    )

    modes.add_argument(
        "--apply",
        action="store_true",
        help="Apply validated registry promotion",
    )

    parser.add_argument(
        "--expected-sha256",
        default=None,
        help=(
            "Expected registry fingerprint "
            "from a previous preview"
        ),
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Return machine-readable JSON output",
    )

    args = parser.parse_args(argv)

    try:
        if args.apply:
            block_legacy_publication(
                "activate_approved_releases"
            )
        result = activate_releases(
            registry_path=REGISTRY,
            promotions=PROMOTIONS,
            apply=args.apply,
            expected_sha256=args.expected_sha256,
        )

    except (
        ReleaseGuardError,
        DatasetPromotionError,
        RegistryUpdateError,
        OSError,
        ValueError,
    ) as exc:

        if args.json:
            print(json.dumps({
                "success": False,
                "error": str(exc),
            }, indent=2))
        else:
            print(
                f"Activation blocked: {exc}",
                file=sys.stderr,
            )

        return 1

    if args.json:
        print(
            json.dumps(
                result.to_dict(),
                indent=2,
            )
        )

        return 0

    print("Alfred Pro Dataset Activation")
    print("-" * 40)

    print(f"Mode: {result.mode}")
    print(
        f"Changes required: "
        f"{result.changes_required}"
    )
    print(
        f"Registry modified: "
        f"{result.registry_modified}"
    )
    print(
        f"Releases promoted: "
        f"{result.promoted_releases}"
    )
    print(
        f"Active records after promotion: "
        f"{result.active_cases}"
    )

    print("\nPartition counts:")

    for partition, count in sorted(
        result.partition_counts.items()
    ):
        print(f"  {partition}: {count}")

    print(
        f"\nPrevious SHA256: "
        f"{result.previous_sha256}"
    )
    print(
        f"Current SHA256: "
        f"{result.current_sha256}"
    )

    print(
        f"Revision backup: "
        f"{result.backup_path or 'Not required'}"
    )

    if result.mode == "preview":
        print("\nActivation preview: SUCCESS")
        print("Registry remains unchanged.")

    elif result.registry_modified:
        print("\nDataset activation: SUCCESS")

    else:
        print("\nDataset activation: ALREADY APPLIED")

    return 0


if __name__ == "__main__":
    sys.exit(main())
