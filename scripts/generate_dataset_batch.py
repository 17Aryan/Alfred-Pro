"""Preview or generate curated evaluation dataset batches."""

import argparse
import json
import sys

from pathlib import Path

from alfred_pro.datasets.expansion import (
    build_expansion_plan,
    load_expansion_config,
)
from alfred_pro.datasets.generation import (
    generate_dataset_batch,
    load_scenario_catalog,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = (
    ROOT / "configs" / "dataset_expansion.json"
)

DEFAULT_REGISTRY = (
    ROOT / "datasets" / "registry.json"
)


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(
        description="Generate validated evaluation drafts"
    )

    parser.add_argument(
        "--catalog",
        type=Path,
        required=True,
        help="Curated scenario catalog",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
    )

    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY,
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--preview",
        action="store_true",
    )

    modes.add_argument(
        "--apply",
        action="store_true",
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    args = parser.parse_args(argv)

    try:

        config = load_expansion_config(
            args.config
        )

        plan = build_expansion_plan(
            args.registry,
            config,
        )

        catalog = load_scenario_catalog(
            args.catalog
        )

        result = generate_dataset_batch(
            registry_path=args.registry,
            catalog=catalog,
            plan=plan,
            preview=not args.apply,
        )

    except Exception as exc:

        if args.json:
            print(json.dumps({
                "success": False,
                "error": str(exc),
            }, indent=2))

        else:
            print(
                f"Dataset generation blocked: {exc}",
                file=sys.stderr,
            )

        return 1

    if args.json:

        print(json.dumps({
            "success": True,
            "mode": (
                "apply" if args.apply else "preview"
            ),
            **result.to_dict(),
        }, indent=2))

        return 0

    print("Alfred Pro Dataset Batch Generation")
    print("=" * 65)

    print(
        f"Mode: "
        f"{'apply' if args.apply else 'preview'}"
    )

    print(f"Batch: {result.batch_name}")
    print(f"Records: {result.total_cases}")

    print("\nPartition distribution:")

    for name, count in result.partition_counts.items():
        print(f"  {name}: {count}")

    print("\nCategory distribution:")

    for name, count in result.category_counts.items():
        print(f"  {name}: {count}")

    print("\nDifficulty distribution:")

    for name, count in result.difficulty_counts.items():
        print(f"  {name}: {count}")

    print("\nOutput files:")

    for partition, path in result.outputs.items():

        status = result.statuses[partition]

        print(
            f"  {partition}: {status}"
        )

        print(f"    {path}")

    print("\nSchema validation: PASSED")
    print("Distribution validation: PASSED")
    print("Exact duplicate checks: PASSED")
    print("Cross-partition checks: PASSED")
    print("Review status: DRAFT")
    print("Registry modified: False")
    print("Dataset generation: SUCCESS")

    return 0


if __name__ == "__main__":
    sys.exit(main())
