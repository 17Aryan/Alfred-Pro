"""Generate Alfred Pro dataset expansion plans."""

import argparse
import json
import sys
from pathlib import Path

from alfred_pro.datasets.expansion import (
    build_expansion_plan,
    load_expansion_config,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = (
    ROOT / "configs" / "dataset_expansion.json"
)

DEFAULT_REGISTRY = (
    ROOT / "datasets" / "registry.json"
)


def print_coverage(title, coverage):
    print(f"\n{title}")
    print("-" * 65)

    print(
        f"{'Name':<24}"
        f"{'Current':>10}"
        f"{'Target':>10}"
        f"{'Remaining':>12}"
        f"{'Surplus':>9}"
    )

    for name, gap in coverage.items():

        print(
            f"{name:<24}"
            f"{gap.current:>10}"
            f"{gap.target:>10}"
            f"{gap.remaining:>12}"
            f"{gap.surplus:>9}"
        )


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(
        description="Plan evaluation dataset expansion"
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

    parser.add_argument(
        "--json",
        action="store_true",
        help="Return machine-readable expansion plan",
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

    except Exception as exc:

        if args.json:
            print(json.dumps({
                "success": False,
                "error": str(exc),
            }, indent=2))

        else:
            print(
                f"Expansion planning blocked: {exc}",
                file=sys.stderr,
            )

        return 1

    if args.json:
        print(json.dumps(
            plan.to_dict(),
            indent=2,
        ))

        return 0

    print("Alfred Pro Dataset Expansion Plan")
    print("=" * 65)

    print(f"Target records: {plan.target_total}")
    print(f"Active approved: {plan.current_active}")
    print(f"Staged drafts: {plan.staged_drafts}")
    print(f"Projected records: {plan.projected_total}")

    print(
        f"Remaining to approve: "
        f"{plan.remaining_to_approve}"
    )

    print(
        f"Remaining to generate: "
        f"{plan.remaining_to_generate}"
    )

    print_coverage(
        "Partition Coverage",
        plan.partition_coverage,
    )

    print_coverage(
        "Category Coverage",
        plan.category_coverage,
    )

    print_coverage(
        "Difficulty Coverage",
        plan.difficulty_coverage,
    )

    print(
        f"\nRecommended batch size: "
        f"{plan.next_batch_size}"
    )

    print("\nNext batch partition allocation:")

    for name, count in (
        plan.next_batch_partitions.items()
    ):
        print(f"  {name}: {count}")

    print("\nNext batch category allocation:")

    for name, count in (
        plan.next_batch_categories.items()
    ):
        print(f"  {name}: {count}")

    print("\nNext batch difficulty allocation:")

    for name, count in (
        plan.next_batch_difficulties.items()
    ):
        print(f"  {name}: {count}")

    if plan.warnings:
        print("\nWarnings:")

        for warning in plan.warnings:
            print(f"  - {warning}")

    print("\nDataset expansion planning: SUCCESS")

    return 0


if __name__ == "__main__":
    sys.exit(main())
