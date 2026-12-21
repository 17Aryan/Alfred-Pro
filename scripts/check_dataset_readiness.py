
"""Run Alfred Pro dataset release-readiness checks."""

import argparse
import json
import sys
from pathlib import Path

from alfred_pro.datasets.readiness import (
    check_release_readiness,
)


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Validate Alfred Pro dataset releases"
    )

    parser.add_argument(
        "--profile",
        choices=["mvp", "phase2_full"],
        default="mvp",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    registry = ROOT / "datasets" / "registry.json"

    report = check_release_readiness(
        registry,
        profile=args.profile,
    )

    result = report.to_dict()

    print(json.dumps(result, indent=2))

    if args.output:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        args.output.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )

    if report.ready:
        print("DATASET RELEASE: READY")
        return 0

    print("DATASET RELEASE: BLOCKED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
