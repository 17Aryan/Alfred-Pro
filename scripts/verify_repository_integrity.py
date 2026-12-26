"""Verify Alfred Pro repository dataset integrity."""

import argparse
import json
import sys

from pathlib import Path

from alfred_pro.datasets.repository_integrity import (
    verify_repository_integrity,
)


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Alfred Pro repository integrity"
    )

    parser.add_argument(
        "--require-history",
        action="store_true",
        help="Require at least one verified registry backup",
    )

    args = parser.parse_args(argv)

    report = verify_repository_integrity(
        ROOT,
        require_history=args.require_history,
    )

    print(
        json.dumps(
            report.to_dict(),
            indent=2,
        )
    )

    if report.valid:
        print("\nREPOSITORY INTEGRITY: PASSED")
        return 0

    print("\nREPOSITORY INTEGRITY: FAILED")

    return 1


if __name__ == "__main__":
    sys.exit(main())
