"""Inspect evaluation case fingerprints without modifying files."""

import argparse
import json
import sys
from pathlib import Path

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.fingerprint import (
    FINGERPRINT_VERSION,
    calculate_collection_fingerprints,
)


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(
        description="Inspect dataset case fingerprints"
    )

    parser.add_argument(
        "dataset",
        type=Path,
        help="Path to a dataset JSON or JSONL file",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Return machine-readable output",
    )

    args = parser.parse_args(argv)

    try:
        cases = load_dataset(args.dataset)

        if not cases:
            raise ValueError("Dataset is empty")

        fingerprints = (
            calculate_collection_fingerprints(cases)
        )

    except Exception as exc:

        if args.json:
            print(json.dumps({
                "success": False,
                "error": str(exc),
            }, indent=2))

        else:
            print(
                f"Fingerprint inspection failed: {exc}",
                file=sys.stderr,
            )

        return 1

    result = {
        "success": True,
        "dataset": str(args.dataset),
        "fingerprint_version": FINGERPRINT_VERSION,
        "record_count": len(cases),
        "fingerprints": fingerprints,
    }

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print("Alfred Pro Case Fingerprints")
    print("-" * 65)

    print(f"Dataset: {args.dataset}")
    print(f"Records: {len(cases)}")
    print(f"Fingerprint version: {FINGERPRINT_VERSION}")

    for case_id, digest in fingerprints.items():
        print(f"\n{case_id}")
        print(f"  SHA256: {digest}")

    print("\nFingerprint inspection: SUCCESS")

    return 0


if __name__ == "__main__":
    sys.exit(main())
