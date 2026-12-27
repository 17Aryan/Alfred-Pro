"""Inspect the current leakage screening provenance."""

import argparse
import json
import sys

from pathlib import Path

from alfred_pro.datasets.leakage import (
    load_leakage_config,
)

from alfred_pro.datasets.screening_provenance import (
    capture_screening_provenance,
)


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(
        description="Inspect screening provenance"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=(
            ROOT / "configs" / "leakage_detection.json"
        ),
    )

    parser.add_argument(
        "--semantic",
        action="store_true",
    )

    args = parser.parse_args(argv)

    try:

        config = load_leakage_config(
            args.config
        )

        if args.semantic:

            config = config.model_copy(
                update={"semantic_enabled": True}
            )

        provenance = capture_screening_provenance(
            config
        )

        print(json.dumps({
            "success": True,
            **provenance.model_dump(mode="json"),
            "provenance_sha256": (
                provenance.fingerprint()
            ),
        }, indent=2))

        return 0

    except Exception as exc:

        print(json.dumps({
            "success": False,
            "error": str(exc),
        }, indent=2))

        return 1


if __name__ == "__main__":
    sys.exit(main())
