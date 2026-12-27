"""Validate strict dataset approval requirements."""

import argparse
import json
import sys

from pathlib import Path

from alfred_pro.datasets.approval_gate import (
    validate_dataset_approval,
)
from alfred_pro.datasets.leakage import (
    load_leakage_config,
)
from alfred_pro.datasets.embeddings import (
    OllamaEmbeddingProvider,
)


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(
        description="Validate strict dataset approval"
    )

    parser.add_argument(
        "--batch",
        required=True,
    )

    parser.add_argument(
        "--candidate",
        type=Path,
        action="append",
        required=True,
    )

    parser.add_argument(
        "--reviewer",
        required=True,
    )

    parser.add_argument(
        "--review-package",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--adjudications",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--registry",
        type=Path,
        default=(
            ROOT / "datasets" / "registry.json"
        ),
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=(
            ROOT / "configs"
            / "leakage_detection.json"
        ),
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    args = parser.parse_args(argv)

    try:

        config = load_leakage_config(
            args.config
        )

        # Semantic screening is mandatory.
        config = config.model_copy(
            update={"semantic_enabled": True}
        )

        provider = OllamaEmbeddingProvider(
            model=config.embedding_model,
            base_url=config.ollama_base_url,
            timeout=config.timeout_seconds,
        )

        result = validate_dataset_approval(
            registry_path=args.registry,
            candidate_paths=args.candidate,
            review_package_path=args.review_package,
            adjudication_path=args.adjudications,
            batch_name=args.batch,
            reviewer=args.reviewer,
            config=config,
            provider=provider,
        )

    except Exception as exc:

        if args.json:
            print(json.dumps({
                "success": False,
                "approval_validated": False,
                "error": str(exc),
            }, indent=2))

        else:
            print(
                f"APPROVAL GATE: BLOCKED\n{exc}",
                file=sys.stderr,
            )

        return 1

    if args.json:

        summary = result.to_dict()

        # Avoid exposing full evaluation content
        # through ordinary execution logs.
        summary.pop("approved_cases")

        print(json.dumps({
            "success": True,
            "approval_validated": True,
            **summary,
        }, indent=2))

        return 0

    print("Alfred Pro Strict Approval Gate")
    print("=" * 65)

    print(f"Batch: {result.batch_name}")

    print(
        f"Validated approvals: "
        f"{result.candidate_count}"
    )

    print(
        f"Screening records: "
        f"{result.screening_count}"
    )

    print(
        f"Compared pairs: "
        f"{result.compared_pairs}"
    )

    print(
        f"Resolved leakage findings: "
        f"{result.leakage_findings}"
    )

    print("Semantic screening: PASSED")
    print("Content-bound review: PASSED")
    print("Leakage adjudication: PASSED")
    print("Source consistency: PASSED")

    print("Registry modified: False")
    print("Artifacts published: False")

    print("\nAPPROVAL GATE: PASSED")

    return 0


if __name__ == "__main__":
    sys.exit(main())
