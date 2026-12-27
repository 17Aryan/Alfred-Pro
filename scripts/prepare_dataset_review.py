"""Prepare and validate human dataset review artifacts."""

import argparse
import json
import sys

from pathlib import Path

from alfred_pro.datasets.leakage import (
    load_leakage_config,
)
from alfred_pro.datasets.embeddings import (
    OllamaEmbeddingProvider,
)
from alfred_pro.datasets.review_workflow import (
    execute_review_workflow,
)


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Prepare and validate dataset review artifacts"
        )
    )

    parser.add_argument(
        "--batch",
        required=True,
        help="Batch identifier, e.g. batch_003",
    )

    parser.add_argument(
        "--candidate",
        type=Path,
        action="append",
        required=True,
        help="Candidate draft dataset; repeat as needed",
    )

    parser.add_argument(
        "--reviewer",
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
            ROOT / "configs" / "leakage_detection.json"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT / "datasets"
            / "reviews" / "packages"
        ),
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

    modes.add_argument(
        "--validate",
        action="store_true",
    )

    parser.add_argument(
        "--semantic",
        action="store_true",
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    args = parser.parse_args(argv)

    mode = "preview"

    if args.apply:
        mode = "apply"

    elif args.validate:
        mode = "validate"

    try:

        config = load_leakage_config(
            args.config
        )

        if args.semantic:
            config = config.model_copy(
                update={
                    "semantic_enabled": True
                }
            )

        provider = None

        if config.semantic_enabled:

            provider = OllamaEmbeddingProvider(
                model=config.embedding_model,
                base_url=config.ollama_base_url,
                timeout=config.timeout_seconds,
            )

        result = execute_review_workflow(
            registry_path=args.registry,
            candidate_paths=args.candidate,
            output_root=args.output,
            batch_name=args.batch,
            reviewer=args.reviewer,
            config=config,
            mode=mode,
            provider=provider,
        )

    except Exception as exc:

        if args.json:
            print(json.dumps({
                "success": False,
                "error": str(exc),
            }, indent=2))

        else:
            print(
                f"Review workflow failed: {exc}",
                file=sys.stderr,
            )

        return 1

    if args.json:

        print(json.dumps({
            "success": True,
            **result.to_dict(),
        }, indent=2))

        return 0

    print("Alfred Pro Dataset Review Workflow")
    print("=" * 65)

    print(f"Batch: {result.batch_name}")
    print(f"Mode: {result.mode}")

    print(
        f"Candidate records: "
        f"{result.candidate_cases}"
    )

    print(
        f"Screening records: "
        f"{result.screening_cases}"
    )

    print(
        f"Compared pairs: "
        f"{result.compared_pairs}"
    )

    print(
        f"Semantic enabled: "
        f"{result.semantic_enabled}"
    )

    print(
        f"Total leakage findings: "
        f"{result.leakage_findings}"
    )

    print(
        f"Candidate leakage findings: "
        f"{result.candidate_leakage_findings}"
    )

    print(
        f"Cross-partition findings: "
        f"{result.cross_partition_findings}"
    )

    print("\nCase review decisions:")

    for name, count in sorted(
        result.review_counts.items()
    ):
        print(f"  {name}: {count}")

    print("\nLeakage adjudication decisions:")

    for name, count in sorted(
        result.adjudication_counts.items()
    ):
        print(f"  {name}: {count}")

    print("\nReview artifacts:")

    print(
        f"  Package: "
        f"{result.review_package_status}"
    )

    print(f"    {result.review_package_path}")

    print(
        f"  Adjudications: "
        f"{result.adjudication_status}"
    )

    print(f"    {result.adjudication_path}")

    print(
        f"\nHuman validation complete: "
        f"{result.human_validation_complete}"
    )

    print(
        f"Registry modified: "
        f"{result.registry_modified}"
    )

    print(
        f"Release authorized: "
        f"{result.release_authorized}"
    )

    print("\nREVIEW WORKFLOW: SUCCESS")

    return 0


if __name__ == "__main__":
    sys.exit(main())
