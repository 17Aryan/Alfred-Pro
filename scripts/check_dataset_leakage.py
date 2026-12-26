"""Inspect registered and candidate datasets for leakage."""

import argparse
import json
import sys

from pathlib import Path

from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.leakage import (
    load_leakage_config,
    detect_dataset_leakage,
)
from alfred_pro.datasets.embeddings import (
    OllamaEmbeddingProvider,
)


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(
        description="Inspect evaluation dataset leakage"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=(
            ROOT / "configs" / "leakage_detection.json"
        ),
    )

    parser.add_argument(
        "--registry",
        type=Path,
        default=(
            ROOT / "datasets" / "registry.json"
        ),
    )

    parser.add_argument(
        "--candidate",
        type=Path,
        action="append",
        default=[],
        help="Additional draft dataset to inspect",
    )

    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Enable live semantic embedding analysis",
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    args = parser.parse_args(argv)

    try:
        config = load_leakage_config(args.config)

        if args.semantic:
            config = config.model_copy(
                update={"semantic_enabled": True}
            )

        paths = {
            Path(path).resolve()
            for path in registered_paths(
                args.registry,
                include_drafts=True,
            )
        }

        paths.update(
            path.resolve()
            for path in args.candidate
        )

        cases = [
            case
            for path in sorted(paths)
            for case in load_dataset(path)
        ]

        if not cases:
            raise ValueError(
                "No dataset records available"
            )

        provider = None

        if config.semantic_enabled:

            provider = OllamaEmbeddingProvider(
                model=config.embedding_model,
                base_url=config.ollama_base_url,
                timeout=config.timeout_seconds,
            )

        report = detect_dataset_leakage(
            cases,
            config,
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
                f"Leakage inspection failed: {exc}",
                file=sys.stderr,
            )

        return 1

    if args.json:

        print(json.dumps({
            "success": True,
            **report.to_dict(),
        }, indent=2))

    else:

        print("Alfred Pro Dataset Leakage Report")
        print("=" * 65)

        print(f"Total cases: {report.total_cases}")
        print(f"Compared pairs: {report.compared_pairs}")

        print(
            f"Semantic enabled: "
            f"{report.semantic_enabled}"
        )

        print(
            f"Potential findings: "
            f"{len(report.findings)}"
        )

        print(
            f"Cross-partition findings: "
            f"{report.cross_partition_findings}"
        )

        for finding in report.findings:

            print(
                f"\n{finding.first_case_id} "
                f"<-> {finding.second_case_id}"
            )

            print(
                f"  Partitions: "
                f"{finding.first_partition} / "
                f"{finding.second_partition}"
            )

            print(
                f"  Methods: "
                f"{', '.join(finding.detection_methods)}"
            )

            print(
                f"  Lexical: "
                f"{finding.lexical_score:.4f}"
            )

            print(
                f"  Semantic: "
                f"{finding.semantic_score}"
            )

            print(f"  Severity: {finding.severity}")

        if report.review_required:
            print(
                "\nLEAKAGE SCREENING: REVIEW REQUIRED"
            )

        else:
            print(
                "\nLEAKAGE SCREENING: NO FINDINGS"
            )

    return 2 if report.review_required else 0


if __name__ == "__main__":
    sys.exit(main())
