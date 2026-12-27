"""Execute protected screening across all registered datasets."""

import argparse
import json
import sys

from pathlib import Path

from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.leakage import load_leakage_config
from alfred_pro.datasets.embeddings import OllamaEmbeddingProvider
from alfred_pro.datasets.screening_provenance import (
    execute_protected_screening,
)
from alfred_pro.datasets.review_transaction import (
    atomic_write_bytes,
)
from dataclasses import asdict, is_dataclass

ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser(
        description="Protected full-collection leakage screening"
    )

    parser.add_argument(
        "--lexical-only",
        action="store_true",
    )

    args = parser.parse_args()

    registry = ROOT / "datasets" / "registry.json"

    config_path = (
        ROOT / "configs" / "leakage_detection.json"
    )

    try:

        active_paths = {
            Path(path).resolve()
            for path in registered_paths(
                registry,
                include_drafts=False,
            )
        }

        all_paths = {
            Path(path).resolve()
            for path in registered_paths(
                registry,
                include_drafts=True,
            )
        }

        sources = all_paths | {registry, config_path}

        snapshot = {
            path: path.read_bytes()
            for path in sources
        }

        active_cases = [
            case
            for path in sorted(active_paths)
            for case in load_dataset(path)
        ]

        cases = [
            case
            for path in sorted(all_paths)
            for case in load_dataset(path)
        ]

        if not cases:
            raise ValueError("No registered cases found")

        ids = {
            case.test_case_id
            for case in cases
        }

        if len(ids) != len(cases):
            raise ValueError("Duplicate case IDs detected")

        config = load_leakage_config(
            config_path
        ).model_copy(
            update={
                "semantic_enabled": not args.lexical_only,
                "compare_within_partition": True,
            }
        )

        provider = None

        if config.semantic_enabled:

            provider = OllamaEmbeddingProvider(
                model=config.embedding_model,
                base_url=config.ollama_base_url,
                timeout=config.timeout_seconds,
            )

        expected_pairs = (
            len(cases) * (len(cases) - 1) // 2
        )

        print("Active records:", len(active_cases))
        print("Registered records:", len(cases))
        print("Expected comparisons:", expected_pairs)
        print("Semantic enabled:", config.semantic_enabled)
        print("Executing protected screening...")

        report = execute_protected_screening(
            cases,
            config,
            provider=provider,
        )

        if report.total_cases != len(cases):
            raise ValueError("Incomplete screening coverage")

        if report.compared_pairs != expected_pairs:
            raise ValueError("Incomplete pairwise coverage")

        if report.semantic_enabled != config.semantic_enabled:
            raise ValueError("Screening mode mismatch")

        if not report.provenance:
            raise ValueError("Missing screening provenance")

        for path, original in snapshot.items():

            if path.read_bytes() != original:

                raise ValueError(
                    f"Screening source changed: {path}"
                )

        if is_dataclass(report):
            payload = asdict(report)

        elif callable(getattr(report, "model_dump", None)):
            payload = report.model_dump(mode="json")

        elif callable(getattr(report, "to_dict", None)):
            payload = report.to_dict()

        else:
            raise TypeError(
                "Unsupported leakage report serialization: "
                f"{type(report).__name__}"
            )

        filename = (
            "full_semantic_leakage.json"
            if config.semantic_enabled
            else "full_lexical_leakage.json"
        )

        output = ROOT / "reports" / filename

        atomic_write_bytes(
            output,
            (
                json.dumps(
                    payload,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            ).encode("utf-8"),
        )

        findings = payload["findings"]

        cross = sum(
            bool(item["cross_partition"])
            for item in findings
        )

        print("\nSCREENING EXECUTION: PASSED")
        print("Cases:", report.total_cases)
        print("Pairs:", report.compared_pairs)
        print("Findings:", len(findings))
        print("Cross partition:", cross)
        print("Within partition:", len(findings) - cross)
        print("Provenance:", payload["provenance"])
        print("Report:", output)
        print("Release authorized: False")

        return 0

    except Exception as exc:

        print(
            f"Screening execution failed: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
