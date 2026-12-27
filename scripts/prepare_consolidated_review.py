"""Prepare consolidated human review for registered drafts."""

import argparse
import json
import sys

from dataclasses import asdict, is_dataclass
from pathlib import Path

from alfred_pro.datasets.registry import registered_paths
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.leakage import load_leakage_config
from alfred_pro.datasets.embeddings import OllamaEmbeddingProvider

from alfred_pro.datasets.review_workflow import (
    execute_review_workflow,
)

from alfred_pro.datasets.human_review import (
    load_human_review_context,
    export_human_review,
)

from alfred_pro.datasets.release_guard import (
    require_repository_integrity,
)


ROOT = Path(__file__).resolve().parents[1]


def serialize_result(result):
    """Reuse supported serialization contracts."""

    if callable(getattr(result, "to_dict", None)):
        return result.to_dict()

    if callable(getattr(result, "model_dump", None)):
        return result.model_dump(mode="json")

    if is_dataclass(result):
        return asdict(result)

    if isinstance(result, dict):
        return result

    raise TypeError(
        f"Unsupported result type: {type(result).__name__}"
    )


def build_parser():

    parser = argparse.ArgumentParser(
        description="Prepare consolidated dataset human review"
    )

    parser.add_argument(
        "--batch",
        default="batch_expansion_001",
    )

    parser.add_argument(
        "--reviewer",
        required=True,
    )

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--preview",
        action="store_true",
    )

    mode.add_argument(
        "--apply",
        action="store_true",
    )

    mode.add_argument(
        "--export",
        action="store_true",
    )

    return parser


def execute(args):

    if (
        not args.batch.startswith("batch_")
        or not args.batch.replace("_", "").isalnum()
    ):
        raise ValueError("Invalid batch name")

    if not args.reviewer.strip():
        raise ValueError("Reviewer cannot be empty")

    registry = ROOT / "datasets" / "registry.json"

    require_repository_integrity(registry)

    active = {
        Path(path).resolve()
        for path in registered_paths(
            registry,
            include_drafts=False,
        )
    }

    selected = {
        Path(path).resolve()
        for path in registered_paths(
            registry,
            include_drafts=True,
        )
    }

    candidates = sorted(selected - active)

    if not candidates:
        raise ValueError("No registered drafts found")

    candidate_cases = [
        case
        for path in candidates
        for case in load_dataset(path)
    ]

    all_cases = [
        case
        for path in sorted(selected)
        for case in load_dataset(path)
    ]

    if len({
        case.test_case_id for case in all_cases
    }) != len(all_cases):

        raise ValueError("Duplicate case IDs detected")

    if any(
        case.review_status.value != "draft"
        for case in candidate_cases
    ):
        raise ValueError(
            "Candidate collection contains non-draft records"
        )

    config_path = (
        ROOT / "configs" / "leakage_detection.json"
    )

    config = load_leakage_config(
        config_path
    ).model_copy(
        update={
            "semantic_enabled": True,
            "compare_within_partition": True,
        }
    )

    provider = OllamaEmbeddingProvider(
        model=config.embedding_model,
        base_url=config.ollama_base_url,
        timeout=config.timeout_seconds,
    )

    output = (
        ROOT / "reports"
        / "human_validation"
        / args.batch
    )

    artifacts = output / "artifacts"

    package_path = (
        artifacts
        / f"{args.batch}_review_package.json"
    )

    adjudication_path = (
        artifacts
        / f"{args.batch}_adjudications.json"
    )

    sources = selected | {registry, config_path}

    snapshot = {
        path: path.read_bytes()
        for path in sources
    }

    expected_pairs = (
        len(all_cases) * (len(all_cases) - 1) // 2
    )

    if args.export:

        context = load_human_review_context(
            registry_path=registry,
            candidate_paths=candidates,
            package_path=package_path,
            adjudication_path=adjudication_path,
            config=config,
            provider=provider,
        )

        if context.package.reviews.reviewer != args.reviewer:
            raise ValueError("Reviewer identity mismatch")

        if len(context.candidate_cases) != len(candidate_cases):
            raise ValueError("Candidate coverage mismatch")

        if context.report.total_cases != len(all_cases):
            raise ValueError("Screening coverage mismatch")

        if context.report.compared_pairs != expected_pairs:
            raise ValueError("Pairwise coverage mismatch")

        result = export_human_review(
            context,
            output / "exports",
        )

    else:

        result = execute_review_workflow(
            registry_path=registry,
            candidate_paths=candidates,
            output_root=artifacts,
            batch_name=args.batch,
            reviewer=args.reviewer,
            config=config,
            provider=provider,
            mode="preview" if args.preview else "apply",
        )

        if result.candidate_cases != len(candidate_cases):
            raise ValueError("Candidate coverage mismatch")

        if result.screening_cases != len(all_cases):
            raise ValueError("Screening coverage mismatch")

        if result.compared_pairs != expected_pairs:
            raise ValueError("Pairwise coverage mismatch")

        if not result.semantic_enabled:
            raise ValueError("Semantic screening required")

    for path, original in snapshot.items():

        if path.read_bytes() != original:
            raise ValueError(
                f"Review source changed: {path}"
            )

    payload = serialize_result(result)

    return {
        "success": True,
        "batch": args.batch,
        "candidate_files": len(candidates),
        "candidate_records": len(candidate_cases),
        "screening_records": len(all_cases),
        "expected_pairs": expected_pairs,
        "result": payload,
        "registry_modified": False,
        "release_authorized": False,
    }


def main():

    args = build_parser().parse_args()

    try:

        result = execute(args)

        print(json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ))

        return 0

    except Exception as exc:

        print(json.dumps({
            "success": False,
            "error": str(exc),
            "release_authorized": False,
        }, indent=2), file=sys.stderr)

        return 1


if __name__ == "__main__":

    sys.exit(main())
