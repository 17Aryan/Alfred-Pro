"""Unified CLI for Alfred Pro human review operations."""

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
from alfred_pro.datasets.human_review import (
    load_human_review_context,
    export_human_review,
    preview_human_review_import,
    apply_human_review_import,
    build_review_summary,
    build_validation_guide,
    verify_source_snapshot,
)
from alfred_pro.datasets.review_transaction import (
    recover_review_transaction,
    require_no_pending_transaction,
    atomic_write_bytes,
    json_bytes,
)


ROOT = Path(__file__).resolve().parents[1]


def build_parser():

    parser = argparse.ArgumentParser(
        description="Alfred Pro human review management"
    )

    commands = parser.add_subparsers(
        dest="operation",
        required=True,
    )

    for operation in (
        "export",
        "preview-import",
        "import",
        "status",
        "guide",
    ):

        command = commands.add_parser(operation)

        command.add_argument(
            "--candidate",
            type=Path,
            action="append",
            required=True,
        )

        command.add_argument(
            "--review-package",
            type=Path,
            required=True,
        )

        command.add_argument(
            "--adjudications",
            type=Path,
            required=True,
        )

        command.add_argument(
            "--registry",
            type=Path,
            default=ROOT / "datasets" / "registry.json",
        )

        command.add_argument(
            "--config",
            type=Path,
            default=(
                ROOT / "configs"
                / "leakage_detection.json"
            ),
        )

        command.add_argument(
            "--output",
            type=Path,
            required=operation in {"export", "guide"},
        )

        if operation in {"preview-import", "import"}:

            command.add_argument(
                "--dataset-csv",
                type=Path,
                required=True,
            )

            command.add_argument(
                "--leakage-csv",
                type=Path,
                required=True,
            )

        if operation == "import":

            command.add_argument(
                "--apply",
                action="store_true",
                required=True,
                help="Explicitly persist validated decisions",
            )

    recover = commands.add_parser("recover")

    recover.add_argument(
        "--review-root",
        type=Path,
        required=True,
    )

    return parser


def execute(args):

    if args.operation == "recover":

        transaction_id = recover_review_transaction(
            args.review_root
        )

        return {
            "status": (
                "recovered"
                if transaction_id
                else "nothing_to_recover"
            ),
            "transaction_id": transaction_id,
            "release_authorized": False,
        }

    config = load_leakage_config(
        args.config
    ).model_copy(
        update={"semantic_enabled": True}
    )

    provider = OllamaEmbeddingProvider(
        model=config.embedding_model,
        base_url=config.ollama_base_url,
        timeout=config.timeout_seconds,
    )

    context = load_human_review_context(
        registry_path=args.registry,
        candidate_paths=args.candidate,
        package_path=args.review_package,
        adjudication_path=args.adjudications,
        config=config,
        provider=provider,
    )

    if args.operation == "export":

        return export_human_review(
            context,
            args.output,
        )

    if args.operation == "preview-import":

        return preview_human_review_import(
            context,
            args.dataset_csv,
            args.leakage_csv,
        )

    if args.operation == "import":

        return apply_human_review_import(
            context,
            args.dataset_csv,
            args.leakage_csv,
        )

    summary = build_review_summary(
        context.package,
        context.adjudications,
        context.comments,
    )

    verify_source_snapshot(context)

    require_no_pending_transaction(
        context.package_path.parent
    )

    if args.operation == "guide":

        path = (
            args.output.resolve()
            / "human_validation_guide.md"
        )

        atomic_write_bytes(
            path,
            build_validation_guide(summary).encode("utf-8"),
        )

        return {
            "status": "generated",
            "guide_path": str(path),
            "release_authorized": False,
        }

    if args.operation == "status":

        if args.output:

            atomic_write_bytes(
                args.output.resolve()
                / "human_validation_summary.json",
                json_bytes(summary),
            )

        return summary

    raise ValueError("Unsupported review operation")


def main(argv=None):

    parser = build_parser()

    args = parser.parse_args(argv)

    try:

        result = execute(args)

        print(json.dumps({
            "success": True,
            "operation": args.operation,
            **result,
        }, indent=2, ensure_ascii=False))

        return 0

    except Exception as exc:

        print(json.dumps({
            "success": False,
            "operation": args.operation,
            "error": str(exc),
            "release_authorized": False,
        }, indent=2), file=sys.stderr)

        return 1


if __name__ == "__main__":

    sys.exit(main())
