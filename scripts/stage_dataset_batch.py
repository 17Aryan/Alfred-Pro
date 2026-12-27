"""Preview and publish controlled dataset draft staging."""

import argparse
import json
import sys

from pathlib import Path

from alfred_pro.datasets.expansion import (
    load_expansion_config,
)

from alfred_pro.datasets.draft_staging import (
    prepare_draft_staging,
    validate_staging_allocation,
    staging_proposal_fingerprint,
    apply_draft_staging,
)


ROOT = Path(__file__).resolve().parents[1]


def build_parser():

    parser = argparse.ArgumentParser(
        description="Stage validated evaluation drafts"
    )

    parser.add_argument(
        "--candidate",
        type=Path,
        action="append",
        required=True,
    )

    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT / "datasets" / "registry.json",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=(
            ROOT / "configs" / "dataset_expansion.json"
        ),
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--preview",
        action="store_true",
    )

    mode.add_argument(
        "--apply",
        action="store_true",
    )

    parser.add_argument(
        "--expected-sha256",
    )

    parser.add_argument(
        "--expected-proposal-sha256",
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    return parser


def execute(args):

    config = load_expansion_config(args.config)

    proposal = prepare_draft_staging(
        args.registry,
        args.candidate,
        target_total=config.target_total_cases,
        max_batch_size=config.max_batch_size,
    )

    allocation = validate_staging_allocation(
        proposal,
        args.config,
    )

    fingerprint = staging_proposal_fingerprint(
        proposal,
        args.config,
    )

    if args.apply:

        if not (
            args.expected_sha256
            and args.expected_proposal_sha256
        ):

            raise ValueError(
                "Apply requires both preview checksums"
            )

        return apply_draft_staging(
            proposal,
            args.config,
            expected_registry_sha256=(
                args.expected_sha256
            ),
            expected_proposal_sha256=(
                args.expected_proposal_sha256
            ),
        )

    return {
        "status": "preview",
        "changes_required": proposal.changed,
        "registry_modified": False,
        "registry_sha256": proposal.expected_sha256,
        "proposal_sha256": fingerprint,
        "active_cases": proposal.active_cases,
        "staged_cases": proposal.staged_cases,
        "projected_cases": proposal.projected_cases,
        "partition_counts": proposal.partition_counts,
        "allocation": allocation,
        "release_authorized": False,
    }


def main(argv=None):

    args = build_parser().parse_args(argv)

    try:

        result = execute(args)

        print(json.dumps({
            "success": True,
            **result,
        }, indent=2, ensure_ascii=False))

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
