"""Tests for human review management and reporting."""

import importlib.util
import json

from pathlib import Path
from types import SimpleNamespace

import pytest

from alfred_pro.datasets import human_review as review


def make_package(decisions):

    return SimpleNamespace(
        batch_name="batch_test",
        package_sha256="a" * 64,
        reviews=SimpleNamespace(
            reviewer="Synthetic Reviewer",
            decisions=[
                SimpleNamespace(
                    test_case_id=f"AP-TEST-{index:03}",
                    decision=decision,
                )
                for index, decision in enumerate(
                    decisions, start=1
                )
            ],
        ),
    )


def make_adjudications(decisions):

    return SimpleNamespace(
        screening_sha256="b" * 64,
        decisions=[
            SimpleNamespace(
                finding_id=f"finding_{index}",
                decision=decision,
                rationale=rationale,
            )
            for index, (decision, rationale)
            in enumerate(decisions, start=1)
        ],
    )


def make_summary(
    decisions=None,
    findings=None,
    comments=None,
):

    if decisions is None:
        decisions = ["approved"]

    if findings is None:
        findings = []

    return review.build_review_summary(
        make_package(decisions),
        make_adjudications(findings),
        comments,
    )


def test_pending_dataset_review_blocks_completion():

    summary = make_summary(["pending"])

    assert summary["blocker_count"] == 1

    assert not summary["human_validation_complete"]


def test_approved_dataset_review_complete():

    summary = make_summary(["approved"])

    assert summary["human_validation_complete"]

    assert summary["blocker_count"] == 0


def test_rejected_dataset_review_blocks_completion():

    summary = make_summary(["rejected"])

    assert not summary["human_validation_complete"]

    assert summary["blockers"][0]["reason"] == "rejected"


def test_review_completion_differs_from_approval():

    summary = make_summary([
        "approved",
        "rejected",
    ])

    assert summary[
        "dataset_review_completion_percent"
    ] == 100.0

    assert summary[
        "dataset_approval_percent"
    ] == 50.0


def test_dynamic_review_counts():

    summary = make_summary(
        ["approved"] * 70
        + ["pending"] * 3
        + ["rejected"] * 2
    )

    assert summary["total_cases"] == 75

    assert summary["dataset_review_counts"] == {
        "pending": 3,
        "approved": 70,
        "rejected": 2,
    }


def test_pending_leakage_blocks_completion():

    summary = make_summary(
        findings=[("pending", "")]
    )

    assert not summary["human_validation_complete"]


def test_confirmed_leakage_blocks_completion():

    summary = make_summary(
        findings=[
            ("confirmed_leakage", "Equivalent cases.")
        ]
    )

    assert not summary["human_validation_complete"]

    assert summary[
        "leakage_review_completion_percent"
    ] == 100.0


def test_distinct_cases_with_rationale_accepted():

    summary = make_summary(
        findings=[
            ("distinct_cases", "Different objectives.")
        ]
    )

    assert summary["human_validation_complete"]


def test_missing_rationale_blocks_completion():

    summary = make_summary(
        findings=[("distinct_cases", " ")]
    )

    assert summary["blockers"][0]["reason"] == (
        "missing_rationale"
    )


def test_no_leakage_findings_supported():

    summary = make_summary()

    assert summary["total_leakage_findings"] == 0

    assert summary[
        "leakage_review_completion_percent"
    ] == 100.0


def test_empty_dataset_not_marked_complete():

    summary = make_summary([])

    assert not summary["human_validation_complete"]


def test_comments_count_preserved():

    summary = make_summary(
        comments={
            "AP-TEST-001": "Verified."
        }
    )

    assert summary["reviewer_comments_count"] == 1


def test_summary_never_authorizes_release():

    summary = make_summary()

    assert not summary["release_authorized"]

    assert not summary["registry_modified"]


def test_summary_is_json_serializable():

    summary = make_summary()

    assert json.loads(
        json.dumps(summary)
    ) == summary


def test_guide_contains_batch_and_reviewer():

    guide = review.build_validation_guide(
        make_summary()
    )

    assert "batch_test" in guide

    assert "Synthetic Reviewer" in guide


def test_guide_explains_editable_fields():

    guide = review.build_validation_guide(
        make_summary()
    )

    assert "reviewer_comments" in guide

    assert "rationale" in guide

    assert "decision" in guide


def test_guide_contains_spreadsheet_safety():

    guide = review.build_validation_guide(
        make_summary()
    )

    assert "UTF-8" in guide

    assert "Text" in guide

    assert "Do not enable formulas" in guide


def test_guide_preserves_release_boundary():

    guide = review.build_validation_guide(
        make_summary()
    )

    assert (
        "A successful import is not release authorization"
        in guide
    )


def test_unchanged_source_snapshot_accepted(tmp_path):

    path = tmp_path / "source.json"

    path.write_bytes(b"original")

    context = SimpleNamespace(
        source_snapshot={path: b"original"}
    )

    review.verify_source_snapshot(context)


def test_changed_source_snapshot_rejected(tmp_path):

    path = tmp_path / "source.json"

    path.write_bytes(b"modified")

    context = SimpleNamespace(
        source_snapshot={path: b"original"}
    )

    with pytest.raises(
        review.HumanReviewError,
        match="Review source changed",
    ):

        review.verify_source_snapshot(context)


def test_missing_source_snapshot_rejected(tmp_path):

    path = tmp_path / "source.json"

    context = SimpleNamespace(
        source_snapshot={path: b"original"}
    )

    with pytest.raises(review.HumanReviewError):

        review.verify_source_snapshot(context)


def test_unexpected_comments_file_rejected(tmp_path):

    path = tmp_path / "comments.json"

    path.write_bytes(b"unexpected")

    context = SimpleNamespace(
        source_snapshot={path: None}
    )

    with pytest.raises(review.HumanReviewError):

        review.verify_source_snapshot(context)


@pytest.fixture
def cli():

    root = Path(__file__).resolve().parents[2]

    path = root / "scripts" / "manage_human_review.py"

    spec = importlib.util.spec_from_file_location(
        "manage_human_review",
        path,
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


def test_cli_requires_operation(cli):

    with pytest.raises(SystemExit) as error:

        cli.build_parser().parse_args([])

    assert error.value.code == 2


def test_cli_import_requires_explicit_apply(cli):

    with pytest.raises(SystemExit) as error:

        cli.build_parser().parse_args([
            "import",
            "--candidate", "candidate.json",
            "--review-package", "review.json",
            "--adjudications", "adjudications.json",
            "--dataset-csv", "dataset.csv",
            "--leakage-csv", "leakage.csv",
        ])

    assert error.value.code == 2


def test_cli_multiple_candidates_supported(cli):

    args = cli.build_parser().parse_args([
        "status",
        "--candidate", "first.json",
        "--candidate", "second.json",
        "--review-package", "review.json",
        "--adjudications", "adjudications.json",
    ])

    assert len(args.candidate) == 2


def test_cli_recovery_without_pending_transaction(
    cli, tmp_path, capsys
):

    code = cli.main([
        "recover",
        "--review-root", str(tmp_path),
    ])

    assert code == 0

    result = json.loads(
        capsys.readouterr().out
    )

    assert result["status"] == "nothing_to_recover"

    assert not result["release_authorized"]


def test_cli_execution_failure_returns_one(
    cli, monkeypatch, tmp_path, capsys
):

    def fail(args):

        raise RuntimeError("Synthetic failure")

    monkeypatch.setattr(cli, "execute", fail)

    code = cli.main([
        "recover",
        "--review-root", str(tmp_path),
    ])

    assert code == 1

    result = json.loads(
        capsys.readouterr().err
    )

    assert not result["success"]

    assert not result["release_authorized"]


def test_cli_success_returns_structured_json(
    cli, monkeypatch, tmp_path, capsys
):

    monkeypatch.setattr(
        cli,
        "execute",
        lambda args: {
            "status": "verified",
            "release_authorized": False,
        },
    )

    code = cli.main([
        "recover",
        "--review-root", str(tmp_path),
    ])

    assert code == 0

    result = json.loads(
        capsys.readouterr().out
    )

    assert result["success"]

    assert result["status"] == "verified"
