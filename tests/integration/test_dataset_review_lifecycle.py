"""End-to-end dataset review lifecycle integration tests."""

import hashlib
import json
import shutil
import subprocess
import sys

from pathlib import Path
from types import SimpleNamespace

import pytest

from alfred_pro.datasets import screening_provenance

from alfred_pro.datasets.schema import ReviewStatus

from alfred_pro.datasets.loader import load_dataset

from alfred_pro.datasets.registry import (
    load_registry,
    registered_paths,
)

from alfred_pro.datasets.generation import (
    ScenarioCatalog,
    generate_dataset_batch,
)

from alfred_pro.datasets.leakage import (
    load_leakage_config,
)

from alfred_pro.datasets.review_workflow import (
    execute_review_workflow,
)

from alfred_pro.datasets.review_store import (
    load_review_package,
    load_leakage_adjudications,
)

from alfred_pro.datasets.approval_gate import (
    ApprovalGateError,
    validate_dataset_approval,
)

from alfred_pro.datasets.release_guard import (
    ReleaseGuardError,
    require_repository_integrity,
    verify_approval_snapshot,
)

from alfred_pro.datasets.fingerprint import (
    calculate_collection_fingerprints,
)
import csv
import io

from alfred_pro.datasets import human_review as human
from alfred_pro.datasets import review_csv as csv_review
from alfred_pro.datasets import review_transaction as tx


ROOT = Path(__file__).resolve().parents[2]

TEST_BATCH = "batch_integration_001"

TEST_REVIEWER = "Synthetic Integration Reviewer"


class DeterministicEmbeddingProvider:
    """Offline embedding provider for integration testing."""

    def embed(self, texts):

        vectors = []

        for text in texts:

            digest = hashlib.sha256(
                text.encode("utf-8")
            ).digest()

            vector = [
                (value - 127.5) / 127.5
                for value in digest
            ]

            vectors.append(vector)

        return vectors


def write_json(path, payload):

    path.write_bytes(
        (
            json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ) + "\n"
        ).encode("utf-8")
    )


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def snapshot_tree(root):

    return {
        str(path.relative_to(root)):
            hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture
def environment(tmp_path, monkeypatch):
    """Create a real isolated dataset repository."""

    original_root = ROOT / "datasets"

    original_snapshot = snapshot_tree(
        original_root
    )

    project = tmp_path / "alfred-pro"

    dataset_root = project / "datasets"

    shutil.copytree(
        original_root,
        dataset_root,
    )

    registry = dataset_root / "registry.json"

    integrity = require_repository_integrity(
        registry
    )

    config = load_leakage_config(
        ROOT / "configs" / "leakage_detection.json"
    ).model_copy(
        update={
            "semantic_enabled": True,
            "compare_within_partition": True,
        }
    )

    def synthetic_capture(policy):

        return (
            screening_provenance
            .build_screening_provenance(
                policy,
                model_digest=(
                    "a" * 64
                    if policy.semantic_enabled
                    else None
                ),
            )
        )

    monkeypatch.setattr(
        screening_provenance,
        "capture_screening_provenance",
        synthetic_capture,
    )

    yield {
        "project": project,
        "dataset_root": dataset_root,
        "registry": registry,
        "output": project / "review_artifacts",
        "config": config,
        "provider": DeterministicEmbeddingProvider(),
        "active_count": integrity.active_cases,
    }

    # Verify that integration testing never changes
    # the original repository datasets.
    assert snapshot_tree(original_root) == (
        original_snapshot
    )


def generate_candidate(environment):
    """Generate a controlled synthetic draft batch."""

    catalog = ScenarioCatalog(
        batch_name=TEST_BATCH,
        dataset_version="1.0.0",
        scenarios=[
            {
                "scenario_key": "integration_arithmetic",
                "input_prompt": (
                    "Calculate the product of 137 and 19."
                ),
                "reference_response": "2603",
                "evaluation_criteria": [
                    "Return the correct product of 2603."
                ],
                "applicable_evaluators": [
                    "exact_match"
                ],
                "category": "factual_correctness",
                "severity": "medium",
                "difficulty": "easy",
                "expected_behavior": (
                    "Calculate the product correctly."
                ),
                "source": "Synthetic integration fixture",
                "partition": "golden",
            }
        ],
    )

    # Controlled allocation for lifecycle testing.
    # Production allocations come from ExpansionPlan.
    plan = SimpleNamespace(
        next_batch_size=1,
        next_batch_partitions={
            "golden": 1,
        },
        next_batch_categories={
            "factual_correctness": 1,
        },
        next_batch_difficulties={
            "easy": 1,
        },
    )

    result = generate_dataset_batch(
        environment["registry"],
        catalog,
        plan,
        preview=False,
    )

    return Path(result.outputs["golden"])


def prepare_review(
    environment,
    candidate,
    mode="apply",
    **changes,
):

    arguments = {
        "registry_path": environment["registry"],
        "candidate_paths": [candidate],
        "output_root": environment["output"],
        "batch_name": TEST_BATCH,
        "reviewer": TEST_REVIEWER,
        "config": environment["config"],
        "provider": environment["provider"],
        "mode": mode,
    }

    arguments.update(changes)

    return execute_review_workflow(
        **arguments
    )


def simulate_human_decisions(result):
    """Synthetic decisions for isolated tests only."""

    package_path = Path(
        result.review_package_path
    )

    adjudication_path = Path(
        result.adjudication_path
    )

    package = read_json(package_path)

    adjudications = read_json(
        adjudication_path
    )

    for item in package["reviews"]["decisions"]:

        item["decision"] = "approved"

    for item in adjudications["decisions"]:

        item["decision"] = "distinct_cases"

        item["rationale"] = (
            "Synthetic integration decision. "
            "Not a production human approval."
        )

    write_json(package_path, package)

    write_json(
        adjudication_path,
        adjudications,
    )


def run_gate(
    environment,
    candidate,
    result,
    **changes,
):

    arguments = {
        "registry_path": environment["registry"],
        "candidate_paths": [candidate],
        "review_package_path": result.review_package_path,
        "adjudication_path": result.adjudication_path,
        "batch_name": TEST_BATCH,
        "reviewer": TEST_REVIEWER,
        "config": environment["config"],
        "provider": environment["provider"],
    }

    arguments.update(changes)

    return validate_dataset_approval(
        **arguments
    )


@pytest.fixture
def reviewed_batch(environment):

    candidate = generate_candidate(
        environment
    )

    result = prepare_review(
        environment,
        candidate,
    )

    simulate_human_decisions(result)

    return candidate, result


def test_complete_dataset_review_lifecycle(
    environment,
):

    registry_before = (
        environment["registry"].read_bytes()
    )

    candidate = generate_candidate(
        environment
    )

    drafts = load_dataset(candidate)

    assert drafts

    assert all(
        case.review_status == ReviewStatus.DRAFT
        for case in drafts
    )

    original_hashes = (
        calculate_collection_fingerprints(drafts)
    )

    preview = prepare_review(
        environment,
        candidate,
        mode="preview",
    )

    assert not environment["output"].exists()

    assert not preview.release_authorized

    prepared = prepare_review(
        environment,
        candidate,
    )

    assert prepared.review_package_status == "created"

    assert prepared.adjudication_status == "created"

    assert not prepared.human_validation_complete

    registered_dataset_paths = {
    Path(path).resolve()
        for path in registered_paths(
            environment["registry"],
            include_drafts=True,
        )
    }

    screening_paths = registered_dataset_paths | {
        Path(candidate).resolve()
    }

    expected_count = sum(
        len(load_dataset(path))
        for path in screening_paths
    )

    expected_pairs = (
        expected_count * (expected_count - 1) // 2
    )

    assert prepared.screening_cases == expected_count, (
        f"Expected {expected_count} screening records, "
        f"received {prepared.screening_cases}"
    )

    assert prepared.compared_pairs == expected_pairs, (
        f"Expected {expected_pairs} pairwise comparisons, "
        f"received {prepared.compared_pairs}"
    )

    simulate_human_decisions(prepared)

    validated = prepare_review(
        environment,
        candidate,
        mode="validate",
    )

    assert validated.human_validation_complete

    assert not validated.release_authorized

    approval = run_gate(
        environment,
        candidate,
        prepared,
    )

    assert approval.candidate_count == len(drafts)

    assert all(
        case.review_status == ReviewStatus.APPROVED
        for case in approval.approved_cases
    )

    assert (
        calculate_collection_fingerprints(
            approval.approved_cases
        ) == original_hashes
    )

    assert not approval.artifacts_published

    assert not approval.registry_modified

    verify_approval_snapshot(
        approval.source_checksums
    )

    assert (
        environment["registry"].read_bytes()
        == registry_before
    )

    assert all(
        case.review_status == ReviewStatus.DRAFT
        for case in load_dataset(candidate)
    )


def test_generation_is_idempotent(environment):

    first = generate_candidate(environment)

    original = first.read_bytes()

    second = generate_candidate(environment)

    assert first == second

    assert second.read_bytes() == original


def test_pending_reviews_block_approval(
    environment,
):

    candidate = generate_candidate(
        environment
    )

    result = prepare_review(
        environment,
        candidate,
    )

    with pytest.raises(ApprovalGateError):

        run_gate(
            environment,
            candidate,
            result,
        )


def test_rejected_review_blocks_approval(
    environment, reviewed_batch
):

    candidate, result = reviewed_batch

    path = Path(result.review_package_path)

    package = read_json(path)

    package["reviews"]["decisions"][0][
        "decision"
    ] = "rejected"

    write_json(path, package)

    with pytest.raises(ApprovalGateError):

        run_gate(
            environment,
            candidate,
            result,
        )


def test_changed_candidate_invalidates_approval(
    environment, reviewed_batch
):

    candidate, result = reviewed_batch

    records = read_json(candidate)

    records[0]["reference_response"] = "9999"

    write_json(candidate, records)

    with pytest.raises(ApprovalGateError):

        run_gate(
            environment,
            candidate,
            result,
        )


def test_changed_policy_invalidates_approval(
    environment, reviewed_batch
):

    candidate, result = reviewed_batch

    config = environment["config"].model_copy(
        update={
            "semantic_threshold": 0.95
        }
    )

    with pytest.raises(
        ApprovalGateError,
        match="provenance mismatch",
    ):

        run_gate(
            environment,
            candidate,
            result,
            config=config,
        )


def test_changed_model_invalidates_approval(
    environment, reviewed_batch, monkeypatch
):

    candidate, result = reviewed_batch

    def changed_capture(config):

        return (
            screening_provenance
            .build_screening_provenance(
                config,
                model_digest="b" * 64,
            )
        )

    monkeypatch.setattr(
        screening_provenance,
        "capture_screening_provenance",
        changed_capture,
    )

    with pytest.raises(
        ApprovalGateError,
        match="provenance mismatch",
    ):

        run_gate(
            environment,
            candidate,
            result,
        )


def test_repeated_preparation_preserves_decisions(
    environment, reviewed_batch
):

    candidate, result = reviewed_batch

    package = Path(result.review_package_path)

    adjudications = Path(
        result.adjudication_path
    )

    before = (
        package.read_bytes(),
        adjudications.read_bytes(),
    )

    repeated = prepare_review(
        environment,
        candidate,
    )

    assert repeated.review_package_status == "verified"

    assert repeated.adjudication_status == "verified"

    assert repeated.human_validation_complete

    assert (
        package.read_bytes(),
        adjudications.read_bytes(),
    ) == before


def test_partial_publication_recovery(
    environment,
):

    candidate = generate_candidate(
        environment
    )

    result = prepare_review(
        environment,
        candidate,
    )

    package = Path(result.review_package_path)

    adjudications = Path(
        result.adjudication_path
    )

    original = package.read_bytes()

    # Simulate interrupted publication.
    adjudications.unlink()

    recovered = prepare_review(
        environment,
        candidate,
    )

    assert recovered.review_package_status == "verified"

    assert recovered.adjudication_status == "created"

    assert package.read_bytes() == original


def test_corrupted_review_artifact_preserved(
    environment, reviewed_batch
):

    candidate, result = reviewed_batch

    path = Path(result.review_package_path)

    path.write_bytes(b"{invalid-json")

    original = path.read_bytes()

    with pytest.raises(Exception):

        prepare_review(
            environment,
            candidate,
        )

    assert path.read_bytes() == original


def test_real_manifest_corruption_blocks_gate(
    environment, reviewed_batch
):

    candidate, result = reviewed_batch

    registry = load_registry(
        environment["registry"]
    )

    entry = next(
        entry
        for entries in registry.active.values()
        for entry in entries
    )

    manifest = (
        environment["dataset_root"]
        / entry.manifest
    )

    payload = read_json(manifest)

    payload["sha256"] = "0" * 64

    write_json(manifest, payload)

    with pytest.raises(
        ApprovalGateError,
        match="Repository integrity failed",
    ):

        run_gate(
            environment,
            candidate,
            result,
        )


def test_real_active_dataset_corruption_blocks_gate(
    environment, reviewed_batch
):

    candidate, result = reviewed_batch

    active = registered_paths(
        environment["registry"],
        include_drafts=False,
    )[0]

    # Keep valid JSON but change the exact bytes.
    active.write_bytes(
        active.read_bytes() + b"\n"
    )

    with pytest.raises(
        ApprovalGateError,
        match="Repository integrity failed",
    ):

        run_gate(
            environment,
            candidate,
            result,
        )


def test_real_registry_backup_corruption_blocks_gate(
    environment, reviewed_batch
):

    candidate, result = reviewed_batch

    history = (
        environment["dataset_root"]
        / "registry_history"
    )

    backup = next(
        history.glob("registry_*.json")
    )

    backup.write_bytes(b"corrupted backup")

    with pytest.raises(
        ApprovalGateError,
        match="Repository integrity failed",
    ):

        run_gate(
            environment,
            candidate,
            result,
        )


def test_post_approval_mutation_detected(
    environment, reviewed_batch
):

    candidate, result = reviewed_batch

    approval = run_gate(
        environment,
        candidate,
        result,
    )

    candidate.write_bytes(
        candidate.read_bytes() + b"\n"
    )

    with pytest.raises(
        ReleaseGuardError,
        match="Approval source changed",
    ):

        verify_approval_snapshot(
            approval.source_checksums
        )


def test_review_artifact_round_trip(
    environment, reviewed_batch
):

    candidate, result = reviewed_batch

    package = load_review_package(
        result.review_package_path
    )

    adjudications = load_leakage_adjudications(
        result.adjudication_path
    )

    assert package.total_cases == len(
        load_dataset(candidate)
    )

    assert package.leakage_report["provenance"][
        "embedding_digest"
    ] == "a" * 64

    assert adjudications.screening_sha256 == (
        result.screening_sha256
    )


def test_embedding_failure_blocks_lifecycle(
    environment,
):

    candidate = generate_candidate(
        environment
    )

    class FailingProvider:

        def embed(self, texts):

            raise RuntimeError(
                "Synthetic provider unavailable"
            )

    with pytest.raises(
        RuntimeError,
        match="provider unavailable",
    ):

        prepare_review(
            environment,
            candidate,
            provider=FailingProvider(),
        )

    assert not environment["output"].exists()


@pytest.mark.parametrize(
    "script,arguments",
    [
        ("approve_dataset_batch.py", []),
        ("prepare_approved_releases.py", []),
        (
            "activate_approved_releases.py",
            ["--apply"],
        ),
    ],
)
def test_legacy_cli_publication_blocked(
    environment, script, arguments
):

    # Run against an isolated project, not the
    # original production repository.
    scripts = environment["project"] / "scripts"

    scripts.mkdir(exist_ok=True)

    target = scripts / script

    shutil.copy2(
        ROOT / "scripts" / script,
        target,
    )

    before = snapshot_tree(
        environment["dataset_root"]
    )

    result = subprocess.run(
        [
            sys.executable,
            str(target),
            *arguments,
        ],
        cwd=environment["project"],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 1

    assert "Legacy publication disabled" in (
        result.stdout + result.stderr
    )

    assert snapshot_tree(
        environment["dataset_root"]
    ) == before

# Human review CSV lifecycle integration tests.


def load_csv_context(environment, candidate, result):

    return human.load_human_review_context(
        registry_path=environment["registry"],
        candidate_paths=[candidate],
        package_path=result.review_package_path,
        adjudication_path=result.adjudication_path,
        config=environment["config"],
        provider=environment["provider"],
    )


def read_review_rows(path):

    return list(
        csv.DictReader(
            io.StringIO(
                path.read_bytes().decode("utf-8-sig"),
                newline="",
            )
        )
    )


def update_review_csv(path, columns, editor):

    rows = read_review_rows(path)

    editor(rows)

    path.write_bytes(
        csv_review.serialize_review_csv(
            columns,
            rows,
        )
    )


@pytest.fixture
def csv_lifecycle(environment):

    candidate = generate_candidate(environment)

    prepared = prepare_review(
        environment,
        candidate,
    )

    context = load_csv_context(
        environment,
        candidate,
        prepared,
    )

    output = (
        environment["project"]
        / "human_validation"
    )

    exported = human.export_human_review(
        context,
        output,
    )

    return SimpleNamespace(
        environment=environment,
        candidate=candidate,
        prepared=prepared,
        context=context,
        output=output,
        exported=exported,
        dataset_csv=(
            output / "dataset_human_review.csv"
        ),
        leakage_csv=(
            output / "leakage_adjudication_review.csv"
        ),
    )


def reload_csv_context(lifecycle):

    return load_csv_context(
        lifecycle.environment,
        lifecycle.candidate,
        lifecycle.prepared,
    )


def simulate_csv_decisions(lifecycle):
    """Synthetic decisions for integration testing only."""

    def approve_records(rows):

        for row in rows:

            row["decision"] = "approved"

            row["reviewer_comments"] = (
                "Synthetic CSV integration approval."
            )

    def resolve_findings(rows):

        for row in rows:

            row["decision"] = "distinct_cases"

            row["rationale"] = (
                "Synthetic integration decision only."
            )

    update_review_csv(
        lifecycle.dataset_csv,
        csv_review.DATASET_REVIEW_COLUMNS,
        approve_records,
    )

    update_review_csv(
        lifecycle.leakage_csv,
        csv_review.LEAKAGE_REVIEW_COLUMNS,
        resolve_findings,
    )


def apply_csv_lifecycle(lifecycle):

    return human.apply_human_review_import(
        reload_csv_context(lifecycle),
        lifecycle.dataset_csv,
        lifecycle.leakage_csv,
    )

def test_csv_bundle_contains_all_deliverables(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    expected = {
        "dataset_human_review.csv",
        "leakage_adjudication_review.csv",
        "human_validation_guide.md",
        "human_validation_summary.json",
    }

    assert {
        path.name
        for path in lifecycle.output.iterdir()
        if path.is_file()
    } == expected

    summary = read_json(
        lifecycle.output
        / "human_validation_summary.json"
    )

    assert summary["total_cases"] == len(
        lifecycle.context.candidate_cases
    )

    assert summary["total_leakage_findings"] == len(
        lifecycle.context.report.findings
    )

    assert not summary["release_authorized"]


def test_complete_csv_review_lifecycle(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    registry_before = (
        lifecycle.environment["registry"].read_bytes()
    )

    simulate_csv_decisions(lifecycle)

    preview = human.preview_human_review_import(
        lifecycle.context,
        lifecycle.dataset_csv,
        lifecycle.leakage_csv,
    )

    assert preview["status"] == "preview"

    assert preview["summary"][
        "human_validation_complete"
    ]

    assert not preview["artifacts_modified"]

    assert not preview["release_authorized"]

    result = apply_csv_lifecycle(lifecycle)

    assert result["status"] == "committed"

    assert not result["release_authorized"]

    refreshed = reload_csv_context(lifecycle)

    summary = human.build_review_summary(
        refreshed.package,
        refreshed.adjudications,
        refreshed.comments,
    )

    assert summary["human_validation_complete"]

    assert summary["blocker_count"] == 0

    approval = run_gate(
        lifecycle.environment,
        lifecycle.candidate,
        lifecycle.prepared,
    )

    assert approval.candidate_count == len(
        refreshed.candidate_cases
    )

    assert all(
        case.review_status == ReviewStatus.APPROVED
        for case in approval.approved_cases
    )

    assert not approval.artifacts_published

    assert not approval.registry_modified

    assert (
        lifecycle.environment["registry"].read_bytes()
        == registry_before
    )


def test_csv_preview_does_not_modify_artifacts(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    simulate_csv_decisions(lifecycle)

    root = lifecycle.context.package_path.parent

    before = snapshot_tree(root)

    human.preview_human_review_import(
        lifecycle.context,
        lifecycle.dataset_csv,
        lifecycle.leakage_csv,
    )

    assert snapshot_tree(root) == before


def test_csv_repeated_import_is_idempotent(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    simulate_csv_decisions(lifecycle)

    first = apply_csv_lifecycle(lifecycle)

    root = lifecycle.context.package_path.parent

    before = snapshot_tree(root)

    second = apply_csv_lifecycle(lifecycle)

    assert first["status"] == "committed"

    assert second["status"] == "verified"

    assert second["transaction_id"] is None

    assert snapshot_tree(root) == before


def test_csv_comments_and_history_preserved(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    simulate_csv_decisions(lifecycle)

    result = apply_csv_lifecycle(lifecycle)

    context = reload_csv_context(lifecycle)

    assert len(context.comments) == len(
        context.candidate_cases
    )

    comments = read_json(context.comments_path)

    expected = {
        item.test_case_id: item.content_sha256
        for item in context.package.cases
    }

    for case_id, feedback in comments["comments"].items():

        assert feedback["content_sha256"] == (
            expected[case_id]
        )

        assert feedback["comment"] == (
            "Synthetic CSV integration approval."
        )

    history = (
        tx.transaction_root(
            context.package_path.parent
        )
        / "history"
        / f"{result['transaction_id']}.json"
    )

    assert history.is_file()

    journal = read_json(history)

    assert len(
        tx.validate_transaction(
            context.package_path.parent,
            journal,
        )
    ) == 3

@pytest.mark.parametrize(
    "column,value",
    [
        ("reference_response", "Modified answer"),
        ("content_sha256", "0" * 64),
        ("package_sha256", "0" * 64),
    ],
)
def test_csv_immutable_material_blocks_import(
    csv_lifecycle, column, value
):

    lifecycle = csv_lifecycle

    simulate_csv_decisions(lifecycle)

    update_review_csv(
        lifecycle.dataset_csv,
        csv_review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            column: value
        }),
    )

    root = lifecycle.context.package_path.parent

    before = snapshot_tree(root)

    with pytest.raises(csv_review.ReviewCSVError):

        apply_csv_lifecycle(lifecycle)

    assert snapshot_tree(root) == before


def test_csv_invalid_second_file_prevents_persistence(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    simulate_csv_decisions(lifecycle)

    # Corrupt the second CSV regardless of whether
    # screening produced any leakage findings.
    lifecycle.leakage_csv.write_bytes(
        b"invalid_header\r\ninvalid_value\r\n"
    )

    root = lifecycle.context.package_path.parent

    before = snapshot_tree(root)

    with pytest.raises(csv_review.ReviewCSVError):

        apply_csv_lifecycle(lifecycle)

    assert snapshot_tree(root) == before


def test_csv_rejected_record_blocks_approval(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    simulate_csv_decisions(lifecycle)

    update_review_csv(
        lifecycle.dataset_csv,
        csv_review.DATASET_REVIEW_COLUMNS,
        lambda rows: rows[0].update({
            "decision": "rejected",
            "reviewer_comments": (
                "Synthetic rejection for testing."
            ),
        }),
    )

    result = apply_csv_lifecycle(lifecycle)

    assert result["status"] == "committed"

    refreshed = reload_csv_context(lifecycle)

    summary = human.build_review_summary(
        refreshed.package,
        refreshed.adjudications,
        refreshed.comments,
    )

    assert not summary["human_validation_complete"]

    assert summary["dataset_review_counts"][
        "rejected"
    ] == 1

    with pytest.raises(ApprovalGateError):

        run_gate(
            lifecycle.environment,
            lifecycle.candidate,
            lifecycle.prepared,
        )


def test_csv_pending_decisions_block_approval(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    result = apply_csv_lifecycle(lifecycle)

    assert result["status"] == "verified"

    with pytest.raises(ApprovalGateError):

        run_gate(
            lifecycle.environment,
            lifecycle.candidate,
            lifecycle.prepared,
        )


def test_csv_stale_context_blocks_import(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    simulate_csv_decisions(lifecycle)

    # Modify only the isolated candidate dataset.
    lifecycle.candidate.write_bytes(
        lifecycle.candidate.read_bytes() + b"\n"
    )

    with pytest.raises(
        human.HumanReviewError,
        match="Review source changed",
    ):

        human.apply_human_review_import(
            lifecycle.context,
            lifecycle.dataset_csv,
            lifecycle.leakage_csv,
        )


def test_csv_export_preserves_human_edited_files(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    simulate_csv_decisions(lifecycle)

    before = snapshot_tree(lifecycle.output)

    with pytest.raises(
        human.HumanReviewError,
        match="Existing review CSV differs",
    ):

        human.export_human_review(
            lifecycle.context,
            lifecycle.output,
        )

    assert snapshot_tree(lifecycle.output) == before

def test_csv_interrupted_import_can_recover(
    csv_lifecycle, monkeypatch
):

    lifecycle = csv_lifecycle

    simulate_csv_decisions(lifecycle)

    context = reload_csv_context(lifecycle)

    original_write = tx.atomic_write_bytes

    writes = []

    def interrupted_write(path, content):

        if path in {
            context.package_path,
            context.adjudication_path,
            context.comments_path,
        }:

            writes.append(path)

            if len(writes) == 2:

                raise OSError(
                    "Synthetic import interruption"
                )

        original_write(path, content)

    monkeypatch.setattr(
        tx,
        "atomic_write_bytes",
        interrupted_write,
    )

    with pytest.raises(
        OSError,
        match="Synthetic import interruption",
    ):

        human.apply_human_review_import(
            context,
            lifecycle.dataset_csv,
            lifecycle.leakage_csv,
        )

    root = context.package_path.parent

    pending = (
        tx.transaction_root(root)
        / "pending.json"
    )

    assert pending.exists()

    # Incomplete transactions must block approval.
    with pytest.raises(
        ApprovalGateError,
        match="Unfinished or active review transaction",
    ):

        run_gate(
            lifecycle.environment,
            lifecycle.candidate,
            lifecycle.prepared,
        )

    monkeypatch.setattr(
        tx,
        "atomic_write_bytes",
        original_write,
    )

    transaction_id = (
        tx.recover_review_transaction(root)
    )

    assert transaction_id

    assert not pending.exists()

    refreshed = reload_csv_context(lifecycle)

    summary = human.build_review_summary(
        refreshed.package,
        refreshed.adjudications,
        refreshed.comments,
    )

    assert summary["human_validation_complete"]

    approval = run_gate(
        lifecycle.environment,
        lifecycle.candidate,
        lifecycle.prepared,
    )

    assert approval.approved_cases

    assert not approval.artifacts_published


def test_csv_reexport_includes_persisted_feedback(
    csv_lifecycle,
):

    lifecycle = csv_lifecycle

    simulate_csv_decisions(lifecycle)

    apply_csv_lifecycle(lifecycle)

    refreshed = reload_csv_context(lifecycle)

    output = (
        lifecycle.environment["project"]
        / "human_validation_revision_002"
    )

    human.export_human_review(
        refreshed,
        output,
    )

    rows = read_review_rows(
        output / "dataset_human_review.csv"
    )

    assert len(rows) == len(
        refreshed.candidate_cases
    )

    for row in rows:

        assert row["decision"] == "approved"

        assert row["reviewer_comments"] == (
            "Synthetic CSV integration approval."
        )
