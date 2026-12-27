"""Tests for strict dataset approval validation."""

import json

import pytest

from alfred_pro.datasets import approval_gate as gate

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.leakage import (
    LeakageConfig,
    detect_dataset_leakage,
)
from alfred_pro.datasets.review_package import (
    prepare_review_package,
)
from alfred_pro.datasets.adjudication import (
    prepare_leakage_adjudications,
)
from alfred_pro.datasets import screening_provenance

class SyntheticProvider:

    def embed(self, texts):

        return [
            [1.0, 0.0]
            for _ in texts
        ]


def make_case(**changes):

    record = {
        "test_case_id": "AP-FACT-001",
        "input_prompt": "What does HTTP 404 mean?",
        "reference_response": "Not found",
        "evaluation_criteria": ["Correct answer"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic test fixture",
        "partition": "golden",
        "review_status": "draft",
        "reviewer": None,
    }

    record.update(changes)

    return GoldenTestCase.model_validate(record)


def write_json(path, payload):

    path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def write_dataset(path, cases):

    write_json(
        path,
        [
            case.model_dump(mode="json")
            for case in cases
        ],
    )


def edit_artifact(path, editor):

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    editor(payload)

    write_json(path, payload)


@pytest.fixture
def environment(tmp_path, monkeypatch):

    registry = tmp_path / "registry.json"
    active_path = tmp_path / "active.json"
    candidate_path = tmp_path / "candidate.json"

    package_path = tmp_path / "review.json"

    adjudication_path = (
        tmp_path / "adjudications.json"
    )

    write_json(registry, {})

    active = make_case(
        test_case_id="AP-HOLD-001",
        partition="holdout",
        input_prompt="What does HTTP 403 mean?",
        reference_response="Forbidden",
        review_status="approved",
        reviewer="Historical Reviewer",
    )

    candidate = make_case()

    write_dataset(active_path, [active])
    write_dataset(candidate_path, [candidate])

    monkeypatch.setattr(
        gate,
        "registered_paths",
        lambda *args, **kwargs: [active_path],
    )

    config = LeakageConfig.model_validate({
        "schema_version": "1.0.0",
        "lexical_threshold": 0.85,
        "semantic_threshold": 0.90,
        "semantic_enabled": True,
        "compare_within_partition": True,
        "embedding_model": "nomic-embed-text",
        "ollama_base_url": (
            "http://127.0.0.1:11434"
        ),
        "timeout_seconds": 60,
    })

    provider = SyntheticProvider()

    def synthetic_capture(config):

        return screening_provenance.build_screening_provenance(
            config,
            model_digest=(
                "a" * 64
                if config.semantic_enabled
                else None
            ),
        )

    monkeypatch.setattr(
        screening_provenance,
        "capture_screening_provenance",
        synthetic_capture,
    )

    report = screening_provenance.execute_protected_screening(
        [active, candidate],
        config,
        provider=provider,
    )

    package = prepare_review_package(
        "batch_test_001",
        [candidate],
        "Synthetic Reviewer",
        leakage_report=report,
    )

    adjudications = prepare_leakage_adjudications(
        [active, candidate],
        report,
        "Synthetic Reviewer",
    )

    # Synthetic decisions for isolated tests only.
    for item in package.reviews.decisions:
        item.decision = "approved"

    for item in adjudications.decisions:

        item.decision = "distinct_cases"

        item.rationale = (
            "Different HTTP status codes are evaluated."
        )

    write_json(
        package_path,
        package.to_dict(),
    )

    write_json(
        adjudication_path,
        adjudications.model_dump(mode="json"),
    )

    from alfred_pro.datasets.repository_integrity import (
        RepositoryIntegrityReport,
    )

    monkeypatch.setattr(
        gate,
        "require_repository_integrity",
        lambda path: RepositoryIntegrityReport(
            valid=True,
            active_cases=1,
            approved_cases=1,
            verified_backups=1,
        ),
    )
    return {
        "registry_path": registry,
        "candidate_paths": [candidate_path],
        "review_package_path": package_path,
        "adjudication_path": adjudication_path,
        "batch_name": "batch_test_001",
        "reviewer": "Synthetic Reviewer",
        "config": config,
        "provider": provider,
    }


def run(environment, **changes):

    arguments = dict(environment)
    arguments.update(changes)

    return gate.validate_dataset_approval(
        **arguments
    )


def test_valid_approval_gate(environment):

    result = run(environment)

    assert result.candidate_count == 1
    assert result.screening_count == 2
    assert result.compared_pairs == 1

    assert (
        result.approved_cases[0].review_status.value
        == "approved"
    )


def test_approval_preserves_reviewer(environment):

    result = run(environment)

    assert result.approved_cases[0].reviewer == (
        "Synthetic Reviewer"
    )


def test_gate_does_not_publish(environment):

    result = run(environment)

    assert not result.artifacts_published
    assert not result.registry_modified


def test_source_files_preserved(environment):

    paths = {
        environment["registry_path"],
        environment["candidate_paths"][0],
        environment["review_package_path"],
        environment["adjudication_path"],
    }

    before = gate.snapshot_files(paths)

    run(environment)

    assert gate.snapshot_files(paths) == before


@pytest.mark.parametrize(
    "decision", ["pending", "rejected"]
)
def test_unapproved_case_blocks_gate(
    environment, decision
):

    path = environment["review_package_path"]

    edit_artifact(
        path,
        lambda data: data["reviews"]["decisions"][0]
        .update({"decision": decision}),
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="not approved",
    ):
        run(environment)


@pytest.mark.parametrize(
    "decision",
    ["pending", "confirmed_leakage"],
)
def test_unresolved_leakage_blocks_gate(
    environment, decision
):

    path = environment["adjudication_path"]

    edit_artifact(
        path,
        lambda data: data["decisions"][0].update({
            "decision": decision,
            "rationale": "Synthetic investigation",
        }),
    )

    with pytest.raises(gate.ApprovalGateError):
        run(environment)


def test_missing_rationale_blocks_gate(environment):

    edit_artifact(
        environment["adjudication_path"],
        lambda data: data["decisions"][0].update({
            "rationale": ""
        }),
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="rationale required",
    ):
        run(environment)


def test_semantic_screening_required(environment):

    config = environment["config"].model_copy(
        update={"semantic_enabled": False}
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="Semantic screening is mandatory",
    ):
        run(environment, config=config)


def test_within_partition_screening_required(
    environment,
):

    config = environment["config"].model_copy(
        update={"compare_within_partition": False}
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="Within-partition",
    ):
        run(environment, config=config)


def test_embedding_provider_required(environment):

    with pytest.raises(
        gate.ApprovalGateError,
        match="Embedding provider is required",
    ):
        run(environment, provider=None)


def test_reviewer_mismatch_rejected(environment):

    with pytest.raises(
        gate.ApprovalGateError,
        match="Reviewer mismatch",
    ):
        run(
            environment,
            reviewer="Different Reviewer",
        )


def test_batch_mismatch_rejected(environment):

    with pytest.raises(
        gate.ApprovalGateError,
        match="batch mismatch",
    ):
        run(
            environment,
            batch_name="batch_test_002",
        )


def test_changed_candidate_blocks_approval(
    environment,
):

    write_dataset(
        environment["candidate_paths"][0],
        [
            make_case(
                reference_response="Modified answer"
            )
        ],
    )

    with pytest.raises(gate.ApprovalGateError):
        run(environment)


def test_missing_review_artifact_blocks_gate(
    environment,
):

    environment["review_package_path"].unlink()

    with pytest.raises(gate.ApprovalGateError):
        run(environment)


def test_duplicate_candidate_paths_rejected(
    environment,
):

    candidate = environment["candidate_paths"][0]

    with pytest.raises(
        gate.ApprovalGateError,
        match="Duplicate candidate paths",
    ):
        run(
            environment,
            candidate_paths=[candidate, candidate],
        )


def test_empty_candidate_list_rejected(environment):

    with pytest.raises(
        gate.ApprovalGateError,
        match="Candidate datasets are required",
    ):
        run(environment, candidate_paths=[])


def test_approved_candidate_rejected(environment):

    write_dataset(
        environment["candidate_paths"][0],
        [
            make_case(
                review_status="approved",
                reviewer="Synthetic Reviewer",
            )
        ],
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="unreviewed drafts",
    ):
        run(environment)


def test_provider_failure_blocks_approval(environment):

    class FailingProvider:

        def embed(self, texts):
            raise RuntimeError("Provider unavailable")

    with pytest.raises(
        gate.ApprovalGateError,
        match="Provider unavailable",
    ):
        run(
            environment,
            provider=FailingProvider(),
        )


def test_incomplete_screening_rejected(
    environment, monkeypatch
):

    original = gate.execute_protected_screening

    def incomplete(*args, **kwargs):

        report = original(*args, **kwargs)

        report.compared_pairs = 0

        return report

    monkeypatch.setattr(
        gate,
        "execute_protected_screening",
        incomplete,
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="Incomplete screening coverage",
    ):
        run(environment)


def test_source_mutation_during_screening_rejected(
    environment,
):

    class MutatingProvider(SyntheticProvider):

        def embed(self, texts):

            path = environment["registry_path"]

            path.write_text(
                '{"changed": true}',
                encoding="utf-8",
            )

            return super().embed(texts)

    with pytest.raises(
        gate.ApprovalGateError,
        match="Source files changed",
    ):
        run(
            environment,
            provider=MutatingProvider(),
        )


def test_result_is_json_serializable(environment):

    result = run(environment)

    restored = json.loads(
        json.dumps(result.to_dict())
    )

    assert restored["candidate_count"] == 1

    assert len(restored["policy_sha256"]) == 64

    assert restored["artifacts_published"] is False


def test_stale_review_hash_rejected(environment):

    edit_artifact(
        environment["review_package_path"],
        lambda data: data["reviews"]["decisions"][0]
        .update({"content_sha256": "0" * 64}),
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="Stale review decision",
    ):
        run(environment)

def test_missing_recorded_provenance_blocks_gate(
    environment,
):

    from alfred_pro.datasets.review_store import (
        load_review_package,
    )

    from alfred_pro.datasets.review_package import (
        calculate_package_fingerprint,
    )

    path = environment["review_package_path"]

    package = load_review_package(path)

    package.leakage_report.pop("provenance")

    # Rehash to ensure the provenance requirement itself
    # rejects the package, not merely its checksum.
    package.package_sha256 = (
        calculate_package_fingerprint(package)
    )

    write_json(path, package.to_dict())

    with pytest.raises(
        gate.ApprovalGateError,
        match="provenance is missing",
    ):
        run(environment)


@pytest.mark.parametrize(
    "changes",
    [
        {"semantic_threshold": 0.95},
        {"lexical_threshold": 0.80},
    ],
)
def test_changed_policy_blocks_gate(
    environment, changes
):

    config = environment["config"].model_copy(
        update=changes
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="provenance mismatch",
    ):
        run(environment, config=config)


def test_changed_model_revision_blocks_gate(
    environment, monkeypatch
):

    def changed_capture(config):

        return screening_provenance.build_screening_provenance(
            config,
            model_digest="b" * 64,
        )

    monkeypatch.setattr(
        screening_provenance,
        "capture_screening_provenance",
        changed_capture,
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="provenance mismatch",
    ):
        run(environment)


def test_gate_result_contains_provenance(environment):

    result = run(environment)

    assert len(result.provenance_sha256) == 64

    assert result.embedding_digest == "a" * 64

def test_repository_integrity_failure_blocks_gate(
    environment, monkeypatch
):

    from alfred_pro.datasets.release_guard import (
        ReleaseGuardError,
    )

    def fail_integrity(path):

        raise ReleaseGuardError(
            "Repository integrity failed: "
            "Manifest checksum mismatch"
        )

    monkeypatch.setattr(
        gate,
        "require_repository_integrity",
        fail_integrity,
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="Repository integrity failed",
    ):
        run(environment)


def test_repository_integrity_checked_twice(
    environment, monkeypatch
):

    calls = []

    def verify(path):

        calls.append(path)

    monkeypatch.setattr(
        gate,
        "require_repository_integrity",
        verify,
    )

    run(environment)

    assert len(calls) == 2


def test_final_repository_integrity_failure_blocks_gate(
    environment, monkeypatch
):

    from alfred_pro.datasets.release_guard import (
        ReleaseGuardError,
    )

    calls = []

    def verify(path):

        calls.append(path)

        if len(calls) == 2:

            raise ReleaseGuardError(
                "Repository integrity failed "
                "after screening"
            )

    monkeypatch.setattr(
        gate,
        "require_repository_integrity",
        verify,
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="after screening",
    ):
        run(environment)

def test_pending_review_transaction_blocks_approval(
    environment,
):

    from pathlib import Path

    from alfred_pro.datasets.review_transaction import (
        transaction_root,
    )

    root = Path(
        environment["review_package_path"]
    ).parent

    state = transaction_root(root)

    state.mkdir(exist_ok=True)

    (state / "pending.json").write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(
        gate.ApprovalGateError,
        match="Unfinished or active review transaction",
    ):

        run(environment)


def test_active_review_import_blocks_approval(
    environment,
):

    from pathlib import Path

    from alfred_pro.datasets.review_transaction import (
        exclusive_import_lock,
    )

    root = Path(
        environment["review_package_path"]
    ).parent

    with exclusive_import_lock(root):

        with pytest.raises(
            gate.ApprovalGateError,
            match="Unfinished or active review transaction",
        ):

            run(environment)
