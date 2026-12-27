"""Tests for controlled draft staging preparation."""

import json

import pytest

from alfred_pro.datasets import draft_staging as staging


@pytest.fixture
def environment(tmp_path):

    root = tmp_path / "datasets"

    root.mkdir()

    registry = root / "registry.json"

    registry.write_text(
        json.dumps({
            "schema_version": "1.0.0",
            "active": {
                "golden": [],
                "calibration": [],
                "holdout": [],
            },
            "drafts": {
                "golden": [],
                "calibration": [],
                "holdout": [],
            },
            "archived": [],
        }),
        encoding="utf-8",
    )

    return root, registry


def create_candidate(
    environment,
    *,
    partition="golden",
    filename="batch_003_draft.json",
    **changes,
):

    root, _ = environment

    path = root / partition / filename

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    record = {
        "test_case_id": "AP-FACT-901",
        "partition": partition,
        "input_prompt": "Calculate 137 multiplied by 19.",
        "reference_response": "2603",
        "evaluation_criteria": [
            "Return the correct numerical product."
        ],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "medium",
        "expected_behavior": "Calculate correctly.",
        "dataset_version": "1.2.0",
        "review_status": "draft",
        "source": "Synthetic staging test fixture",
        "reviewer": None,
    }

    record.update(changes)

    path.write_text(
        json.dumps([record]),
        encoding="utf-8",
    )

    return path


def prepare(environment, paths, **changes):

    _, registry = environment

    arguments = {
        "target_total": 100,
        "max_batch_size": 15,
    }

    arguments.update(changes)

    return staging.prepare_draft_staging(
        registry,
        paths,
        **arguments,
    )


def test_valid_draft_proposal(environment):

    candidate = create_candidate(environment)

    result = prepare(environment, [candidate])

    assert result.changed
    assert result.staged_cases == 1
    assert result.projected_cases == 1

    assert result.proposal["drafts"]["golden"] == [
        "golden/batch_003_draft.json"
    ]

    assert not result.release_authorized


def test_preview_preserves_registry(environment):

    _, registry = environment

    candidate = create_candidate(environment)

    before = registry.read_bytes()

    prepare(environment, [candidate])

    assert registry.read_bytes() == before


def test_preview_preserves_candidate(environment):

    candidate = create_candidate(environment)

    before = candidate.read_bytes()

    prepare(environment, [candidate])

    assert candidate.read_bytes() == before


def test_missing_candidate_rejected(environment):

    root, _ = environment

    with pytest.raises(
        staging.DraftStagingError,
        match="file missing",
    ):

        prepare(
            environment,
            [root / "golden/missing_draft.json"],
        )


def test_empty_candidate_selection_rejected(
    environment,
):

    with pytest.raises(
        staging.DraftStagingError,
        match="At least one candidate",
    ):

        prepare(environment, [])


def test_duplicate_candidate_path_rejected(
    environment,
):

    candidate = create_candidate(environment)

    with pytest.raises(
        staging.DraftStagingError,
        match="Duplicate candidate path",
    ):

        prepare(
            environment,
            [candidate, candidate],
        )


def test_external_candidate_rejected(
    environment, tmp_path
):

    path = tmp_path / "external_draft.json"

    path.write_text("[]", encoding="utf-8")

    with pytest.raises(
        staging.DraftStagingError,
        match="outside dataset root",
    ):

        prepare(environment, [path])


def test_invalid_filename_rejected(environment):

    candidate = create_candidate(
        environment,
        filename="invalid.json",
    )

    with pytest.raises(
        staging.DraftStagingError,
        match="Invalid draft filename",
    ):

        prepare(environment, [candidate])


def test_duplicate_input_rejected(environment):

    first = create_candidate(environment)

    second = create_candidate(
        environment,
        filename="batch_004_draft.json",
        test_case_id="AP-FACT-902",
    )

    with pytest.raises(
        staging.DraftStagingError,
        match="Duplicate evaluation input",
    ):

        prepare(environment, [first, second])


def test_archived_candidate_rejected(environment):

    root, registry = environment

    candidate = create_candidate(environment)

    data = json.loads(registry.read_bytes())

    data["archived"].append(
        candidate.relative_to(root).as_posix()
    )

    registry.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(
        staging.DraftStagingError,
        match="Archived dataset",
    ):

        prepare(environment, [candidate])


def test_existing_draft_staging_is_idempotent(
    environment,
):

    _, registry = environment

    candidate = create_candidate(environment)

    first = prepare(environment, [candidate])

    # Fixture setup only: simulate a previously
    # published staging proposal.
    registry.write_text(
        json.dumps(first.proposal),
        encoding="utf-8",
    )

    second = prepare(environment, [candidate])

    assert not second.changed
    assert second.staged_cases == 1


def test_unchanged_snapshot_accepted(environment):

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    staging.verify_staging_snapshot(proposal)


def test_modified_candidate_blocks_snapshot(
    environment,
):

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    candidate.write_bytes(
        candidate.read_bytes() + b"\n"
    )

    with pytest.raises(
        staging.DraftStagingError,
        match="Staging source changed",
    ):

        staging.verify_staging_snapshot(proposal)


def test_modified_registry_blocks_snapshot(
    environment,
):

    _, registry = environment

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    registry.write_bytes(
        registry.read_bytes() + b"\n"
    )

    with pytest.raises(
        staging.DraftStagingError,
        match="Registry changed",
    ):

        staging.verify_staging_snapshot(proposal)


def test_missing_source_blocks_snapshot(
    environment,
):

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    candidate.unlink()

    with pytest.raises(
        staging.DraftStagingError,
        match="Staging source missing",
    ):

        staging.verify_staging_snapshot(proposal)


@pytest.mark.parametrize(
    "target,batch",
    [(0, 15), (100, 0), (-1, 15)],
)
def test_invalid_expansion_limits(
    environment, target, batch
):

    candidate = create_candidate(environment)

    with pytest.raises(
        staging.DraftStagingError,
        match="Invalid expansion limits",
    ):

        prepare(
            environment,
            [candidate],
            target_total=target,
            max_batch_size=batch,
        )


def test_batch_size_limit_enforced(environment):

    first = create_candidate(environment)

    second = create_candidate(
        environment,
        filename="batch_004_draft.json",
        test_case_id="AP-FACT-902",
        input_prompt="Calculate 72 divided by 8.",
        reference_response="9",
    )

    with pytest.raises(
        staging.DraftStagingError,
        match="Batch exceeds",
    ):

        prepare(
            environment,
            [first, second],
            max_batch_size=1,
        )


def test_collection_target_enforced(environment):

    first = create_candidate(environment)

    second = create_candidate(
        environment,
        filename="batch_004_draft.json",
        test_case_id="AP-FACT-902",
        input_prompt="Calculate 72 divided by 8.",
        reference_response="9",
    )

    with pytest.raises(
        staging.DraftStagingError,
        match="collection exceeds target",
    ):

        prepare(
            environment,
            [first, second],
            target_total=1,
        )
@pytest.fixture
def staging_config(tmp_path):

    path = tmp_path / "expansion.json"

    path.write_text(
        '{"synthetic": true}',
        encoding="utf-8",
    )

    return path


@pytest.fixture
def allocation_plan(monkeypatch):

    from types import SimpleNamespace

    plan = SimpleNamespace(
        next_batch_size=1,
        next_batch_partitions={"golden": 1},
        next_batch_categories={
            "factual_correctness": 1
        },
        next_batch_difficulties={"medium": 1},
    )

    monkeypatch.setattr(
        staging,
        "load_expansion_config",
        lambda path: object(),
    )

    monkeypatch.setattr(
        staging,
        "build_expansion_plan",
        lambda registry, config: plan,
    )

    return plan


def test_correct_allocation_accepted(
    environment, staging_config, allocation_plan
):

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    result = staging.validate_staging_allocation(
        proposal,
        staging_config,
    )

    assert result["partitions"] == {"golden": 1}

    assert result["categories"] == {
        "factual_correctness": 1
    }

    assert result["difficulties"] == {"medium": 1}


@pytest.mark.parametrize(
    "field,value",
    [
        ("next_batch_partitions", {"holdout": 1}),
        (
            "next_batch_categories",
            {"hallucination": 1},
        ),
        ("next_batch_difficulties", {"hard": 1}),
    ],
)
def test_incorrect_allocation_rejected(
    environment,
    staging_config,
    allocation_plan,
    field,
    value,
):

    setattr(allocation_plan, field, value)

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    with pytest.raises(
        staging.DraftStagingError,
        match="Allocation mismatch",
    ):

        staging.validate_staging_allocation(
            proposal,
            staging_config,
        )


def test_incorrect_batch_size_rejected(
    environment, staging_config, allocation_plan
):

    allocation_plan.next_batch_size = 2

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    with pytest.raises(
        staging.DraftStagingError,
        match="Batch size does not match",
    ):

        staging.validate_staging_allocation(
            proposal,
            staging_config,
        )


def test_proposal_fingerprint_is_deterministic(
    environment, staging_config
):

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    first = staging.staging_proposal_fingerprint(
        proposal,
        staging_config,
    )

    second = staging.staging_proposal_fingerprint(
        proposal,
        staging_config,
    )

    assert first == second
    assert len(first) == 64


def test_changed_configuration_changes_fingerprint(
    environment, staging_config
):

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    first = staging.staging_proposal_fingerprint(
        proposal,
        staging_config,
    )

    staging_config.write_bytes(
        b'{"synthetic": false}'
    )

    second = staging.staging_proposal_fingerprint(
        proposal,
        staging_config,
    )

    assert first != second


def test_changed_candidate_changes_new_proposal_fingerprint(
    environment, staging_config
):

    candidate = create_candidate(environment)

    first = prepare(environment, [candidate])

    first_hash = staging.staging_proposal_fingerprint(
        first,
        staging_config,
    )

    candidate.write_bytes(
        candidate.read_bytes() + b"\n"
    )

    second = prepare(environment, [candidate])

    second_hash = staging.staging_proposal_fingerprint(
        second,
        staging_config,
    )

    assert first_hash != second_hash


def test_invalid_registry_preview_checksum_rejected(
    environment, staging_config
):

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    with pytest.raises(
        staging.DraftStagingError,
        match="Registry checksum differs",
    ):

        staging.apply_draft_staging(
            proposal,
            staging_config,
            expected_registry_sha256="0" * 64,
            expected_proposal_sha256="0" * 64,
        )


def test_invalid_proposal_preview_checksum_rejected(
    environment, staging_config
):

    candidate = create_candidate(environment)

    proposal = prepare(environment, [candidate])

    with pytest.raises(
        staging.DraftStagingError,
        match="Staging proposal differs",
    ):

        staging.apply_draft_staging(
            proposal,
            staging_config,
            expected_registry_sha256=(
                proposal.expected_sha256
            ),
            expected_proposal_sha256="0" * 64,
        )


def test_successful_draft_publication(
    environment, staging_config, allocation_plan
):

    _, registry = environment

    candidate = create_candidate(environment)

    original = json.loads(registry.read_bytes())

    proposal = prepare(environment, [candidate])

    result = staging.apply_draft_staging(
        proposal,
        staging_config,
        expected_registry_sha256=(
            proposal.expected_sha256
        ),
        expected_proposal_sha256=(
            staging.staging_proposal_fingerprint(
                proposal,
                staging_config,
            )
        ),
    )

    published = json.loads(registry.read_bytes())

    assert result["status"] == "staged"
    assert result["registry_modified"]

    assert published["active"] == original["active"]
    assert published["archived"] == original["archived"]

    assert published["drafts"]["golden"] == [
        "golden/batch_003_draft.json"
    ]

    assert not result["release_authorized"]

    assert result["backup_path"]


def test_repeated_publication_is_idempotent(
    environment, staging_config, allocation_plan
):

    root, registry = environment

    candidate = create_candidate(environment)

    def apply():

        proposal = prepare(
            environment,
            [candidate],
        )

        return staging.apply_draft_staging(
            proposal,
            staging_config,
            expected_registry_sha256=(
                proposal.expected_sha256
            ),
            expected_proposal_sha256=(
                staging.staging_proposal_fingerprint(
                    proposal,
                    staging_config,
                )
            ),
        )

    first = apply()

    before = registry.read_bytes()

    second = apply()

    assert first["status"] == "staged"
    assert second["status"] == "verified"

    assert not second["registry_modified"]
    assert registry.read_bytes() == before

    history = root / "registry_history"

    assert len(list(history.glob("registry_*.json"))) == 1


def test_wrong_partition_rejected(environment):

    candidate = create_candidate(
        environment,
        partition="golden",
    )

    records = json.loads(candidate.read_bytes())

    records[0]["partition"] = "holdout"

    candidate.write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    with pytest.raises(
        staging.DraftStagingError,
        match="partition mismatch",
    ):

        prepare(environment, [candidate])


def test_duplicate_case_id_rejected(environment):

    from alfred_pro.datasets.registry import RegistryError

    first = create_candidate(environment)

    second = create_candidate(
        environment,
        filename="batch_004_draft.json",
        input_prompt="Calculate 81 divided by 9.",
        reference_response="9",
    )

    with pytest.raises(
        RegistryError,
        match="Duplicate selected case ID",
    ):

        prepare(environment, [first, second])


def test_approved_candidate_rejected(environment):

    candidate = create_candidate(
        environment,
        review_status="approved",
        reviewer="Synthetic Reviewer",
    )

    with pytest.raises(
        staging.DraftStagingError,
        match="Only draft records",
    ):

        prepare(environment, [candidate])

def test_staging_cli_uses_actual_expansion_config(
    monkeypatch,
):
    import importlib.util

    from pathlib import Path
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[2]

    spec = importlib.util.spec_from_file_location(
        "stage_dataset_batch",
        root / "scripts" / "stage_dataset_batch.py",
    )

    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    config_path = (
        root / "configs" / "dataset_expansion.json"
    )

    config = cli.load_expansion_config(config_path)

    captured = {}

    def prepare(registry, candidates, **kwargs):

        captured.update(kwargs)

        return SimpleNamespace(
            changed=True,
            expected_sha256="a" * 64,
            active_cases=25,
            staged_cases=15,
            projected_cases=40,
            partition_counts={},
        )

    monkeypatch.setattr(
        cli,
        "prepare_draft_staging",
        prepare,
    )

    monkeypatch.setattr(
        cli,
        "validate_staging_allocation",
        lambda *args: {},
    )

    monkeypatch.setattr(
        cli,
        "staging_proposal_fingerprint",
        lambda *args: "b" * 64,
    )

    args = cli.build_parser().parse_args([
        "--candidate", "synthetic_draft.json",
        "--config", str(config_path),
        "--preview",
        "--json",
    ])

    result = cli.execute(args)

    assert captured["target_total"] == (
        config.target_total_cases
    )

    assert captured["max_batch_size"] == (
        config.max_batch_size
    )

    assert result["status"] == "preview"

    assert not result["registry_modified"]
    assert not result["release_authorized"]