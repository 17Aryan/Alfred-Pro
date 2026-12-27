"""Tests for review workflow orchestration."""

import json

from pathlib import Path

import pytest

from alfred_pro.datasets import review_workflow as workflow

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.leakage import LeakageConfig
from alfred_pro.datasets.review_store import (
    read_json_artifact,
)
from alfred_pro.datasets import screening_provenance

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


def write_dataset(path, cases):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps([
            case.model_dump(mode="json")
            for case in cases
        ]),
        encoding="utf-8",
    )


@pytest.fixture
def environment(tmp_path, monkeypatch):

    registry = tmp_path / "registry.json"

    registry.write_text(
        "{}",
        encoding="utf-8",
    )

    active = tmp_path / "active.json"

    candidate = tmp_path / "candidate.json"

    write_dataset(
        active,
        [
            make_case(
                test_case_id="AP-HOLD-001",
                partition="holdout",
                input_prompt="What does HTTP 403 mean?",
                reference_response="Forbidden",
                review_status="approved",
                reviewer="Historical Reviewer",
            )
        ],
    )

    write_dataset(
        candidate,
        [make_case()],
    )

    monkeypatch.setattr(
        workflow,
        "registered_paths",
        lambda *args, **kwargs: [active],
    )

    config = LeakageConfig.model_validate({
        "schema_version": "1.0.0",
        "lexical_threshold": 0.85,
        "semantic_threshold": 0.90,
        "semantic_enabled": False,
        "compare_within_partition": True,
        "embedding_model": "nomic-embed-text",
        "ollama_base_url": (
            "http://127.0.0.1:11434"
        ),
        "timeout_seconds": 60,
    })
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
    
    return {
        "registry_path": registry,
        "candidate_paths": [candidate],
        "output_root": tmp_path / "reviews",
        "batch_name": "batch_test_001",
        "reviewer": "Synthetic Test Reviewer",
        "config": config,
    }


def run(environment, **changes):

    arguments = dict(environment)

    arguments.update(changes)

    return workflow.execute_review_workflow(
        **arguments
    )


def test_preview_creates_no_artifacts(environment):

    result = run(environment)

    assert result.mode == "preview"
    assert result.review_package_status == "planned"
    assert result.adjudication_status == "planned"

    assert not environment["output_root"].exists()


def test_preview_includes_registered_collection(
    environment,
):

    result = run(environment)

    assert result.candidate_cases == 1
    assert result.screening_cases == 2
    assert result.compared_pairs == 1


def test_apply_creates_both_artifacts(environment):

    result = run(environment, mode="apply")

    assert result.review_package_status == "created"
    assert result.adjudication_status == "created"

    assert Path(result.review_package_path).is_file()
    assert Path(result.adjudication_path).is_file()


def test_repeated_apply_is_idempotent(environment):

    run(environment, mode="apply")

    result = run(environment, mode="apply")

    assert result.review_package_status == "verified"
    assert result.adjudication_status == "verified"


def test_validate_existing_artifacts(environment):

    run(environment, mode="apply")

    result = run(environment, mode="validate")

    assert result.review_package_status == "verified"
    assert result.adjudication_status == "verified"


def test_validate_missing_artifacts_rejected(
    environment,
):

    with pytest.raises(
        workflow.ReviewWorkflowError,
        match="Both review artifacts",
    ):
        run(environment, mode="validate")


def test_pending_reviews_do_not_authorize_release(
    environment,
):

    result = run(environment, mode="apply")

    assert result.review_counts == {"pending": 1}
    assert not result.human_validation_complete
    assert not result.release_authorized


def test_registry_preserved(environment):

    path = environment["registry_path"]

    original = path.read_bytes()

    run(environment, mode="apply")

    assert path.read_bytes() == original


def test_candidate_preserved(environment):

    path = environment["candidate_paths"][0]

    original = path.read_bytes()

    run(environment, mode="apply")

    assert path.read_bytes() == original


def test_duplicate_candidate_paths_rejected(
    environment,
):

    candidate = environment["candidate_paths"][0]

    with pytest.raises(
        workflow.ReviewWorkflowError,
        match="Duplicate candidate dataset paths",
    ):
        run(
            environment,
            candidate_paths=[candidate, candidate],
        )


def test_registered_candidate_not_loaded_twice(
    environment, monkeypatch
):

    candidate = environment["candidate_paths"][0]

    monkeypatch.setattr(
        workflow,
        "registered_paths",
        lambda *args, **kwargs: [candidate],
    )

    result = run(environment)

    assert result.candidate_cases == 1
    assert result.screening_cases == 1


def test_approved_candidate_rejected(environment):

    candidate = environment["candidate_paths"][0]

    write_dataset(
        candidate,
        [
            make_case(
                review_status="approved",
                reviewer="Historical Reviewer",
            )
        ],
    )

    with pytest.raises(
        workflow.ReviewWorkflowError,
        match="unreviewed drafts",
    ):
        run(environment)


def test_empty_candidate_list_rejected(environment):

    with pytest.raises(
        workflow.ReviewWorkflowError,
        match="candidate dataset is required",
    ):
        run(environment, candidate_paths=[])


def test_invalid_batch_name_rejected(environment):

    with pytest.raises(
        workflow.ReviewWorkflowError,
        match="Invalid batch name",
    ):
        run(environment, batch_name="../unsafe")


def test_blank_reviewer_rejected(environment):

    with pytest.raises(
        workflow.ReviewWorkflowError,
        match="Reviewer is required",
    ):
        run(environment, reviewer="   ")


def test_invalid_mode_rejected(environment):

    with pytest.raises(
        workflow.ReviewWorkflowError,
        match="Unsupported workflow mode",
    ):
        run(environment, mode="unsupported")


def test_existing_human_approval_preserved(
    environment,
):

    result = run(environment, mode="apply")

    path = Path(result.review_package_path)

    payload = read_json_artifact(path)

    # Synthetic approval for isolated testing only.
    payload["reviews"]["decisions"][0][
        "decision"
    ] = "approved"

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    original = path.read_bytes()

    result = run(environment, mode="apply")

    assert result.review_counts == {"approved": 1}
    assert path.read_bytes() == original
    assert not result.release_authorized


def test_corrupted_second_artifact_blocks_publication(
    environment,
):

    root = environment["output_root"]

    root.mkdir()

    path = (
        root
        / "batch_test_001_adjudications.json"
    )

    path.write_bytes(b"")

    with pytest.raises(Exception):
        run(environment, mode="apply")

    assert path.read_bytes() == b""

    assert not (
        root
        / "batch_test_001_review_package.json"
    ).exists()


def test_changed_candidate_invalidates_review(
    environment,
):

    result = run(environment, mode="apply")

    package_path = Path(result.review_package_path)

    original = package_path.read_bytes()

    write_dataset(
        environment["candidate_paths"][0],
        [
            make_case(
                reference_response="Modified answer"
            )
        ],
    )

    with pytest.raises(Exception):
        run(environment, mode="validate")

    assert package_path.read_bytes() == original


def test_result_is_json_serializable(environment):

    result = run(environment)

    restored = json.loads(
        json.dumps(result.to_dict())
    )

    assert restored["candidate_cases"] == 1
    assert restored["registry_modified"] is False
    assert restored["release_authorized"] is False


def test_semantic_provider_integration(environment):

    class SyntheticProvider:

        def embed(self, texts):
            return [
                [1.0, 0.0]
                for _ in texts
            ]

    config = environment["config"].model_copy(
        update={"semantic_enabled": True}
    )

    result = run(
        environment,
        config=config,
        provider=SyntheticProvider(),
    )

    assert result.semantic_enabled
    assert result.leakage_findings == 1


def test_completed_human_decisions_not_release_authority(
    environment,
):

    result = run(environment, mode="apply")

    package_path = Path(result.review_package_path)

    adjudication_path = Path(
        result.adjudication_path
    )

    package = read_json_artifact(package_path)

    adjudications = read_json_artifact(
        adjudication_path
    )

    # Synthetic decisions only.
    for item in package["reviews"]["decisions"]:
        item["decision"] = "approved"

    for item in adjudications["decisions"]:

        item["decision"] = "distinct_cases"

        item["rationale"] = (
            "Synthetic test: different HTTP status codes."
        )

    package_path.write_text(
        json.dumps(package),
        encoding="utf-8",
    )

    adjudication_path.write_text(
        json.dumps(adjudications),
        encoding="utf-8",
    )

    result = run(environment, mode="validate")

    assert result.human_validation_complete
    assert not result.release_authorized
