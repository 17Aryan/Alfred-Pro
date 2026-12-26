"""Tests for reusable evaluation dataset generation."""

import json

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from alfred_pro.datasets import generation
from alfred_pro.datasets.loader import load_dataset
from alfred_pro.datasets.schema import DatasetPartition


def make_scenario(**changes):

    scenario = {
        "scenario_key": "arithmetic_basic",
        "input_prompt": "What is 8 multiplied by 7?",
        "reference_response": "56",
        "evaluation_criteria": ["Correct answer"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "source": "Synthetic test fixture",
        "partition": "golden",
    }

    scenario.update(changes)

    return scenario


def make_catalog(scenarios=None):

    if scenarios is None:
        scenarios = [make_scenario()]

    return generation.ScenarioCatalog(
        batch_name="batch_test_001",
        dataset_version="1.0.0",
        scenarios=scenarios,
    )


def make_cases(scenarios=None):

    return generation.build_draft_cases(
        make_catalog(scenarios)
    )


@pytest.fixture
def plan():

    return SimpleNamespace(
        next_batch_size=1,
        next_batch_partitions={
            "golden": 1,
            "calibration": 0,
            "holdout": 0,
        },
        next_batch_categories={
            "factual_correctness": 1,
        },
        next_batch_difficulties={
            "easy": 1,
        },
    )


@pytest.fixture
def generation_environment(
    tmp_path,
    monkeypatch,
):

    registry = tmp_path / "registry.json"

    registry.write_text(
        "{}",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        generation,
        "registered_paths",
        lambda *args, **kwargs: [],
    )

    return registry


def test_valid_scenario_catalog():

    catalog = make_catalog()

    assert catalog.scenarios


def test_invalid_batch_name_rejected():

    with pytest.raises(ValidationError):

        generation.ScenarioCatalog(
            batch_name="../unsafe",
            dataset_version="1.0.0",
            scenarios=[make_scenario()],
        )


def test_empty_catalog_rejected():

    with pytest.raises(ValidationError):
        make_catalog([])


def test_catalog_loading(tmp_path):

    path = tmp_path / "catalog.json"

    path.write_text(
        make_catalog().model_dump_json(),
        encoding="utf-8",
    )

    restored = generation.load_scenario_catalog(
        path
    )

    assert restored == make_catalog()


def test_invalid_catalog_file_rejected(tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text(
        "",
        encoding="utf-8",
    )

    with pytest.raises(
        generation.DatasetGenerationError
    ):
        generation.load_scenario_catalog(path)


def test_case_id_is_deterministic():

    first = generation.generate_case_id(
        "batch_003",
        "golden",
        "arithmetic",
    )

    second = generation.generate_case_id(
        "batch_003",
        "golden",
        "arithmetic",
    )

    assert first == second


def test_case_id_changes_with_partition():

    first = generation.generate_case_id(
        "batch_003",
        "golden",
        "arithmetic",
    )

    second = generation.generate_case_id(
        "batch_003",
        "holdout",
        "arithmetic",
    )

    assert first != second


def test_case_id_changes_with_batch():

    first = generation.generate_case_id(
        "batch_003",
        "golden",
        "arithmetic",
    )

    second = generation.generate_case_id(
        "batch_004",
        "golden",
        "arithmetic",
    )

    assert first != second


def test_duplicate_scenario_keys_rejected():

    with pytest.raises(
        generation.DatasetGenerationError,
        match="Duplicate scenario key",
    ):

        make_cases([
            make_scenario(),
            make_scenario(),
        ])


def test_generated_cases_are_drafts():

    cases = make_cases()

    assert all(
        case.review_status.value == "draft"
        and case.reviewer is None
        for case in cases
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("review_status", "approved"),
        ("reviewer", "Fake Reviewer"),
        ("test_case_id", "AP-FAKE-001"),
        ("dataset_version", "2.0.0"),
    ],
)
def test_protected_fields_rejected(field, value):

    with pytest.raises(
        generation.DatasetGenerationError,
        match="protected fields",
    ):

        make_cases([
            make_scenario(**{field: value})
        ])


def test_unknown_scenario_field_rejected():

    with pytest.raises(
        generation.DatasetGenerationError,
        match="Unsupported scenario fields",
    ):

        make_cases([
            make_scenario(
                unknown_field="unexpected"
            )
        ])


def test_invalid_category_rejected():

    with pytest.raises(
        generation.DatasetGenerationError,
        match="schema validation",
    ):

        make_cases([
            make_scenario(category="unknown")
        ])


def test_valid_batch_distribution(plan):

    generation.validate_batch_distribution(
        make_cases(),
        plan,
    )


def test_batch_size_mismatch_rejected(plan):

    plan.next_batch_size = 2

    with pytest.raises(
        generation.DatasetGenerationError,
        match="Batch size mismatch",
    ):

        generation.validate_batch_distribution(
            make_cases(),
            plan,
        )


def test_partition_distribution_mismatch(plan):

    plan.next_batch_partitions = {
        "holdout": 1
    }

    with pytest.raises(
        generation.DatasetGenerationError,
        match="partition distribution mismatch",
    ):

        generation.validate_batch_distribution(
            make_cases(),
            plan,
        )


def test_category_distribution_mismatch(plan):

    plan.next_batch_categories = {
        "agent": 1
    }

    with pytest.raises(
        generation.DatasetGenerationError,
        match="category distribution mismatch",
    ):

        generation.validate_batch_distribution(
            make_cases(),
            plan,
        )


def test_difficulty_distribution_mismatch(plan):

    plan.next_batch_difficulties = {
        "hard": 1
    }

    with pytest.raises(
        generation.DatasetGenerationError,
        match="difficulty distribution mismatch",
    ):

        generation.validate_batch_distribution(
            make_cases(),
            plan,
        )


def test_duplicate_existing_case_id_rejected():

    cases = make_cases()

    with pytest.raises(
        generation.DatasetGenerationError,
        match="Duplicate case IDs",
    ):

        generation.validate_generation_collection(
            cases,
            cases,
        )


def test_duplicate_input_rejected():

    existing = make_cases()

    new = make_cases([
        make_scenario(
            scenario_key="duplicate_input"
        )
    ])

    with pytest.raises(
        generation.DatasetGenerationError,
        match="Duplicate evaluation input",
    ):

        generation.validate_generation_collection(
            existing,
            new,
        )


def test_cross_partition_leakage_rejected():

    existing = make_cases()

    new = make_cases([
        make_scenario(
            scenario_key="holdout_duplicate",
            partition="holdout",
        )
    ])

    with pytest.raises(
        generation.DatasetGenerationError,
        match="Cross-partition leakage",
    ):

        generation.validate_generation_collection(
            existing,
            new,
        )


def test_save_draft_batch(tmp_path):

    cases = make_cases()

    path = tmp_path / "draft.json"

    status = generation.save_draft_batch(
        path,
        cases,
    )

    assert status == "created"
    assert load_dataset(path) == cases


def test_existing_batch_is_verified(tmp_path):

    cases = make_cases()

    path = tmp_path / "draft.json"

    generation.save_draft_batch(path, cases)

    original = path.read_bytes()

    status = generation.save_draft_batch(
        path,
        cases,
    )

    assert status == "verified"
    assert path.read_bytes() == original


def test_empty_existing_file_not_overwritten(tmp_path):

    path = tmp_path / "draft.json"

    path.touch()

    with pytest.raises(
        generation.DatasetGenerationError
    ):

        generation.save_draft_batch(
            path,
            make_cases(),
        )

    assert path.read_bytes() == b""


def test_conflicting_batch_not_overwritten(tmp_path):

    path = tmp_path / "draft.json"

    path.write_text(
        "[]",
        encoding="utf-8",
    )

    original = path.read_bytes()

    with pytest.raises(
        generation.DatasetGenerationError
    ):

        generation.save_draft_batch(
            path,
            make_cases(),
        )

    assert path.read_bytes() == original


def test_temporary_files_cleaned(tmp_path):

    generation.save_draft_batch(
        tmp_path / "draft.json",
        make_cases(),
    )

    assert not list(
        tmp_path.glob("*.tmp")
    )


def test_preview_creates_no_files(
    generation_environment,
    plan,
):

    registry = generation_environment

    result = generation.generate_dataset_batch(
        registry,
        make_catalog(),
        plan,
    )

    assert result.statuses["golden"] == "planned"

    assert not (
        registry.parent / "golden"
    ).exists()


def test_apply_generates_draft(
    generation_environment,
    plan,
):

    registry = generation_environment

    result = generation.generate_dataset_batch(
        registry,
        make_catalog(),
        plan,
        preview=False,
    )

    assert result.statuses["golden"] == "created"

    assert (
        registry.parent
        / "golden"
        / "batch_test_001_draft.json"
    ).is_file()


def test_repeated_generation_is_idempotent(
    generation_environment,
    plan,
):

    registry = generation_environment

    first = generation.generate_dataset_batch(
        registry,
        make_catalog(),
        plan,
        preview=False,
    )

    second = generation.generate_dataset_batch(
        registry,
        make_catalog(),
        plan,
        preview=False,
    )

    assert first.statuses["golden"] == "created"
    assert second.statuses["golden"] == "verified"


def test_generation_preserves_registry(
    generation_environment,
    plan,
):

    registry = generation_environment

    original = registry.read_bytes()

    generation.generate_dataset_batch(
        registry,
        make_catalog(),
        plan,
        preview=False,
    )

    assert registry.read_bytes() == original


def test_generation_result_is_serializable(
    generation_environment,
    plan,
):

    result = generation.generate_dataset_batch(
        generation_environment,
        make_catalog(),
        plan,
    )

    restored = json.loads(
        json.dumps(result.to_dict())
    )

    assert restored["total_cases"] == 1
    assert restored["registry_modified"] is False


def test_registered_batch_cannot_be_regenerated(
    generation_environment,
    plan,
    monkeypatch,
):

    registry = generation_environment

    output = (
        registry.parent
        / "golden"
        / "batch_test_001_draft.json"
    )

    monkeypatch.setattr(
        generation,
        "registered_paths",
        lambda *args, **kwargs: [output],
    )

    with pytest.raises(
        generation.DatasetGenerationError,
        match="already registered",
    ):

        generation.generate_dataset_batch(
            registry,
            make_catalog(),
            plan,
        )

@pytest.mark.parametrize(
    "partition",
    [item.value for item in DatasetPartition],
)
def test_generated_id_matches_schema(partition):
    """Validate generated IDs through the actual schema."""

    cases = make_cases([
        make_scenario(partition=partition)
    ])

    assert len(cases) == 1
    assert cases[0].partition.value == partition

    suffix = cases[0].test_case_id.rsplit("-", 1)[-1]

    assert suffix.isascii()
    assert suffix.isdigit()


def test_generated_ids_are_unique_across_scenarios():
    """Check uniqueness across a representative batch."""

    ids = {
        generation.generate_case_id(
            "batch_test_scale",
            "golden",
            f"scenario_{index}",
        )
        for index in range(1000)
    }

    assert len(ids) == 1000


def test_invalid_scenario_key_rejected():
    """Reject unsupported scenario identifiers."""

    with pytest.raises(
        generation.DatasetGenerationError,
        match="Invalid scenario key",
    ):
        generation.generate_case_id(
            "batch_test_001",
            "golden",
            "../invalid",
        )


def test_unsupported_partition_rejected():
    """Reject unsupported dataset partitions."""

    with pytest.raises(
        generation.DatasetGenerationError,
        match="Unsupported partition",
    ):
        generation.generate_case_id(
            "batch_test_001",
            "unknown",
            "scenario_001",
        )
