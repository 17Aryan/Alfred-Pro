"""Tests for configuration-driven dataset expansion."""

import json
from pathlib import Path
from types import SimpleNamespace
from alfred_pro.datasets.schema import (
    Category,
    DatasetPartition,
    ReviewStatus,
)

import pytest
from pydantic import ValidationError

from alfred_pro.datasets import expansion
from alfred_pro.datasets.schema import ReviewStatus


def config_data():
    return {
        "schema_version": "1.0.0",
        "target_total_cases": 100,
        "max_batch_size": 15,
        "partition_targets": {
            "golden": 60,
            "calibration": 20,
            "holdout": 20,
        },
        "category_targets": {
            "factual_correctness": 15,
            "rag_groundedness": 15,
            "hallucination": 15,
            "safety": 15,
            "structured_output": 10,
            "multi_turn": 10,
            "edge_case": 10,
            "agent": 10,
        },
        "difficulty_targets": {
            "easy": 25,
            "medium": 45,
            "hard": 30,
        },
    }



@pytest.fixture
def config():
    return expansion.ExpansionConfig.model_validate(
        config_data()
    )


def test_valid_expansion_config(config):

    assert config.target_total_cases == 100
    assert config.max_batch_size == 15


def test_invalid_partition_total():

    data = config_data()
    data["partition_targets"]["golden"] = 50

    with pytest.raises(ValidationError):
        expansion.ExpansionConfig.model_validate(data)


def test_invalid_category_total():

    data = config_data()
    data["category_targets"]["safety"] = 5

    with pytest.raises(ValidationError):
        expansion.ExpansionConfig.model_validate(data)


def test_invalid_difficulty_total():

    data = config_data()
    data["difficulty_targets"]["hard"] = 10

    with pytest.raises(ValidationError):
        expansion.ExpansionConfig.model_validate(data)


def test_unsupported_category():

    data = config_data()

    count = data["category_targets"].pop("safety")
    data["category_targets"]["unknown"] = count

    with pytest.raises(ValidationError):
        expansion.ExpansionConfig.model_validate(data)


def test_negative_target():

    data = config_data()

    data["partition_targets"]["golden"] = 110
    data["partition_targets"]["holdout"] = -30

    with pytest.raises(ValidationError):
        expansion.ExpansionConfig.model_validate(data)


def test_invalid_batch_size():

    data = config_data()
    data["max_batch_size"] = 0

    with pytest.raises(ValidationError):
        expansion.ExpansionConfig.model_validate(data)


def test_batch_size_exceeds_target():

    data = config_data()
    data["max_batch_size"] = 101

    with pytest.raises(ValidationError):
        expansion.ExpansionConfig.model_validate(data)


def test_load_config(tmp_path):

    path = tmp_path / "expansion.json"

    path.write_text(
        json.dumps(config_data()),
        encoding="utf-8",
    )

    config = expansion.load_expansion_config(path)

    assert config.target_total_cases == 100


def test_invalid_config_file(tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text(
        "",
        encoding="utf-8",
    )

    with pytest.raises(
        expansion.DatasetExpansionError
    ):
        expansion.load_expansion_config(path)


def test_coverage_gap_calculation():

    coverage = expansion.calculate_coverage(
        {"golden": 17},
        {"golden": 60},
    )

    assert coverage["golden"].remaining == 43
    assert coverage["golden"].surplus == 0


def test_coverage_surplus_calculation():

    coverage = expansion.calculate_coverage(
        {"golden": 65},
        {"golden": 60},
    )

    assert coverage["golden"].remaining == 0
    assert coverage["golden"].surplus == 5


def test_proportional_batch_allocation():

    coverage = expansion.calculate_coverage(
        {
            "golden": 17,
            "calibration": 4,
            "holdout": 4,
        },
        {
            "golden": 60,
            "calibration": 20,
            "holdout": 20,
        },
    )

    result = expansion.allocate_batch(
        coverage,
        15,
    )

    assert sum(result.values()) == 15

    assert result == {
        "golden": 9,
        "calibration": 3,
        "holdout": 3,
    }


def test_zero_batch_allocation():

    coverage = expansion.calculate_coverage(
        {"golden": 60},
        {"golden": 60},
    )

    result = expansion.allocate_batch(
        coverage,
        0,
    )

    assert result == {"golden": 0}


def test_batch_cannot_exceed_deficit():

    coverage = expansion.calculate_coverage(
        {"golden": 58},
        {"golden": 60},
    )

    with pytest.raises(
        expansion.DatasetExpansionError
    ):
        expansion.allocate_batch(
            coverage,
            3,
        )


def test_batch_allocation_is_deterministic():

    coverage = expansion.calculate_coverage(
        {"golden": 10, "holdout": 2},
        {"golden": 60, "holdout": 20},
    )

    first = expansion.allocate_batch(
        coverage,
        15,
    )

    second = expansion.allocate_batch(
        coverage,
        15,
    )

    assert first == second


def make_case(case_id, draft=False):

    return SimpleNamespace(
        test_case_id=case_id,
        partition=SimpleNamespace(value="golden"),
        category=SimpleNamespace(
            value="factual_correctness"
        ),
        difficulty=SimpleNamespace(value="easy"),
        review_status=(
            ReviewStatus.DRAFT
            if draft
            else ReviewStatus.APPROVED
        ),
        reviewer=None if draft else "Test Reviewer",
    )


@pytest.fixture
def mock_collection(tmp_path, monkeypatch):

    active = tmp_path / "approved.json"
    draft = tmp_path / "draft.json"

    active_cases = [
        make_case("AP-FACT-001"),
        make_case("AP-FACT-002"),
    ]

    draft_cases = [
        make_case("AP-FACT-003", draft=True),
    ]

    def mock_paths(path, include_drafts=False):

        if include_drafts:
            return [active, draft]

        return [active]

    def mock_load(path):

        if Path(path) == active:
            return active_cases

        return draft_cases

    monkeypatch.setattr(
        expansion,
        "registered_paths",
        mock_paths,
    )

    monkeypatch.setattr(
        expansion,
        "load_dataset",
        mock_load,
    )

    monkeypatch.setattr(
        expansion,
        "validate_partitions",
        lambda cases: SimpleNamespace(
            is_valid=True,
            leakage_issues=[],
        ),
    )

    return active_cases, draft_cases


def test_planner_accounts_for_staged_drafts(
    config,
    mock_collection,
):

    plan = expansion.build_expansion_plan(
        "registry.json",
        config,
    )

    assert plan.current_active == 2
    assert plan.staged_drafts == 1
    assert plan.projected_total == 3
    assert plan.remaining_to_approve == 98
    assert plan.remaining_to_generate == 97
    assert plan.next_batch_size == 15


def test_planner_rejects_duplicate_ids(
    config,
    mock_collection,
):

    active, drafts = mock_collection

    drafts[0].test_case_id = (
        active[0].test_case_id
    )

    with pytest.raises(
        expansion.DatasetExpansionError,
        match="Duplicate case IDs",
    ):
        expansion.build_expansion_plan(
            "registry.json",
            config,
        )


def test_planner_rejects_unapproved_active_cases(
    config,
    mock_collection,
):

    active, _ = mock_collection

    active[0].review_status = ReviewStatus.DRAFT

    with pytest.raises(
        expansion.DatasetExpansionError,
        match="unapproved",
    ):
        expansion.build_expansion_plan(
            "registry.json",
            config,
        )


def test_planner_rejects_partition_leakage(
    config,
    mock_collection,
    monkeypatch,
):

    monkeypatch.setattr(
        expansion,
        "validate_partitions",
        lambda cases: SimpleNamespace(
            is_valid=False,
            leakage_issues=["Duplicate input"],
        ),
    )

    with pytest.raises(
        expansion.DatasetExpansionError,
        match="Partition leakage",
    ):
        expansion.build_expansion_plan(
            "registry.json",
            config,
        )


def test_expansion_plan_is_json_serializable(
    config,
    mock_collection,
):

    plan = expansion.build_expansion_plan(
        "registry.json",
        config,
    )

    restored = json.loads(
        json.dumps(plan.to_dict())
    )

    assert restored["projected_total"] == 3
    assert restored["next_batch_size"] == 15

def test_category_targets_match_schema():
    data = config_data()

    expected = {
        category.value
        for category in Category
    }

    actual = set(data["category_targets"])

    assert actual == expected, (
        f"Missing categories: {expected - actual}; "
        f"Unexpected categories: {actual - expected}"
    )


def test_partition_targets_match_schema():
    data = config_data()

    expected = {
        partition.value
        for partition in DatasetPartition
    }

    actual = set(data["partition_targets"])

    assert actual == expected


def test_missing_category_is_rejected():
    data = config_data()

    # Preserve the total so this test specifically
    # validates missing category detection.
    removed = data["category_targets"].pop("agent")

    data["category_targets"][
        "factual_correctness"
    ] += removed

    with pytest.raises(
        ValidationError,
        match="unsupported or missing keys",
    ):
        expansion.ExpansionConfig.model_validate(data)


def test_actual_project_expansion_config():
    root = Path(__file__).resolve().parents[2]

    path = (
        root / "configs" / "dataset_expansion.json"
    )

    config = expansion.load_expansion_config(path)

    assert set(config.category_targets) == {
        category.value
        for category in Category
    }

    assert sum(
        config.category_targets.values()
    ) == config.target_total_cases
