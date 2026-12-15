"""Tests for JSON and JSONL dataset loading."""

import json

import pytest

from alfred_pro.datasets.loader import (
    DatasetLoadError,
    load_dataset,
)


@pytest.fixture
def valid_record():
    return {
        "test_case_id": "AP-FACT-001",
        "input_prompt": "What is the capital of France?",
        "reference_response": "Paris",
        "evaluation_criteria": ["Correct capital"],
        "applicable_evaluators": ["exact_match"],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic example",
    }


def test_load_json_object(tmp_path, valid_record):
    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps(valid_record),
        encoding="utf-8",
    )

    cases = load_dataset(path)

    assert len(cases) == 1
    assert cases[0].test_case_id == "AP-FACT-001"


def test_load_json_array(tmp_path, valid_record):
    second = valid_record.copy()
    second["test_case_id"] = "AP-FACT-002"

    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps([valid_record, second]),
        encoding="utf-8",
    )

    cases = load_dataset(path)

    assert len(cases) == 2


def test_load_jsonl(tmp_path, valid_record):
    second = valid_record.copy()
    second["test_case_id"] = "AP-FACT-002"

    path = tmp_path / "dataset.jsonl"
    path.write_text(
        json.dumps(valid_record)
        + "\n"
        + json.dumps(second)
        + "\n",
        encoding="utf-8",
    )

    cases = load_dataset(path)

    assert len(cases) == 2


def test_missing_dataset_file(tmp_path):
    with pytest.raises(DatasetLoadError):
        load_dataset(tmp_path / "missing.json")


def test_invalid_json(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("{invalid json}", encoding="utf-8")

    with pytest.raises(DatasetLoadError):
        load_dataset(path)


def test_invalid_schema_record(tmp_path, valid_record):
    valid_record["severity"] = "extreme"

    path = tmp_path / "invalid.json"
    path.write_text(
        json.dumps(valid_record),
        encoding="utf-8",
    )

    with pytest.raises(DatasetLoadError):
        load_dataset(path)


def test_empty_dataset(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(DatasetLoadError):
        load_dataset(path)


def test_unsupported_extension(tmp_path):
    path = tmp_path / "dataset.txt"
    path.write_text("example", encoding="utf-8")

    with pytest.raises(DatasetLoadError):
        load_dataset(path)
