"""Tests for dataset leakage screening."""

import json

import pytest
from pydantic import ValidationError

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.leakage import (
    LeakageConfig,
    LeakageDetectionError,
    detect_dataset_leakage,
    load_leakage_config,
    extract_comparison_text,
)


def make_case(
    case_id="AP-FACT-001",
    prompt="What is HTTP status 404?",
    partition="golden",
):

    return GoldenTestCase.model_validate({
        "test_case_id": case_id,
        "input_prompt": prompt,
        "reference_response": "Not found",
        "evaluation_criteria": [
            "Provide the correct answer"
        ],
        "applicable_evaluators": [
            "exact_match"
        ],
        "category": "factual_correctness",
        "severity": "medium",
        "difficulty": "easy",
        "expected_behavior": "Answer correctly",
        "dataset_version": "1.0.0",
        "source": "Synthetic test fixture",
        "partition": partition,
        "review_status": "draft",
        "reviewer": None,
    })


def config_data(**changes):

    data = {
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
    }

    data.update(changes)

    return data


def make_config(**changes):

    return LeakageConfig.model_validate(
        config_data(**changes)
    )


class SyntheticEmbeddingProvider:

    def __init__(self, vectors):

        self.vectors = vectors
        self.calls = 0

    def embed(self, texts):

        self.calls += 1

        return self.vectors


def test_valid_configuration():

    config = make_config()

    assert not config.semantic_enabled


@pytest.mark.parametrize(
    "changes",
    [
        {"lexical_threshold": 1.5},
        {"semantic_threshold": -0.1},
        {"timeout_seconds": 0},
        {"schema_version": "99.0.0"},
    ],
)
def test_invalid_configuration(changes):

    with pytest.raises(ValidationError):

        make_config(**changes)


def test_configuration_file_loading(tmp_path):

    path = tmp_path / "config.json"

    path.write_text(
        json.dumps(config_data()),
        encoding="utf-8",
    )

    assert load_leakage_config(path) == (
        make_config()
    )


def test_invalid_configuration_file(tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text("", encoding="utf-8")

    with pytest.raises(
        LeakageDetectionError
    ):
        load_leakage_config(path)


def test_normalized_duplicate_detected():

    cases = [
        make_case(),
        make_case(
            "AP-HOLD-001",
            "  WHAT IS HTTP STATUS 404? ",
            "holdout",
        ),
    ]

    report = detect_dataset_leakage(
        cases, make_config()
    )

    assert report.review_required
    assert report.cross_partition_findings == 1

    assert "normalized_exact" in (
        report.findings[0].detection_methods
    )


def test_lexical_similarity_detected():

    cases = [
        make_case(),
        make_case(
            "AP-FACT-002",
            "What is HTTP status 404",
        ),
    ]

    report = detect_dataset_leakage(
        cases, make_config()
    )

    assert "lexical" in (
        report.findings[0].detection_methods
    )


def test_unrelated_inputs_not_flagged():

    cases = [
        make_case(),
        make_case(
            "AP-FACT-002",
            "Describe photosynthesis in plants",
        ),
    ]

    report = detect_dataset_leakage(
        cases, make_config()
    )

    assert not report.review_required


def test_cross_partition_severity():

    cases = [
        make_case(),
        make_case(
            "AP-HOLD-001",
            partition="holdout",
        ),
    ]

    report = detect_dataset_leakage(
        cases, make_config()
    )

    assert report.findings[0].severity == "high"


def test_same_partition_severity():

    cases = [
        make_case(),
        make_case("AP-FACT-002"),
    ]

    report = detect_dataset_leakage(
        cases, make_config()
    )

    assert report.findings[0].severity == "medium"


def test_same_partition_comparison_disabled():

    cases = [
        make_case(),
        make_case("AP-FACT-002"),
    ]

    report = detect_dataset_leakage(
        cases,
        make_config(
            compare_within_partition=False
        ),
    )

    assert report.compared_pairs == 0
    assert not report.findings


def test_unique_pair_count():

    cases = [
        make_case(
            f"AP-FACT-{index:03d}",
            f"Question number {index}",
        )
        for index in range(1, 6)
    ]

    report = detect_dataset_leakage(
        cases, make_config()
    )

    expected = len(cases) * (
        len(cases) - 1
    ) // 2

    assert report.compared_pairs == expected


def test_duplicate_case_ids_rejected():

    with pytest.raises(
        LeakageDetectionError,
        match="Duplicate case IDs",
    ):
        detect_dataset_leakage(
            [make_case(), make_case()],
            make_config(),
        )


def test_semantic_provider_required():

    with pytest.raises(
        LeakageDetectionError,
        match="embedding provider",
    ):
        detect_dataset_leakage(
            [make_case()],
            make_config(
                semantic_enabled=True
            ),
        )


def test_semantic_paraphrase_detected():

    cases = [
        make_case(),
        make_case(
            "AP-HOLD-001",
            "Explain the resource not found response",
            "holdout",
        ),
    ]

    provider = SyntheticEmbeddingProvider([
        [1.0, 0.0],
        [0.99, 0.01],
    ])

    report = detect_dataset_leakage(
        cases,
        make_config(
            semantic_enabled=True
        ),
        provider=provider,
    )

    assert "semantic" in (
        report.findings[0].detection_methods
    )

    assert report.cross_partition_findings == 1


def test_embeddings_calculated_once():

    cases = [
        make_case(),
        make_case("AP-FACT-002"),
        make_case("AP-FACT-003"),
    ]

    provider = SyntheticEmbeddingProvider([
        [1.0, 0.0],
        [0.9, 0.1],
        [0.8, 0.2],
    ])

    detect_dataset_leakage(
        cases,
        make_config(
            semantic_enabled=True
        ),
        provider=provider,
    )

    assert provider.calls == 1


def test_invalid_embedding_count_rejected():

    cases = [
        make_case(),
        make_case("AP-FACT-002"),
    ]

    provider = SyntheticEmbeddingProvider([
        [1.0, 0.0]
    ])

    with pytest.raises(
        LeakageDetectionError,
        match="count mismatch",
    ):
        detect_dataset_leakage(
            cases,
            make_config(
                semantic_enabled=True
            ),
            provider=provider,
        )


def test_semantic_disabled_does_not_call_provider():

    provider = SyntheticEmbeddingProvider([])

    detect_dataset_leakage(
        [make_case(), make_case("AP-FACT-002")],
        make_config(),
        provider=provider,
    )

    assert provider.calls == 0


def test_empty_collection():

    report = detect_dataset_leakage(
        [],
        make_config(),
    )

    assert report.total_cases == 0
    assert report.compared_pairs == 0
    assert not report.findings


def test_report_is_json_serializable():

    report = detect_dataset_leakage(
        [make_case(), make_case("AP-FACT-002")],
        make_config(),
    )

    restored = json.loads(
        json.dumps(report.to_dict())
    )

    assert restored["review_required"] is True


def test_actual_project_configuration():

    from pathlib import Path

    root = Path(__file__).resolve().parents[2]

    config = load_leakage_config(
        root / "configs" / "leakage_detection.json"
    )

    assert isinstance(config, LeakageConfig)


def test_provider_failure_is_not_silenced():

    class FailingProvider:

        def embed(self, texts):
            raise RuntimeError(
                "Provider unavailable"
            )

    with pytest.raises(
        RuntimeError,
        match="Provider unavailable",
    ):
        detect_dataset_leakage(
            [
                make_case(),
                make_case("AP-FACT-002"),
            ],
            make_config(
                semantic_enabled=True
            ),
            provider=FailingProvider(),
        )

def make_multiturn_case(
    case_id="AP-MULTI-001",
    partition="golden",
):
    """Create a schema-valid conversation-based case."""

    record = make_case(
        case_id=case_id,
        partition=partition,
    ).model_dump(mode="json")

    record.update({
        "input_prompt": None,
        "conversation": [
            {
                "role": "user",
                "content": "My project is called Alfred Pro.",
            },
            {
                "role": "assistant",
                "content": "Understood.",
            },
            {
                "role": "user",
                "content": "What is my project called?",
            },
        ],
        "category": "multi_turn",
        "reference_response": (
            "The project name is Alfred Pro."
        ),
        "applicable_evaluators": [
            "context_retention"
        ],
        "evaluation_criteria": [
            "Recall the project name."
        ],
        "expected_behavior": (
            "Recall the project name."
        ),
    })

    return GoldenTestCase.model_validate(record)


def test_extract_standalone_prompt():

    case = make_case()

    assert extract_comparison_text(case) == (
        case.input_prompt
    )


def test_extract_multiturn_without_prompt():

    case = make_multiturn_case()

    assert case.input_prompt is None

    text = extract_comparison_text(case)

    assert "My project is called Alfred Pro." in text
    assert "What is my project called?" in text


def test_conversation_roles_and_order_preserved():

    case = make_multiturn_case()

    text = extract_comparison_text(case)

    assert text.splitlines() == [
        "user: My project is called Alfred Pro.",
        "assistant: Understood.",
        "user: What is my project called?",
    ]


def test_prompt_and_conversation_extraction():

    case = make_multiturn_case()

    # Exercise the extractor defensively even if
    # the schema disallows both input forms together.
    case = case.model_copy(update={
        "input_prompt": "Summarize the conversation."
    })

    text = extract_comparison_text(case)

    assert "My project is called Alfred Pro." in text
    assert text.endswith(
        "Summarize the conversation."
    )


def test_reference_response_excluded():

    case = make_multiturn_case()

    text = extract_comparison_text(case)

    assert case.reference_response not in text


def test_reference_context_excluded_by_default():

    case = make_case().model_copy(update={
        "reference_context": [
            "HTTP 404 indicates a missing resource."
        ]
    })

    text = extract_comparison_text(case)

    assert (
        "HTTP 404 indicates a missing resource."
        not in text
    )


def test_context_aware_extraction():

    case = make_case().model_copy(update={
        "reference_context": [
            "HTTP 404 indicates a missing resource."
        ]
    })

    text = extract_comparison_text(
        case,
        include_context=True,
    )

    assert case.input_prompt in text

    assert (
        "Context: HTTP 404 indicates a missing resource."
        in text
    )


def test_missing_model_input_rejected():

    # Bypass schema validation intentionally to test
    # the extractor's defensive error handling.
    case = make_case().model_copy(update={
        "input_prompt": None,
        "conversation": [],
    })

    with pytest.raises(
        LeakageDetectionError,
        match="Missing model input",
    ):
        extract_comparison_text(case)


def test_multiturn_leakage_detected():

    cases = [
        make_multiturn_case(
            "AP-MULTI-001",
            "golden",
        ),
        make_multiturn_case(
            "AP-HOLD-001",
            "holdout",
        ),
    ]

    report = detect_dataset_leakage(
        cases,
        make_config(),
    )

    assert report.compared_pairs == 1
    assert report.cross_partition_findings == 1

    assert "normalized_exact" in (
        report.findings[0].detection_methods
    )


def test_registered_collection_inputs_extractable():

    from pathlib import Path

    from alfred_pro.datasets.loader import load_dataset
    from alfred_pro.datasets.registry import registered_paths

    root = Path(__file__).resolve().parents[2]

    registry = root / "datasets" / "registry.json"

    cases = [
        case
        for path in registered_paths(
            registry,
            include_drafts=True,
        )
        for case in load_dataset(path)
    ]

    assert cases, "Registered collection is empty"

    for case in cases:

        text = extract_comparison_text(case)

        assert text.strip(), (
            f"Empty comparison input: "
            f"{case.test_case_id}"
        )
