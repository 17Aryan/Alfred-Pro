"""Detect lexical and semantic evaluation dataset leakage."""

import json

from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.similarity import (
    normalize_text,
    lexical_similarity,
    cosine_similarity,
)
from alfred_pro.datasets.embeddings import (
    EmbeddingProvider,
)


class LeakageDetectionError(Exception):
    """Raised when leakage analysis cannot be completed."""


class LeakageConfig(BaseModel):
    """Configurable leakage detection policy."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    schema_version: Literal["1.0.0"]

    lexical_threshold: float = Field(
        gt=0, le=1
    )

    semantic_threshold: float = Field(
        gt=0, le=1
    )

    semantic_enabled: bool = False
    compare_within_partition: bool = True

    embedding_model: str = Field(min_length=1)
    ollama_base_url: str = Field(min_length=1)
    timeout_seconds: int = Field(gt=0)


@dataclass(frozen=True)
class LeakageFinding:
    """Similarity finding requiring investigation."""

    first_case_id: str
    second_case_id: str

    first_partition: str
    second_partition: str

    cross_partition: bool
    detection_methods: list[str]

    lexical_score: float
    semantic_score: float | None

    severity: str
    requires_review: bool = True


@dataclass
class LeakageReport:
    """Structured dataset similarity report."""

    total_cases: int = 0
    compared_pairs: int = 0
    semantic_enabled: bool = False

    findings: list[LeakageFinding] = field(
        default_factory=list
    )
    provenance: dict | None = None
    
    @property
    def cross_partition_findings(self) -> int:

        return sum(
            finding.cross_partition
            for finding in self.findings
        )

    @property
    def review_required(self) -> bool:
        return bool(self.findings)

    def to_dict(self) -> dict:

        return {
            **asdict(self),
            "cross_partition_findings": (
                self.cross_partition_findings
            ),
            "review_required": self.review_required,
        }


def load_leakage_config(
    path: str | Path,
) -> LeakageConfig:

    try:
        return LeakageConfig.model_validate_json(
            Path(path).read_text(
                encoding="utf-8"
            )
        )

    except (OSError, ValueError) as exc:
        raise LeakageDetectionError(
            f"Invalid leakage configuration: {exc}"
        ) from exc


def extract_comparison_text(
    case: GoldenTestCase,
    *,
    include_context: bool = False,
) -> str:
    """Extract schema-aware model input for leakage screening."""

    record = case.model_dump(mode="json")

    sections = []

    # Preserve conversation history and message order.
    conversation = record.get("conversation") or []

    for index, message in enumerate(conversation):

        if not isinstance(message, dict):
            raise LeakageDetectionError(
                f"{case.test_case_id}: "
                f"Invalid conversation message {index}"
            )

        role = message.get("role")
        content = message.get("content")

        if (
            not isinstance(role, str)
            or not role.strip()
            or not isinstance(content, str)
            or not content.strip()
        ):
            raise LeakageDetectionError(
                f"{case.test_case_id}: "
                f"Invalid conversation message {index}"
            )

        sections.append(
            f"{role.strip()}: {content.strip()}"
        )

    # Include a standalone prompt when available.
    prompt = record.get("input_prompt")

    if isinstance(prompt, str) and prompt.strip():
        sections.append(prompt.strip())

    # Reference context alone is not a valid input.
    if not sections:
        raise LeakageDetectionError(
            f"Missing model input: {case.test_case_id}"
        )

    # Optional context-aware comparison.
    if include_context:

        contexts = record.get("reference_context") or []

        for index, context in enumerate(contexts):

            if not isinstance(context, str):
                raise LeakageDetectionError(
                    f"{case.test_case_id}: "
                    f"Invalid reference context {index}"
                )

            if context.strip():
                sections.append(
                    f"Context: {context.strip()}"
                )

    return "\n".join(sections)


def detect_dataset_leakage(
    cases: list[GoldenTestCase],
    config: LeakageConfig,
    *,
    provider: EmbeddingProvider | None = None,
) -> LeakageReport:
    """Screen case pairs for potential duplicate inputs."""

    report = LeakageReport(
        total_cases=len(cases),
        semantic_enabled=config.semantic_enabled,
    )

    ids = [
        case.test_case_id
        for case in cases
    ]

    if len(ids) != len(set(ids)):
        raise LeakageDetectionError(
            "Duplicate case IDs supplied"
        )

    if config.semantic_enabled and provider is None:
        raise LeakageDetectionError(
            "Semantic detection requires an embedding provider"
        )

    texts = [
        extract_comparison_text(case)
        for case in cases
    ]

    normalized = [
        normalize_text(text)
        for text in texts
    ]

    vectors = None

    if config.semantic_enabled and len(cases) >= 2:

        # Embed each case once, not once per pair.
        vectors = provider.embed(texts)

        if len(vectors) != len(cases):
            raise LeakageDetectionError(
                "Embedding count mismatch"
            )

        try:
            # Validate every vector before comparison.
            for vector in vectors:
                cosine_similarity(vector, vector)

            if len({
                len(vector)
                for vector in vectors
            }) != 1:
                raise ValueError(
                    "Inconsistent embedding dimensions"
                )

        except (TypeError, ValueError) as exc:
            raise LeakageDetectionError(
                f"Invalid embeddings: {exc}"
            ) from exc

    for left, right in combinations(
        range(len(cases)), 2
    ):

        first = cases[left]
        second = cases[right]

        first_partition = first.partition.value
        second_partition = second.partition.value

        cross_partition = (
            first_partition != second_partition
        )

        if (
            not cross_partition
            and not config.compare_within_partition
        ):
            continue

        report.compared_pairs += 1

        methods = []

        exact_match = (
            normalized[left] == normalized[right]
        )

        if exact_match:
            methods.append("normalized_exact")

        lexical_score = lexical_similarity(
            texts[left],
            texts[right],
        )

        if lexical_score >= config.lexical_threshold:
            methods.append("lexical")

        semantic_score = None

        if vectors is not None:

            semantic_score = cosine_similarity(
                vectors[left],
                vectors[right],
            )

            if semantic_score >= config.semantic_threshold:
                methods.append("semantic")

        if not methods:
            continue

        severity = (
            "high" if cross_partition
            else "medium"
        )

        report.findings.append(
            LeakageFinding(
                first_case_id=first.test_case_id,
                second_case_id=second.test_case_id,
                first_partition=first_partition,
                second_partition=second_partition,
                cross_partition=cross_partition,
                detection_methods=methods,
                lexical_score=round(
                    lexical_score, 6
                ),
                semantic_score=(
                    round(semantic_score, 6)
                    if semantic_score is not None
                    else None
                ),
                severity=severity,
            )
        )

    report.findings.sort(
        key=lambda finding: (
            not finding.cross_partition,
            finding.first_case_id,
            finding.second_case_id,
        )
    )

    return report
