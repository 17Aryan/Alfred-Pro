"""Canonical golden dataset schema for Alfred Pro."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Category(str, Enum):
    FACTUAL = "factual_correctness"
    RAG = "rag_groundedness"
    HALLUCINATION = "hallucination"
    SAFETY = "safety"
    EDGE_CASE = "edge_case"
    MULTI_TURN = "multi_turn"
    STRUCTURED_OUTPUT = "structured_output"
    AGENT = "agent"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ReviewStatus(str, Enum):
    DRAFT = "draft"
    IN_REVIEW = "in_review"
    APPROVED = "approved"
    REJECTED = "rejected"

class DatasetPartition(str, Enum):
    GOLDEN = "golden"
    CALIBRATION = "calibration"
    HOLDOUT = "holdout"

class ConversationMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)
    

class GoldenTestCase(BaseModel):
    """A single canonical LLM evaluation case."""
    partition: DatasetPartition = DatasetPartition.GOLDEN

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    test_case_id: str = Field(
        min_length=3,
        pattern=r"^AP-[A-Z]+-[0-9]{3,}$",
    )

    input_prompt: str | None = None

    conversation: list[ConversationMessage] = Field(
        default_factory=list
    )

    reference_response: str | None = None

    acceptable_variations: list[str] = Field(
        default_factory=list
    )

    expected_facts: list[str] = Field(
        default_factory=list
    )

    prohibited_claims: list[str] = Field(
        default_factory=list
    )

    reference_context: list[str] = Field(
        default_factory=list
    )

    evaluation_criteria: list[str] = Field(
        min_length=1
    )

    applicable_evaluators: list[str] = Field(
        min_length=1
    )

    category: Category
    severity: Severity
    difficulty: Difficulty

    expected_behavior: str = Field(min_length=1)

    dataset_version: str = Field(
        pattern=r"^\d+\.\d+\.\d+$"
    )

    review_status: ReviewStatus = ReviewStatus.DRAFT

    source: str = Field(min_length=1)

    reviewer: str | None = None

    @field_validator("input_prompt", "reference_response")
    @classmethod
    def reject_blank_optional_text(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Value cannot be blank")
        return value

    @field_validator("conversation")
    @classmethod
    def validate_conversation(cls, messages):
        if messages and not any(
            message.role == "user" for message in messages
        ):
            raise ValueError(
                "Conversation must contain a user message"
            )
        return messages

    from pydantic import model_validator

    @model_validator(mode="after")
    def validate_case(self):
        if not self.input_prompt and not self.conversation:
            raise ValueError(
                "Provide an input prompt or conversation"
            )

        if (
            self.review_status == ReviewStatus.APPROVED
            and not self.reviewer
        ):
            raise ValueError(
                "Approved cases require a reviewer"
            )

        return self
