"""Versioned provenance for dataset leakage screening."""

import json
import re

from typing import Literal
from urllib.request import urlopen

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from alfred_pro.datasets.leakage import LeakageConfig
from alfred_pro.datasets.adjudication import hash_payload
from collections.abc import Callable

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.embeddings import EmbeddingProvider
from alfred_pro.datasets.leakage import (
    LeakageReport,
    detect_dataset_leakage,
)


PROVENANCE_VERSION = "1.0.0"
SCREENING_ENGINE_VERSION = "1.0.0"


class ScreeningProvenanceError(Exception):
    """Raised when screening provenance cannot be verified."""


class ScreeningProvenance(BaseModel):
    """Immutable screening policy and model identity."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    schema_version: Literal["1.0.0"] = "1.0.0"

    engine_version: str = Field(min_length=1)

    policy_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )

    semantic_enabled: bool

    embedding_model: str | None = None

    embedding_digest: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )

    def fingerprint(self) -> str:

        return hash_payload(
            self.model_dump(mode="json")
        )


def normalize_model_name(name: str) -> str:
    """Resolve an untagged model name to its latest tag."""

    name = name.strip()

    if not name:
        raise ScreeningProvenanceError(
            "Embedding model name is required"
        )

    if ":" not in name.rsplit("/", 1)[-1]:
        return f"{name}:latest"

    return name


def normalize_model_digest(digest: str) -> str:
    """Validate and normalize a full SHA-256 digest."""

    if not isinstance(digest, str):
        raise ScreeningProvenanceError(
            "Invalid embedding model digest"
        )

    digest = digest.strip().lower()

    if digest.startswith("sha256:"):
        digest = digest[7:]

    if not re.fullmatch(
        r"[0-9a-f]{64}",
        digest,
    ):
        raise ScreeningProvenanceError(
            "Invalid embedding model digest"
        )

    return digest


def resolve_ollama_model_digest(
    model: str,
    base_url: str,
    timeout: int = 60,
) -> str:
    """Retrieve the installed model's full digest."""

    expected = normalize_model_name(model)

    url = f"{base_url.rstrip('/')}/api/tags"

    try:

        with urlopen(
            url,
            timeout=timeout,
        ) as response:

            payload = json.loads(
                response.read()
            )

    except (OSError, ValueError) as exc:

        raise ScreeningProvenanceError(
            f"Unable to inspect Ollama models: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ScreeningProvenanceError(
            "Invalid Ollama model response"
        )

    models = payload.get("models")

    if not isinstance(models, list):
        raise ScreeningProvenanceError(
            "Invalid Ollama model collection"
        )

    matches = []

    for item in models:

        if not isinstance(item, dict):
            continue

        name = item.get("name") or item.get("model")

        if not isinstance(name, str):
            continue

        if normalize_model_name(name) == expected:
            matches.append(item)

    if len(matches) != 1:
        raise ScreeningProvenanceError(
            f"Expected one installed model: {expected}"
        )

    return normalize_model_digest(
        matches[0].get("digest")
    )


def build_screening_provenance(
    config: LeakageConfig,
    *,
    model_digest: str | None = None,
) -> ScreeningProvenance:
    """Bind screening configuration to model identity."""

    model = None
    digest = None

    if config.semantic_enabled:

        model = normalize_model_name(
            config.embedding_model
        )

        if model_digest is None:
            raise ScreeningProvenanceError(
                "Semantic screening requires a model digest"
            )

        digest = normalize_model_digest(
            model_digest
        )

    elif model_digest is not None:

        raise ScreeningProvenanceError(
            "Lexical-only screening cannot bind a model digest"
        )

    return ScreeningProvenance(
        engine_version=SCREENING_ENGINE_VERSION,
        policy_sha256=hash_payload(
            config.model_dump(mode="json")
        ),
        semantic_enabled=config.semantic_enabled,
        embedding_model=model,
        embedding_digest=digest,
    )


def capture_screening_provenance(
    config: LeakageConfig,
) -> ScreeningProvenance:
    """Capture provenance from the configured environment."""

    digest = None

    if config.semantic_enabled:

        digest = resolve_ollama_model_digest(
            config.embedding_model,
            config.ollama_base_url,
            config.timeout_seconds,
        )

    return build_screening_provenance(
        config,
        model_digest=digest,
    )


def validate_screening_provenance(
    recorded: ScreeningProvenance,
    current: ScreeningProvenance,
) -> None:
    """Reject changed screening policy or model identity."""

    if recorded.fingerprint() != current.fingerprint():

        raise ScreeningProvenanceError(
            "Screening provenance mismatch. "
            "Fresh screening and human review are required."
        )

def execute_protected_screening(
    cases: list[GoldenTestCase],
    config: LeakageConfig,
    *,
    provider: EmbeddingProvider | None = None,
    provenance_capture: Callable[
        [LeakageConfig], ScreeningProvenance
    ] | None = None,
) -> LeakageReport:
    """Execute screening with before-and-after provenance checks."""

    capture = (
        provenance_capture
        or capture_screening_provenance
    )

    # Protect against mutation of the supplied configuration.
    policy = config.model_copy(deep=True)

    before = capture(policy)

    expected = build_screening_provenance(
        policy,
        model_digest=before.embedding_digest,
    )

    validate_screening_provenance(
        expected,
        before,
    )

    report = detect_dataset_leakage(
        cases,
        policy,
        provider=provider,
    )

    after = capture(policy)

    validate_screening_provenance(
        before,
        after,
    )

    if config.model_dump(mode="json") != (
        policy.model_dump(mode="json")
    ):
        raise ScreeningProvenanceError(
            "Screening configuration changed during execution"
        )

    if report.semantic_enabled != policy.semantic_enabled:
        raise ScreeningProvenanceError(
            "Screening mode does not match provenance"
        )

    report.provenance = before.model_dump(mode="json")

    return report
