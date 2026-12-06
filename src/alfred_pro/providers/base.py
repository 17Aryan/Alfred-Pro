"""Provider-independent LLM interfaces."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ModelResponse:
    """Standard response returned by a model provider."""

    text: str
    model: str
    provider: str


class ModelProvider(Protocol):
    """Common contract for LLM providers."""

    def generate(self, prompt: str) -> ModelResponse:
        """Generate a response for the supplied prompt."""
        ...
