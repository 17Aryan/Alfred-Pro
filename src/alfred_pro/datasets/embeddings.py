"""Embedding provider contracts and Ollama integration."""

import json
import math

from typing import Protocol
from urllib.request import Request, urlopen
from urllib.error import URLError


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


class EmbeddingProvider(Protocol):
    """Contract for semantic embedding providers."""

    def embed(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        ...


class OllamaEmbeddingProvider:
    """Generate embeddings through the local Ollama API."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://127.0.0.1:11434",
        timeout: int = 60,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def embed(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not texts:
            return []

        if any(
            not isinstance(text, str)
            or not text.strip()
            for text in texts
        ):
            raise EmbeddingError(
                "Embedding inputs must be non-empty strings"
            )

        payload = json.dumps({
            "model": self.model,
            "input": texts,
            "truncate": False,
        }).encode("utf-8")

        request = Request(
            url=f"{self.base_url}/api/embed",
            data=payload,
            headers={
                "Content-Type": "application/json"
            },
            method="POST",
        )

        try:
            with urlopen(
                request,
                timeout=self.timeout,
            ) as response:

                data = json.loads(
                    response.read()
                )

        except (
            URLError,
            OSError,
            ValueError,
        ) as exc:
            raise EmbeddingError(
                f"Ollama embedding request failed: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise EmbeddingError(
                "Invalid Ollama response"
            )

        vectors = data.get("embeddings")

        if (
            not isinstance(vectors, list)
            or len(vectors) != len(texts)
        ):
            raise EmbeddingError(
                "Embedding response count mismatch"
            )

        dimensions = set()

        for vector in vectors:

            if not isinstance(vector, list) or not vector:
                raise EmbeddingError(
                    "Invalid embedding vector"
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in vector
            ):
                raise EmbeddingError(
                    "Invalid embedding values"
                )

            norm = math.hypot(*vector)

            if norm == 0 or not math.isfinite(norm):
                raise EmbeddingError(
                    "Invalid embedding magnitude"
                )

            dimensions.add(len(vector))

        if len(dimensions) != 1:
            raise EmbeddingError(
                "Inconsistent embedding dimensions"
            )

        return vectors
