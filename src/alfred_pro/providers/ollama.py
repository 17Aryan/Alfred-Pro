"""Ollama model provider adapter."""

import json
from urllib.request import Request, urlopen

from alfred_pro.providers.base import ModelResponse


class OllamaProvider:
    """Generate model responses using Ollama's local API."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout: int = 60,
    ):
        if not model.strip():
            raise ValueError("Ollama model name is required")

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(self, prompt: str) -> ModelResponse:
        """Call the Ollama generate endpoint."""

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }

        request = Request(
            url=f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urlopen(
            request,
            timeout=self.timeout,
        ) as response:
            result = json.load(response)

        return ModelResponse(
            text=result["response"],
            model=result.get("model", self.model),
            provider="ollama",
        )
