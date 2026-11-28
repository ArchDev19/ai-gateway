from __future__ import annotations

import httpx

from ..guard import ChatMessage
from .base import Completion, LLMProvider, ProviderError


class OllamaProvider(LLMProvider):
    """Local model via Ollama's /api/chat: zero per-token cost, data never leaves the server."""

    name = "ollama"

    def __init__(self, base_url: str, model: str, client: httpx.AsyncClient | None = None) -> None:
        self.model = model
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(60.0, connect=5.0))

    async def complete(self, system: str, messages: list[ChatMessage], max_tokens: int) -> Completion:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"num_predict": max_tokens},
            "messages": [{"role": "system", "content": system}] + [{"role": m.role, "content": m.content} for m in messages],
        }
        try:
            res = await self._client.post("/api/chat", json=payload)
            res.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise ProviderError(f"ollama error {e.response.status_code}", retryable=e.response.status_code >= 500) from e
        except httpx.HTTPError as e:
            raise ProviderError("ollama unreachable", retryable=True) from e
        data = res.json()
        return Completion(
            text=data.get("message", {}).get("content", ""),
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
            model=self.model,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
