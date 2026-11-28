from __future__ import annotations

import anthropic

from ..guard import ChatMessage
from .base import Completion, LLMProvider, ProviderError


class ClaudeProvider(LLMProvider):
    """Cloud provider via the official Anthropic SDK.

    Token economy:
    - the system prompt is a stable prefix marked with `cache_control`, so
      repeated requests read it from the prompt cache instead of paying full price;
    - `effort` defaults to "low" for routine support Q&A (configurable);
    - `max_tokens` is the per-request output budget enforced by the gateway.
    Server-side refusal fallbacks are enabled so a policy decline is retried
    on a suitable model within the same call.
    """

    name = "claude"

    def __init__(self, model: str, effort: str = "low", client: anthropic.AsyncAnthropic | None = None) -> None:
        self.model = model
        self._effort = effort
        self._client = client or anthropic.AsyncAnthropic()

    async def complete(self, system: str, messages: list[ChatMessage], max_tokens: int) -> Completion:
        try:
            response = await self._client.beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": m.role, "content": m.content} for m in messages],
                output_config={"effort": self._effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.RateLimitError as e:
            raise ProviderError("upstream rate limit", retryable=True) from e
        except anthropic.APIStatusError as e:
            raise ProviderError(f"upstream error {e.status_code}", retryable=e.status_code >= 500) from e
        except anthropic.APIConnectionError as e:
            raise ProviderError("upstream unreachable", retryable=True) from e

        if response.stop_reason == "refusal":
            raise ProviderError("request declined by the model")
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = response.usage
        return Completion(
            text=text,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            model=response.model,
            cached_input_tokens=usage.cache_read_input_tokens or 0,
        )

    async def aclose(self) -> None:
        await self._client.close()
