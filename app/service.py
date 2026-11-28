from __future__ import annotations

from dataclasses import dataclass, field

from .cache import ResponseCache
from .guard import ChatMessage, ContextTrimmer, Finding, PromptGuard, TokenEstimator
from .providers import LLMProvider


class BlockedPromptError(Exception):
    def __init__(self, findings: tuple[Finding, ...]) -> None:
        super().__init__("prompt blocked by guard")
        self.findings = findings


class BudgetExceededError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class ChatResult:
    answer: str
    cached: bool
    verdict: str
    estimated_input_tokens: int
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    findings: tuple[Finding, ...] = field(default_factory=tuple)


class ChatService:
    """Application service: guard → budget → cache → trim → provider. Every collaborator is injected."""

    def __init__(
        self,
        provider: LLMProvider,
        system_prompt: str,
        guard: PromptGuard,
        cache: ResponseCache,
        estimator: TokenEstimator,
        max_input_tokens: int,
        max_output_tokens: int,
    ) -> None:
        self._provider = provider
        self._system = system_prompt
        self._guard = guard
        self._cache = cache
        self._estimator = estimator
        self._trimmer = ContextTrimmer(estimator, max_input_tokens)
        self._max_input = max_input_tokens
        self._max_output = max_output_tokens

    async def chat(self, prompt: str, history: list[ChatMessage]) -> ChatResult:
        check = self._guard.inspect(prompt)
        if check.verdict == "blocked":
            raise BlockedPromptError(check.findings)

        prompt_tokens = self._estimator.estimate(prompt)
        if prompt_tokens > self._max_input:
            raise BudgetExceededError(f"prompt is ~{prompt_tokens} tokens, limit is {self._max_input}")

        # Isolation: user text is wrapped and labelled as data; the system prompt says so.
        wrapped = ChatMessage("user", f"<user_input>\n{prompt}\n</user_input>")
        context = self._trimmer.trim([*history, wrapped])
        estimated = sum(self._estimator.estimate(m.content) for m in context)

        turns = (f"{m.role}:{normalize_text(m.content)}" for m in context)
        key = ResponseCache.key(self._provider.name, self._provider.model, *turns)
        if (hit := self._cache.get(key)) is not None:
            return ChatResult(hit, cached=True, verdict=check.verdict, estimated_input_tokens=0, findings=check.findings)

        completion = await self._provider.complete(self._system, context, self._max_output)
        self._cache.set(key, completion.text)
        return ChatResult(
            completion.text,
            cached=False,
            verdict=check.verdict,
            estimated_input_tokens=estimated,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            cached_input_tokens=completion.cached_input_tokens,
            findings=check.findings,
        )


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())
