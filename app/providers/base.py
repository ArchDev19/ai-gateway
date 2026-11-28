from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..guard import ChatMessage


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    cached_input_tokens: int = 0


class ProviderError(Exception):
    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLMProvider(ABC):
    """Port for any model backend. The service never imports a vendor SDK."""

    name: str
    model: str

    @abstractmethod
    async def complete(self, system: str, messages: list[ChatMessage], max_tokens: int) -> Completion: ...

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""
