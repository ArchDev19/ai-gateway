# No `from __future__ import annotations`: FastAPI must resolve closure-local dependencies at runtime.
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, Field

from .cache import ResponseCache
from .config import Settings
from .guard import ChatMessage, PromptGuard, TokenEstimator
from .providers import ClaudeProvider, LLMProvider, OllamaProvider, ProviderError
from .security import SlidingWindowRateLimiter, valid_api_key
from .service import BlockedPromptError, BudgetExceededError, ChatService


class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    history: list[HistoryItem] = Field(default_factory=list, max_length=40)


def build_provider(settings: Settings) -> LLMProvider:
    if settings.provider == "claude":
        return ClaudeProvider(settings.claude_model, settings.claude_effort)
    return OllamaProvider(settings.ollama_url, settings.ollama_model)


def create_app(settings: Settings | None = None, provider: LLMProvider | None = None) -> FastAPI:
    """Composition root (`uvicorn app.main:create_app --factory`).

    Tests inject a fake provider; production builds one from env.
    """
    settings = settings or Settings.from_env()
    llm = provider or build_provider(settings)
    estimator = TokenEstimator()
    service = ChatService(
        provider=llm,
        system_prompt=settings.system_prompt,
        guard=PromptGuard(),
        cache=ResponseCache(settings.cache_ttl_seconds),
        estimator=estimator,
        max_input_tokens=settings.max_input_tokens,
        max_output_tokens=settings.max_output_tokens,
    )
    limiter = SlidingWindowRateLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await llm.aclose()

    app = FastAPI(title="AI Gateway", version="0.1.0", lifespan=lifespan)

    def authorize(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> str:
        if not valid_api_key(x_api_key, settings.api_keys):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid API key")
        if not limiter.allow(x_api_key or (request.client.host if request.client else "anon")):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded")
        return x_api_key or ""

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": llm.name, "model": llm.model}

    @app.post("/v1/chat")
    async def chat(body: ChatRequest, _: Annotated[str, Depends(authorize)]) -> dict[str, object]:
        history = [ChatMessage(h.role, h.content) for h in body.history]
        try:
            result = await service.chat(body.prompt, history)
        except BlockedPromptError as e:
            detail = {"error": "prompt_blocked", "findings": [asdict(f) for f in e.findings]}
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail) from e
        except BudgetExceededError as e:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, str(e)) from e
        except ProviderError as e:
            code = status.HTTP_503_SERVICE_UNAVAILABLE if e.retryable else status.HTTP_502_BAD_GATEWAY
            raise HTTPException(code, str(e)) from e
        payload = asdict(result)
        payload["findings"] = [asdict(f) for f in result.findings]
        return payload

    return app

