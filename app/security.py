from __future__ import annotations

import hmac
import time
from collections import defaultdict, deque


def valid_api_key(candidate: str | None, keys: frozenset[str]) -> bool:
    """Constant-time comparison to avoid timing side channels."""
    if not candidate:
        return False
    return any(hmac.compare_digest(candidate, k) for k in keys)


class SlidingWindowRateLimiter:
    def __init__(self, limit: int, window_seconds: float = 60.0) -> None:
        self._limit = limit
        self._window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_id: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        hits = self._hits[client_id]
        while hits and now - hits[0] > self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            return False
        hits.append(now)
        return True
