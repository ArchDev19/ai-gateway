from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from collections.abc import Callable


class ResponseCache:
    """In-process TTL + LRU cache keyed by (provider, model, normalized conversation).

    Repeated FAQ-style questions cost 0 tokens. Swap for Redis behind the same
    two methods when running several replicas.
    """

    def __init__(self, ttl_seconds: int, max_entries: int = 1024, clock: Callable[[], float] = time.monotonic) -> None:
        self._ttl = ttl_seconds
        self._max = max_entries
        self._clock = clock
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()

    def get(self, key: str) -> str | None:
        item = self._data.get(key)
        if item is None:
            return None
        expires, value = item
        if expires < self._clock():
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: str, value: str) -> None:
        self._data[key] = (self._clock() + self._ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)
