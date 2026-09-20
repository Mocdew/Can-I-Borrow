"""A minimal per-client rate limit.

A scoring endpoint with no limit is an invitation to run the model as a free
oracle - repeated queries against a credit model can recover its decision
boundary. This is a single-process sliding window, adequate for one server;
front it with a shared limiter (Redis, or the reverse proxy) when running more
than one worker.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class SlidingWindowLimiter:
    def __init__(self, limit_per_minute: int, window_seconds: float = 60.0) -> None:
        self.limit = max(int(limit_per_minute), 0)
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        """Return (allowed, seconds until a slot frees up)."""
        if self.limit == 0:  # disabled
            return True, 0
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            cutoff = now - self.window
            while hits and hits[0] < cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                return False, int(self.window - (now - hits[0])) + 1
            hits.append(now)
            return True, 0
