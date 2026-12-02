"""Sliding-window rate limiter to protect API endpoints from bursts."""

from __future__ import annotations

import time
from collections import defaultdict, deque


class SlidingWindowLimiter:
    """Tracks per-client request timestamps and enforces throughput quotas."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow_request(self, client_key: str, now: float | None = None) -> bool:
        """Return True if the client is within quota, False if throttled."""
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds
        q = self._buckets[client_key]
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= self.max_requests:
            return False
        q.append(ts)
        return True
