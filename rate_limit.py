"""
rate_limit.py
=============
Simple asyncio-safe sliding-window rate limiter for POST /api/scan.

Default: 60 requests per 60-second window per client IP.
Exceeding the limit returns HTTP 429 with a ``Retry-After`` header.

No external dependencies (Redis, memcached, etc.) required — state is
kept in-process.  For multi-process deployments, replace with a shared
backend such as Redis.
"""

import asyncio
import json
import logging
import time
from collections import defaultdict, deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

log = logging.getLogger("phishguard.ratelimit")

# ── Defaults ──────────────────────────────────────────────────────────────────

_DEFAULT_MAX  = 60   # max scans
_DEFAULT_WIN  = 60   # per N seconds

# Only these paths are rate-limited (exact match after stripping trailing slash)
_RATE_LIMITED_PATHS = {"/api/scan"}


class _SlidingWindow:
    """Thread / task-safe sliding-window counter per key."""

    def __init__(self, max_calls: int, window_secs: int) -> None:
        self.max_calls   = max_calls
        self.window_secs = window_secs
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> tuple[bool, int]:
        """
        Returns ``(allowed, retry_after_seconds)``.
        ``retry_after_seconds`` is 0 when the request is allowed.
        """
        async with self._lock:
            now    = time.monotonic()
            calls  = self._calls[key]
            cutoff = now - self.window_secs

            # Evict expired timestamps
            while calls and calls[0] < cutoff:
                calls.popleft()

            if len(calls) >= self.max_calls:
                # Earliest call + window = when a slot opens
                retry_after = max(1, int(calls[0] + self.window_secs - now) + 1)
                log.warning("Rate limit hit: key=%s calls=%d retry_after=%ds", key, len(calls), retry_after)
                return False, retry_after

            calls.append(now)
            return True, 0


class ScanRateLimitMiddleware(BaseHTTPMiddleware):
    """
    Rate-limit POST /api/scan by client IP.
    Uses a sliding-window algorithm so bursts near the boundary are handled
    accurately rather than resetting the whole window every minute.
    """

    def __init__(
        self,
        app,
        *,
        max_calls: int  = _DEFAULT_MAX,
        window_secs: int = _DEFAULT_WIN,
    ) -> None:
        super().__init__(app)
        self._limiter = _SlidingWindow(max_calls, window_secs)

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path.rstrip("/")

        # Only limit POST /api/scan
        if not (request.method == "POST" and path in _RATE_LIMITED_PATHS):
            return await call_next(request)

        client_ip  = (request.client.host if request.client else "unknown")
        allowed, retry_after = await self._limiter.check(client_ip)

        if not allowed:
            body = json.dumps({
                "detail": (
                    f"Too many scan requests. "
                    f"Limit is {self._limiter.max_calls} scans per "
                    f"{self._limiter.window_secs} seconds. "
                    f"Retry after {retry_after} second(s)."
                )
            }).encode()
            return Response(
                content=body,
                status_code=429,
                media_type="application/json",
                headers={
                    "Retry-After":           str(retry_after),
                    "X-RateLimit-Limit":     str(self._limiter.max_calls),
                    "X-RateLimit-Window":    str(self._limiter.window_secs),
                },
            )

        return await call_next(request)
