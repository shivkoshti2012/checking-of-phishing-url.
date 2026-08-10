"""
logging_mw.py
=============
Starlette middleware that writes a structured access log for every request.

Two loggers are used:
  - ``phishguard.access``  — one line per request/response (INFO level)
  - ``phishguard.scan``    — one line per POST /api/scan with result info (INFO level)

Both loggers inherit from the root logger; configure handlers in main.py or
via the LOG_LEVEL environment variable.
"""

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

access_log = logging.getLogger("phishguard.access")
scan_log   = logging.getLogger("phishguard.scan")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log every HTTP request with timing and status code."""

    async def dispatch(self, request: Request, call_next) -> Response:
        req_id   = uuid.uuid4().hex[:8]
        client   = (request.client.host if request.client else "unknown")
        started  = time.perf_counter()

        access_log.info(
            "→ %s %s  client=%s  id=%s",
            request.method,
            request.url.path,
            client,
            req_id,
        )

        try:
            response = await call_next(request)
        except Exception as exc:
            elapsed = (time.perf_counter() - started) * 1_000
            access_log.error(
                "✗ %s %s  client=%s  id=%s  error=%s  %.1fms",
                request.method,
                request.url.path,
                client,
                req_id,
                exc,
                elapsed,
            )
            raise

        elapsed = (time.perf_counter() - started) * 1_000
        access_log.info(
            "← %s %s  status=%d  client=%s  id=%s  %.1fms",
            request.method,
            request.url.path,
            response.status_code,
            client,
            req_id,
            elapsed,
        )

        # Extra scan audit log
        if request.method == "POST" and request.url.path.rstrip("/") == "/api/scan":
            scan_log.info(
                "SCAN  client=%s  status=%d  id=%s  %.1fms",
                client,
                response.status_code,
                req_id,
                elapsed,
            )

        return response
