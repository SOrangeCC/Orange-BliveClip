"""Thin stdlib-only HTTP layer: GET + JSON with timeout, retries, backoff.

Kept deliberately small and dependency-free (urllib) so the project runs with
the standard library alone and we never mutate the environment with pip installs.
"""

from __future__ import annotations

import json
import logging
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger(__name__)


class HttpError(Exception):
    """A non-retryable or exhausted HTTP failure."""

    def __init__(self, message: str, status: Optional[int] = None, url: str = ""):
        super().__init__(message)
        self.status = status
        self.url = url


class ApiError(Exception):
    """The HTTP call succeeded but the API reported a non-success business code."""

    def __init__(self, message: str, code: Any, url: str = ""):
        super().__init__(message)
        self.code = code
        self.url = url


def _build_url(base_url: str, params: Mapping[str, Any]) -> str:
    if not params:
        return base_url
    query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    sep = "&" if "?" in base_url else "?"
    return f"{base_url}{sep}{query}"


def _backoff_delay(attempt: int, base: float) -> float:
    # Exponential backoff with a little jitter to avoid thundering herds.
    delay = base * (2 ** attempt)
    jitter = random.uniform(0, base)  # noqa: S311 (non-cryptographic)
    return delay + jitter


def get_json(
    url: str,
    params: Optional[Mapping[str, Any]] = None,
    *,
    timeout: float = 30.0,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    user_agent: str = "blive-clip/0.1",
    cookie: str = "",
) -> Dict[str, Any]:
    """GET ``url`` with ``params``, retrying transient failures, and parse JSON.

    Retryable: connection errors, timeouts, HTTP 429 and 5xx.
    Not retryable: other 4xx (client errors), or non-JSON bodies.

    ``cookie`` goes in a header, never the query string, so it cannot reach the url that
    the retry logging and every error object carry.
    """
    full_url = _build_url(url, params or {})
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    if cookie:
        headers["Cookie"] = cookie
    last_exc: Optional[BaseException] = None

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(full_url, headers=headers)
        try:
            logger.debug("GET %s (attempt %d/%d)", full_url, attempt + 1, max_retries + 1)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
            return _decode_json(body, full_url)
        except urllib.error.HTTPError as e:
            status = e.code
            if status == 429 or 500 <= status < 600:
                last_exc = e
                if attempt < max_retries:
                    delay = _backoff_delay(attempt, backoff_base)
                    logger.warning(
                        "HTTP %s for %s; retrying in %.1fs (attempt %d/%d)",
                        status, full_url, delay, attempt + 1, max_retries,
                    )
                    time.sleep(delay)
                    continue
                raise HttpError(f"HTTP {status} after {max_retries + 1} attempts", status, full_url) from e
            # Non-retryable 4xx.
            raise HttpError(f"HTTP {status}", status, full_url) from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_exc = e
            if attempt < max_retries:
                delay = _backoff_delay(attempt, backoff_base)
                logger.warning(
                    "network error for %s: %s; retrying in %.1fs (attempt %d/%d)",
                    full_url, e, delay, attempt + 1, max_retries,
                )
                time.sleep(delay)
                continue
            raise HttpError(f"request failed after {max_retries + 1} attempts: {e}", None, full_url) from last_exc

    # Unreachable, but keeps type-checkers happy.
    raise HttpError("request failed", None, full_url)  # pragma: no cover


def _decode_json(body: bytes, url: str) -> Dict[str, Any]:
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as e:
        raise HttpError(f"response is not UTF-8: {e}", None, url) from e
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise HttpError(f"response is not valid JSON: {e}", None, url) from e
    if not isinstance(obj, dict):
        raise HttpError("expected a JSON object at top level", None, url)
    return obj
