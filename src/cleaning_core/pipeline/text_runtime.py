"""Shared transport primitives for OpenAI-compatible text QC.

One transport, no implicit provider and no environment fallback: the caller
supplies base URL, credential variable name and every execution bound. Local
rate limiting is the only admission control; there is no financial budget here.
"""
from __future__ import annotations

import math
import re
import threading
import time
from urllib.parse import urlsplit


def validate_runtime(*, workers: int, retries: int, timeout: float,
                     max_inflight: int | None = None, base_url: str | None = None,
                     api_key_env: str | None = None) -> None:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1 or workers > 512:
        raise ValueError("workers must be an integer in 1..512")
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 5:
        raise ValueError("retries must be an integer in 0..5")
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be a positive finite number")
    if max_inflight is not None and (isinstance(max_inflight, bool)
                                    or not isinstance(max_inflight, int)
                                    or not workers <= max_inflight <= workers * 4):
        raise ValueError("max_inflight must be between workers and 4 * workers")
    if api_key_env is not None and (not isinstance(api_key_env, str) or
                                    re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", api_key_env) is None):
        raise ValueError("api_key_env must name a valid environment variable")
    if base_url is not None:
        if not isinstance(base_url, str) or not base_url:
            raise ValueError("base_url must be an HTTP(S) URL")
        parsed = urlsplit(base_url)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment):
            raise ValueError("base_url must be HTTP(S) without credentials/query/fragment")


def resolve_connection(*, base_url: str, api_key_env: str, dry_run: bool = False) -> tuple:
    """Validate an explicitly supplied endpoint; the credential value is read
    from the named environment variable with no other fallback."""
    import os
    validate_runtime(workers=1, retries=0, timeout=30, base_url=base_url, api_key_env=api_key_env)
    token = os.getenv(api_key_env, "").strip()
    if not dry_run and not token:
        raise ValueError("Required API key environment variable is missing: " + api_key_env)
    return base_url.rstrip("/"), token


def create_client(*, api_key: str, base_url: str, workers: int, timeout: float,
                  connect_timeout: float = 10):
    """Create the shared OpenAI-compatible client and bounded HTTP connection pool."""
    validate_runtime(workers=workers, retries=0, timeout=timeout)
    if (isinstance(connect_timeout, bool) or not isinstance(connect_timeout, (int, float))
            or not math.isfinite(connect_timeout) or connect_timeout <= 0):
        raise ValueError("connect_timeout must be a positive finite number")
    import httpx
    from openai import OpenAI

    max_connections = max(30, workers * 2 + 10)
    keepalive_connections = max(20, min(max_connections, workers + 5))
    http_client = httpx.Client(
        limits=httpx.Limits(max_connections=max_connections,
                            max_keepalive_connections=keepalive_connections),
        timeout=httpx.Timeout(timeout, connect=connect_timeout),
        trust_env=False,
    )
    return OpenAI(api_key=api_key, base_url=base_url.rstrip("/"), http_client=http_client, max_retries=0)


def _http_status(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) and not isinstance(status, bool) else None


def is_retryable_error(exc: Exception) -> bool:
    """Provider-neutral HTTP retry contract."""
    status = _http_status(exc)
    return status is None or status < 400 or status >= 500 or status in (408, 429)


class RateLimiter:
    """Serialized, thread-safe local pacing between requests.

    This is execution pacing only: it records no cost model and never blocks a
    completed response from being recovered.
    """

    def __init__(self, requests_per_minute: int = 0):
        if isinstance(requests_per_minute, bool) or not isinstance(requests_per_minute, int) \
                or requests_per_minute < 0:
            raise ValueError("requests_per_minute must be a nonnegative integer")
        self.rate = requests_per_minute
        self.lock = threading.Lock()
        self._stopped = None
        self._next_at = 0.0
        self.requests = 0

    def stop(self, error):
        with self.lock:
            self._stopped = self._stopped or error

    def acquire(self, per_minute=None, *, rendered=None):
        with self.lock:
            if self._stopped is not None:
                raise self._stopped
            rate = self.rate if per_minute is None else per_minute
            if rate:
                delay = max(0.0, self._next_at - time.time())
                if delay:
                    time.sleep(delay)
                self._next_at = time.time() + 60.0 / rate
            self.requests += 1

    def settle(self, usage):
        """Accepted for transport compatibility; nothing is accounted locally."""

    def snapshot(self):
        return {"requests": self.requests, "requests_per_minute": self.rate,
                "accounting": "local_pacing_only"}

    def close(self):
        pass


def run_json_request(client, *, model: str, system: str, user: str, max_tokens: int,
                     parser, retries: int = 0, format_error=None, extra_body=None,
                     json_response: bool = True):
    """Perform one OpenAI-compatible request with classified retries.

    Return (parsed_value, error_reason). Business parsing stays in the caller.
    Permanent 4xx stops immediately; 408/429 and transient errors may retry.
    A transport failure always stays a failure; no worker sleeps inside retries
    other than the caller-supplied retry loop below.
    """
    validate_runtime(workers=1, retries=retries, timeout=30)
    request = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "extra_body": extra_body if extra_body is not None else {"enable_thinking": False},
    }
    if json_response:
        request["response_format"] = {"type": "json_object"}
    reason = "max_retries_exceeded"
    for _ in range(retries + 1):
        try:
            response = client.chat.completions.create(**request)
            raw = (response.choices[0].message.content or "").strip()
            return parser(raw), ""
        except Exception as exc:
            reason = format_error(exc) if format_error is not None else (
                f"exception:{type(exc).__name__}:{str(exc)[:80]}")
            if not is_retryable_error(exc):
                break
    return None, reason
