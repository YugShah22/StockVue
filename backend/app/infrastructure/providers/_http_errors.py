"""Shared classification of external provider errors into retryable vs non-retryable exceptions."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Final, NoReturn

from app.core.exceptions import (
    DataProviderError,
    ProviderAuthError,
    ProviderRateLimitError,
    TransientProviderError,
)

_RETRYABLE_HTTP_STATUSES: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504})
_AUTH_HTTP_STATUSES: Final[frozenset[int]] = frozenset({401, 403})
_TRANSIENT_STATUS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:http\s*)?(408|429|500|502|503|504)\b", re.IGNORECASE
)
_AUTH_STATUS_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:http\s*)?(401|403)\b", re.IGNORECASE)
_RETRY_AFTER_RE: Final[re.Pattern[str]] = re.compile(
    r"retry[-_\s]?after[:=\s]+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE
)


def parse_retry_after_value(raw: object) -> float | None:
    """Parse an HTTP ``Retry-After`` header value (seconds or RFC HTTP-date)."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) and val >= 0.0 else None
    if not isinstance(raw, str):
        return None

    stripped = raw.strip()
    if not stripped:
        return None
    try:
        numeric = float(stripped)
        return numeric if math.isfinite(numeric) and numeric >= 0.0 else None
    except ValueError:
        pass

    try:
        target_dt = parsedate_to_datetime(stripped)
    except (TypeError, ValueError):
        return None
    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=UTC)
    delta = (target_dt - datetime.now(UTC)).total_seconds()
    return max(0.0, delta)


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    chain: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__
    return chain


def extract_http_details(exc: BaseException) -> tuple[int | None, float | None]:
    """Extract optional ``(status_code, retry_after_seconds)`` across an exception chain."""
    status_code: int | None = None
    retry_after: float | None = None

    for item in _iter_exception_chain(exc):
        if retry_after is None:
            direct_ra = getattr(item, "retry_after", None)
            retry_after = parse_retry_after_value(direct_ra)

        resp = getattr(item, "response", None)
        if resp is not None:
            if status_code is None:
                raw_status = getattr(resp, "status_code", None)
                if isinstance(raw_status, int) and not isinstance(raw_status, bool):
                    status_code = raw_status
            if retry_after is None:
                headers = getattr(resp, "headers", None)
                if isinstance(headers, Mapping):
                    raw_hdr = headers.get("Retry-After") or headers.get("retry-after")
                    retry_after = parse_retry_after_value(raw_hdr)

        if status_code is None:
            raw_code = getattr(item, "status_code", None)
            if isinstance(raw_code, int) and not isinstance(raw_code, bool):
                status_code = raw_code

        msg = str(item)
        if retry_after is None:
            match = _RETRY_AFTER_RE.search(msg)
            if match:
                retry_after = parse_retry_after_value(match.group(1))

    return status_code, retry_after


def raise_classified_provider_error(
    exc: Exception,
    target: str,
    context_label: str = "retrieve data",
) -> NoReturn:
    """Translate a provider exception into an auth, rate-limit, transient, or generic error."""
    if isinstance(
        exc,
        (ProviderAuthError, ProviderRateLimitError, TransientProviderError),
    ):
        raise exc

    status_code, retry_after = extract_http_details(exc)
    message = str(exc).lower()

    if status_code in _AUTH_HTTP_STATUSES or (
        _AUTH_STATUS_RE.search(message)
        or "unauthorized" in message
        or "forbidden" in message
        or "invalid api key" in message
        or "authentication failed" in message
    ):
        raise ProviderAuthError(f"Authentication failed for {target}.") from exc

    if (
        status_code == 429
        or "429" in message
        or "rate limit" in message
        or "too many requests" in message
    ):
        raise ProviderRateLimitError(
            f"yfinance rate limit reached for {target}.",
            retry_after=retry_after,
        ) from exc

    chain = _iter_exception_chain(exc)
    is_network_transient = any(isinstance(item, (TimeoutError, ConnectionError)) for item in chain)
    if (
        is_network_transient
        or (status_code is not None and status_code in _RETRYABLE_HTTP_STATUSES)
        or _TRANSIENT_STATUS_RE.search(message) is not None
        or "timed out" in message
        or "timeout" in message
        or "connection reset" in message
        or "connection aborted" in message
        or "connection refused" in message
        or "temporarily unavailable" in message
        or "service unavailable" in message
        or "bad gateway" in message
        or "gateway timeout" in message
    ):
        raise TransientProviderError(
            f"Transient provider failure while trying to {context_label} for {target}: {exc}",
            retry_after=retry_after,
            status_code=status_code,
        ) from exc

    raise DataProviderError(f"Failed to {context_label} for {target}.") from exc
