"""Deterministic bounded retry policy for transient external provider failures."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from app.core.config import settings
from app.core.exceptions import (
    DataNotFoundError,
    DataQualityError,
    InstrumentNotFoundError,
    ProviderAuthError,
    ProviderRateLimitError,
    RepositoryError,
    TransientProviderError,
)
from app.infrastructure.providers._http_errors import extract_http_details

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential-backoff policy with optional ``Retry-After`` support."""

    max_attempts: int = settings.INGESTION_RETRY_MAX_ATTEMPTS
    initial_delay_seconds: float = settings.INGESTION_RETRY_INITIAL_DELAY_SECONDS
    backoff_multiplier: float = settings.INGESTION_RETRY_BACKOFF_MULTIPLIER
    max_delay_seconds: float = settings.INGESTION_RETRY_MAX_DELAY_SECONDS

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise TypeError(
                f"max_attempts must be an integer, got {type(self.max_attempts).__name__}"
            )
        if self.max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {self.max_attempts}")

        for name, value in [
            ("initial_delay_seconds", self.initial_delay_seconds),
            ("backoff_multiplier", self.backoff_multiplier),
            ("max_delay_seconds", self.max_delay_seconds),
        ]:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite, got {value}")

        if self.initial_delay_seconds < 0:
            raise ValueError("initial_delay_seconds cannot be negative")
        if self.backoff_multiplier < 1.0:
            raise ValueError("backoff_multiplier must be >= 1.0")
        if self.max_delay_seconds < 0:
            raise ValueError("max_delay_seconds cannot be negative")
        if self.max_delay_seconds < self.initial_delay_seconds:
            raise ValueError(
                f"max_delay_seconds ({self.max_delay_seconds}) cannot be less than "
                f"initial_delay_seconds ({self.initial_delay_seconds})"
            )


def is_retryable_provider_error(exc: BaseException) -> bool:
    """Return True strictly for genuinely transient provider failures."""
    if isinstance(
        exc,
        (
            ProviderAuthError,
            DataQualityError,
            InstrumentNotFoundError,
            DataNotFoundError,
            RepositoryError,
            ValueError,
            TypeError,
        ),
    ):
        return False

    return isinstance(
        exc,
        (
            ProviderRateLimitError,
            TransientProviderError,
            TimeoutError,
            ConnectionError,
        ),
    )


def compute_retry_delay(
    attempt: int,
    exc: BaseException,
    policy: RetryPolicy,
) -> float:
    """Compute sleep duration for failed ``attempt`` (1-indexed), respecting ``Retry-After``."""
    exponent = max(0, attempt - 1)
    exp_delay = min(
        float(policy.initial_delay_seconds) * (float(policy.backoff_multiplier) ** exponent),
        float(policy.max_delay_seconds),
    )
    _, retry_after = extract_http_details(exc)
    if retry_after is None:
        return exp_delay
    return min(max(retry_after, exp_delay), float(policy.max_delay_seconds))


def execute_with_retry[T](
    operation: Callable[[], T],
    *,
    policy: RetryPolicy | None = None,
    sleep: Callable[[float], None] = time.sleep,
    operation_name: str = "provider call",
) -> T:
    """Execute ``operation`` with bounded retries on transient provider failures only."""
    effective_policy = policy if policy is not None else RetryPolicy()

    for attempt in range(1, effective_policy.max_attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if not is_retryable_provider_error(exc) or attempt >= effective_policy.max_attempts:
                raise

            delay = compute_retry_delay(attempt, exc, effective_policy)
            logger.warning(
                "Transient failure during %s (attempt %d/%d): %s; retrying in %.3fs",
                operation_name,
                attempt,
                effective_policy.max_attempts,
                exc,
                delay,
            )
            if delay > 0.0:
                sleep(delay)

    raise AssertionError("unreachable")  # pragma: no cover
