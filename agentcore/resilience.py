"""Timeouts, retries with exponential backoff, and circuit breakers."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any


class TransientError(Exception):
    """Worth retrying: rate limits, 5xx, dropped connections."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class CircuitOpenError(Exception):
    """The dependency failed repeatedly; calls are refused until the cooldown has passed."""


TRANSIENT = (TransientError, TimeoutError, ConnectionError)


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 3
    base_delay_s: float = 0.2
    max_delay_s: float = 5.0

    def delay(self, attempt: int, retry_after: float | None = None) -> float:
        """Exponential backoff with full jitter; a server's Retry-After wins if it is longer."""
        backoff = random.uniform(0, min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1)))
        return max(backoff, min(retry_after or 0, self.max_delay_s))


class CircuitBreaker:
    """closed -> (threshold consecutive failures) -> open -> (cooldown) -> half-open: one trial call."""

    def __init__(self, threshold: int = 5, cooldown_s: float = 15.0, clock=time.monotonic):
        self.threshold, self.cooldown_s, self.clock = threshold, cooldown_s, clock
        self.failures = 0
        self.opened_at: float | None = None
        self._trial = False

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.cooldown_s else "open"

    def before_call(self, name: str = "dependency") -> None:
        state = self.state
        if state == "open" or (state == "half_open" and self._trial):
            raise CircuitOpenError(f"circuit for {name} is open after {self.failures} failures")
        if state == "half_open":
            self._trial = True

    def success(self) -> None:
        self.failures, self.opened_at, self._trial = 0, None, False

    def failure(self) -> bool:
        """Record a failure; True if this one opened the circuit."""
        self.failures += 1
        was_open = self.opened_at is not None
        self._trial = False
        if was_open or self.failures >= self.threshold:
            self.opened_at = self.clock()
            return not was_open
        return False

    def release(self) -> None:
        """The call ended without telling us anything about the dependency (cancelled)."""
        self._trial = False


async def guarded_call(
    fn: Callable[[], Awaitable[Any]],
    *,
    name: str,
    timeout_s: float,
    retry: RetryPolicy,
    breaker: CircuitBreaker,
    retryable: bool = True,
    on_retry: Callable[[int, BaseException, float], Awaitable[None]] | None = None,
    on_open: Callable[[], None] | None = None,
) -> Any:
    """Run `fn` with a per-attempt timeout, retries on transient errors and a circuit breaker.

    Only transient errors count against the breaker: a tool that reports "file not found" is healthy.
    """
    attempt = 0
    while True:
        attempt += 1
        breaker.before_call(name)
        try:
            result = await asyncio.wait_for(fn(), timeout_s)
        except TRANSIENT as e:
            if breaker.failure() and on_open:
                on_open()
            if isinstance(e, TimeoutError) and not str(e):
                e = TimeoutError(f"{name} timed out after {timeout_s:g} s")
            if not retryable or attempt >= retry.attempts:
                raise e from None
            delay = retry.delay(attempt, getattr(e, "retry_after", None))
            if on_retry:
                await on_retry(attempt, e, delay)
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            breaker.release()
            raise
        except Exception:
            breaker.success()
            raise
        else:
            breaker.success()
            return result
