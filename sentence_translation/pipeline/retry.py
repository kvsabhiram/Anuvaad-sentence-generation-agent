"""Generic retry-with-backoff wrapper for transient API failures.

This handles *transport* failures (rate limits, timeouts, 5xx errors) for any
LLM/embedding call. It is unrelated to the pipeline-level retries in
orchestrator.py, which re-attempt the WORK (a translation or a generation
round) rather than a single HTTP call.
"""

from __future__ import annotations

import logging
import random
import threading
from typing import Callable, TypeVar

from google.auth import exceptions as auth_exceptions
from google.genai import errors as genai_errors

T = TypeVar("T")

logger = logging.getLogger("pipeline.retry")

# Client errors that fail identically on every retry. Classified by status code,
# not message text: a mistyped location returns an HTML 404 whose text reads
# "404 Not Found." rather than the JSON "NOT_FOUND" status. 408 and 429 are
# deliberately absent -- both clear up on their own.
_PERMANENT_HTTP_CODES = frozenset({400, 401, 403, 404})

# Token-refresh failures that need a human, as opposed to a network blip while
# refreshing. "status: 404" is the metadata server on a VM with no service
# account attached.
_PERMANENT_REFRESH_MARKERS = (
    "invalid_client",
    "unauthorized_client",
    "deleted_client",
    "status: 404",
)

# Message-text fallback, for failures that do not surface as the typed errors
# above. Deliberately narrow: anything not positively identified as permanent is
# treated as transient, because abandoning a multi-hour run over a misread error
# is worse than a few wasted retries.
_PERMANENT_ERROR_MARKERS = (
    "prepayment credits are depleted",
    "api key not valid",
    "api_key_invalid",
    "permission_denied",
    "default credentials were not found",
    "reauthentication is needed",
    "invalid_grant",
    "invalid_rapt",
    "401 unauthenticated",
    "400 invalid_argument",
    "404 not_found",
    # Sarvam: 402 is an empty credit balance, which no amount of backoff fixes.
    # Its 403 is already covered by "api key not valid" above.
    "insufficient_quota_error",
)


def is_permanent(exc: BaseException) -> bool:
    # Missing, moved or unreadable Application Default Credentials.
    if isinstance(exc, auth_exceptions.DefaultCredentialsError):
        return True
    if isinstance(exc, genai_errors.ClientError) and exc.code in _PERMANENT_HTTP_CODES:
        return True
    text = str(exc).lower()
    if isinstance(exc, auth_exceptions.RefreshError) and any(m in text for m in _PERMANENT_REFRESH_MARKERS):
        return True
    return any(marker in text for marker in _PERMANENT_ERROR_MARKERS)


# Set when a permanent failure has stopped the run, so threads parked in a
# sleep can wake and bail instead of being waited on.
#
# Without this, an abort hung for minutes: ThreadPoolExecutor.shutdown cannot
# cancel a future that has already STARTED, and the Sarvam throttle advances its
# next-slot clock once per queued request -- 16 workers x 25 sentences at 60
# requests/minute leaves the last worker in a single ~400-second sleep. Observed
# on 2026-10-31: a Kashmiri run aborted on a 403 and sat with 64 threads in
# futex_wait for over six minutes, looking to anyone checking `ps` like a live
# run still doing work.
abort = threading.Event()


def interruptible_sleep(seconds: float) -> bool:
    """Sleep unless/until the run is aborting. True if it slept the full time.

    Every sleep on a worker thread should go through this. A bare time.sleep
    cannot be interrupted, so it decides how long an abort takes to surface.
    """
    if seconds <= 0:
        return True
    return not abort.wait(timeout=seconds)


def call_with_backoff(
    fn: Callable[[], T],
    max_attempts: int = 4,
    base_backoff_seconds: float = 2.0,
    max_backoff_seconds: float = 30.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    last_error: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except retry_on as exc:  # noqa: BLE001 - intentionally broad, caller narrows via retry_on
            last_error = exc
            if is_permanent(exc):
                logger.error("permanent failure, not retrying: %s", exc)
                break
            if attempt == max_attempts:
                break
            sleep_for = min(base_backoff_seconds * (2 ** (attempt - 1)), max_backoff_seconds)
            sleep_for *= 1 + random.uniform(-0.2, 0.2)  # jitter
            logger.warning(
                "attempt %d/%d failed (%s); retrying in %.1fs",
                attempt,
                max_attempts,
                exc,
                sleep_for,
            )
            interruptible_sleep(sleep_for)
    assert last_error is not None
    raise last_error
