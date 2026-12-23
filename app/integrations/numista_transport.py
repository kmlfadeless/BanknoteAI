"""The only way to the Numista API: every HTTP attempt is metered.

Before an attempt is sent, in this order (no open turn budget means no request at all: `NoActiveBudget`):
1. an identical request already answered in this turn is reused (no attempt, nothing charged);
2. an identical request running right now in another thread is joined (single flight, no second attempt);
3. the per-turn budget is charged for its endpoint family (search, metadata, details, figures):
   `app/services/budget.py`;
4. a rate-limit pause (after a 429) refuses at once;
5. the shared monthly / per-user allowance is reserved (`app/services/quota.py`).
Then exactly one attempt: no retries, no redirects. Timeouts and errors were already counted (step 5).
A 429 stops all catalog traffic of this process for RATE_LIMIT_PAUSE seconds (no retry storms).

Logged: the endpoint family, our outcome and the time. Never the parameters' catalog values, never responses.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import requests

from app.services import budget as budgets
from app.services.quota import Quota, QuotaRefused

log = logging.getLogger(__name__)

API = "https://api.numista.com/v3"
RATE_LIMIT_PAUSE = 15 * 60


class CatalogUnavailable(RuntimeError):
    """The catalog cannot be used for this request. `reason`: network, timeout, http_<code>, rate_limited,
    quota_<reason>, budget_<resource>, not_configured. The message is ours, safe to show."""

    def __init__(self, reason: str = "unavailable", message: str = "The catalog is not available right now."):
        super().__init__(message)
        self.reason = reason


FLIGHT_KEEP_SECONDS = 60  # how long a finished request's outcome is kept for threads that joined it


class MeteredTransport:
    def __init__(self, api_key: str, quota: Quota, session: requests.Session | None = None, timeout: float = 15,
                 clock=time.monotonic) -> None:
        self._session = session or requests.Session()
        self._session.headers.update({"Numista-API-Key": api_key})
        self._session.max_redirects = 0
        self._quota = quota
        self._timeout = timeout
        self._clock = clock
        self._lock = threading.Lock()
        self._in_flight: dict[tuple, threading.Event] = {}
        self._flight_results: dict[tuple, tuple[bool, Any, float]] = {}
        self._paused_until = 0.0
        self.attempts: dict[str, int] = {}  # per endpoint family, this process

    def get(self, path: str, params: dict | None, family: str, user_id: str | None = None) -> Any:
        """The decoded JSON, or None for a 404 (known absent). Raises CatalogUnavailable."""
        turn = budgets.require()
        key = (path, tuple(sorted((params or {}).items())))
        if key in turn.responses:
            turn.note(family=family, outcome="reused")
            return turn.responses[key]
        with self._lock:
            now = self._clock()
            self._drop_old(now)
            event = self._in_flight.get(key)
            leader = event is None
            if event is None:
                event = self._in_flight[key] = threading.Event()
        if not leader:  # the same request is on its way: wait for it instead of sending another
            event.wait(self._timeout + 5)
            ok, value, _ = self._flight_results.get(
                key, (False, CatalogUnavailable("network", "The catalog did not answer."), 0.0))
            turn.note(family=family, outcome="joined")
            if ok:
                turn.responses[key] = value
                return value
            raise value
        try:
            ok, value = True, self._send(path, params, family, turn, user_id)
            turn.responses[key] = value
            return value
        except CatalogUnavailable as error:
            ok, value = False, error
            raise
        finally:
            with self._lock:
                self._flight_results[key] = (ok, value, self._clock())
                self._in_flight.pop(key, None)
            event.set()

    def _drop_old(self, now: float) -> None:
        for old in [k for k, (_, _, at) in self._flight_results.items() if now - at > FLIGHT_KEEP_SECONDS]:
            del self._flight_results[old]

    def purge(self) -> None:
        """Scheduled: a finished answer (catalog data) leaves memory also when no further request is made."""
        with self._lock:
            self._drop_old(self._clock())

    def _send(self, path: str, params: dict | None, family: str, turn: budgets.TurnBudget,
              user_id: str | None) -> Any:
        try:
            turn.charge_family(family)
        except budgets.BudgetExhausted as error:
            raise CatalogUnavailable(f"budget_{error.resource}", "This step may not ask the catalog again.") from None
        if self._clock() < self._paused_until:
            raise CatalogUnavailable("rate_limited", "The catalog asked us to slow down. Please try again later.")
        try:
            self._quota.reserve(user_id or turn.user_id, family)
        except QuotaRefused as error:
            raise CatalogUnavailable(f"quota_{error.reason}", str(error)) from None
        with self._lock:
            self.attempts[family] = self.attempts.get(family, 0) + 1
        started = self._clock()
        outcome = "error"
        try:
            response = self._session.get(f"{API}{path}", params=params, timeout=self._timeout, allow_redirects=False)
            outcome = f"http_{response.status_code}"
        except requests.Timeout:
            outcome = "timeout"
            raise CatalogUnavailable("timeout", "The catalog did not answer in time.") from None
        except requests.RequestException:
            outcome = "network"
            raise CatalogUnavailable("network", "The catalog is not reachable right now.") from None
        finally:
            took = int((self._clock() - started) * 1000)
            turn.note(family=family, outcome=outcome, ms=took)
            log.info("numista %s attempt: %s in %d ms", family, outcome, took)
        status = response.status_code
        if status == 404:
            return None
        if status == 429:
            with self._lock:
                self._paused_until = self._clock() + RATE_LIMIT_PAUSE
            raise CatalogUnavailable("rate_limited", "The catalog's request limit was reached. Please try later.")
        if status in (401, 403):
            raise CatalogUnavailable(f"http_{status}", "The catalog refused our key.")
        if not response.ok:
            raise CatalogUnavailable(f"http_{status}", "The catalog answered with an error.")
        try:
            return response.json()
        except ValueError:
            raise CatalogUnavailable("bad_response", "The catalog sent an unreadable answer.") from None
