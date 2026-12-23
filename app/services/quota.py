"""The shared monthly catalog (Numista) allowance: reserved atomically BEFORE every HTTP attempt.

Counted: every attempt that leaves the process, whatever its outcome (success, 404, error, timeout, 429). Not
counted: tool calls, cache hits, trace entries. Only aggregate numbers are stored (provider, period, counts): no
catalog content, no customer text.

Configuration (see docs/operations.md):
* limits.numista.monthly (config.yaml): the plan's allowance per period.
* limits.numista.safety_reserve: kept back for the owner: the app stops at limit - reserve.
* limits.numista.customer_daily: requests one customer may cause per UTC day.
* NUMISTA_USAGE_OFFSET (environment): "YYYY-MM:N": N requests made in that period OUTSIDE this app's counting (the dashboard
  showed more than we counted). Applies to that period only, so it never becomes a recurring offset, and it
  replaces (never adds to) an earlier offset for the same period.
The period is the calendar month in UTC (an assumption: check the provider's reset rule).

`InMemoryQuota` is for local runs and tests (per process). `PostgresQuota` is for deployments: one row per
(provider, period), updated with a single conditional UPDATE, so concurrent threads, processes and restarts
share one count. If the store cannot be reached, real traffic is refused (fail closed).

Per-customer daily counters (catalog lookups, AI model calls, shop searches) are kept under a keyed pseudonym of
the account (`counter_key`: HMAC-SHA256 with the app's secret key), never the Google account id, and only for the
current UTC day: `purge()` (the service's janitor, every few minutes) deletes earlier days. They are not deleted
with the account, so removing an account and signing in again does not reset today's limits; by the next UTC day
they are gone.
"""

from __future__ import annotations

import hashlib
import hmac
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from config import NumistaLimits

PROVIDER = "numista"


class QuotaRefused(RuntimeError):
    """No allowance for this attempt. `reason`: monthly, user_daily, store_unavailable, rate_limited."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class QuotaPolicy:
    monthly_limit: int = 2000
    safety_reserve: int = 100
    user_daily_limit: int = 40
    offset_period: str | None = None
    offset: int = 0

    @classmethod
    def from_settings(cls, limits: NumistaLimits, usage_offset: str | None) -> QuotaPolicy:
        period, offset = None, 0
        if usage_offset:
            period, _, count = usage_offset.partition(":")
            if not (len(period) == 7 and period[4] == "-" and count.strip().isdigit()):
                raise ValueError("NUMISTA_USAGE_OFFSET must look like 2026-12:300")
            offset = int(count)
        return cls(monthly_limit=limits.monthly, safety_reserve=limits.safety_reserve,
                   user_daily_limit=limits.customer_daily, offset_period=period, offset=offset)

    def usable(self, period: str) -> int:
        """What this app may still use in the period, before counting its own requests."""
        external = self.offset if period == self.offset_period else 0
        return max(0, self.monthly_limit - self.safety_reserve - external)


def period_of(now: datetime) -> str:
    return now.astimezone(UTC).strftime("%Y-%m")


def day_of(now: datetime) -> str:
    return now.astimezone(UTC).strftime("%Y-%m-%d")


PSEUDONYM_PREFIX = "p:"


def counter_key(secret: str | bytes, user_id: str) -> str:
    """The pseudonym a customer's daily counters are stored under: stable for an account (also after it is removed
    and created again), not reversible without the app's secret key."""
    key = secret.encode("utf-8") if isinstance(secret, str) else secret
    return PSEUDONYM_PREFIX + hmac.new(key, user_id.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def purge_user_counters(pool, provider: str, today: str, key: Callable[[str], str]) -> None:
    """Deletes the daily counters of earlier days, and stores counters of today written under a raw account id (by
    versions before the pseudonyms) under the pseudonym instead, adding them up, so no limit is reset."""
    with pool.connection() as conn, conn.transaction():
        conn.execute("DELETE FROM api_quota_user WHERE provider = %s AND day < %s", (provider, today))
        legacy = conn.execute("SELECT user_id, day, used FROM api_quota_user WHERE provider = %s "
                              "AND user_id NOT LIKE 'p:%%'", (provider,)).fetchall()
        for row in legacy:
            conn.execute("INSERT INTO api_quota_user (provider, user_id, day, used) VALUES (%s, %s, %s, %s) "
                         "ON CONFLICT (provider, user_id, day) DO UPDATE SET used = api_quota_user.used + "
                         "EXCLUDED.used", (provider, key(row["user_id"]), row["day"], row["used"]))
            conn.execute("DELETE FROM api_quota_user WHERE provider = %s AND user_id = %s AND day = %s",
                         (provider, row["user_id"], row["day"]))


class Quota(Protocol):
    def reserve(self, user_id: str | None, family: str) -> None:
        """Count one attempt, or raise QuotaRefused. Called before the request is sent."""

    def status(self) -> dict:
        """Counts for the developer view: period, used by the app, usable, remaining."""

    def purge(self) -> None:
        """Deletes the per-customer counters of earlier days."""


class InMemoryQuota:
    def __init__(self, policy: QuotaPolicy | None = None, now=lambda: datetime.now(UTC), secret: str = "") -> None:
        self.policy = policy or QuotaPolicy()
        self._now = now
        self._secret = secret
        self._lock = threading.Lock()
        self._used: dict[str, int] = {}
        self._users: dict[tuple[str, str], int] = {}
        self.by_family: dict[str, int] = {}

    def reserve(self, user_id: str | None, family: str) -> None:
        now = self._now()
        period, day = period_of(now), day_of(now)
        user_id = counter_key(self._secret, user_id) if user_id else None
        with self._lock:
            if self._used.get(period, 0) + 1 > self.policy.usable(period):
                raise QuotaRefused("monthly", "The catalog's monthly allowance for this app is used up.")
            if user_id and self._users.get((user_id, day), 0) + 1 > self.policy.user_daily_limit:
                raise QuotaRefused("user_daily", "You have reached today's limit of catalog lookups.")
            self._used[period] = self._used.get(period, 0) + 1
            if user_id:
                self._users[(user_id, day)] = self._users.get((user_id, day), 0) + 1
            self.by_family[family] = self.by_family.get(family, 0) + 1

    def status(self) -> dict:
        period = period_of(self._now())
        used = self._used.get(period, 0)
        usable = self.policy.usable(period)
        return {"period": period, "used_by_app": used, "usable": usable, "remaining": max(0, usable - used),
                "by_family": dict(self.by_family), "store": "memory"}

    def purge(self) -> None:
        today = day_of(self._now())
        with self._lock:
            self._users = {k: v for k, v in self._users.items() if k[1] >= today}


class PostgresQuota:
    """Aggregate counters only (tables api_quota, api_quota_user: app/db.py)."""

    def __init__(self, pool, policy: QuotaPolicy | None = None, now=lambda: datetime.now(UTC),
                 secret: str = "") -> None:
        self._pool = pool
        self.policy = policy or QuotaPolicy()
        self._now = now
        self._secret = secret

    def purge(self) -> None:
        purge_user_counters(self._pool, PROVIDER, day_of(self._now()), lambda u: counter_key(self._secret, u))

    def reserve(self, user_id: str | None, family: str) -> None:
        now = self._now()
        period, day = period_of(now), day_of(now)
        user_id = counter_key(self._secret, user_id) if user_id else None
        usable = self.policy.usable(period)
        try:
            with self._pool.connection() as conn, conn.transaction():
                conn.execute("INSERT INTO api_quota (provider, period, used) VALUES (%s, %s, 0) "
                             "ON CONFLICT DO NOTHING", (PROVIDER, period))
                row = conn.execute(
                    "UPDATE api_quota SET used = used + 1, updated_at = now() "
                    "WHERE provider = %s AND period = %s AND used + 1 <= %s RETURNING used",
                    (PROVIDER, period, usable)).fetchone()
                if row is None:
                    raise QuotaRefused("monthly", "The catalog's monthly allowance for this app is used up.")
                if user_id:
                    conn.execute("INSERT INTO api_quota_user (provider, user_id, day, used) VALUES (%s, %s, %s, 0) "
                                 "ON CONFLICT DO NOTHING", (PROVIDER, user_id, day))
                    user_row = conn.execute(
                        "UPDATE api_quota_user SET used = used + 1 WHERE provider = %s AND user_id = %s "
                        "AND day = %s AND used + 1 <= %s RETURNING used",
                        (PROVIDER, user_id, day, self.policy.user_daily_limit)).fetchone()
                    if user_row is None:  # the whole transaction (also the monthly count) is rolled back
                        raise QuotaRefused("user_daily", "You have reached today's limit of catalog lookups.")
                conn.execute("INSERT INTO api_quota_family (provider, period, family, used) VALUES (%s, %s, %s, 1) "
                             "ON CONFLICT (provider, period, family) DO UPDATE SET used = api_quota_family.used + 1",
                             (PROVIDER, period, family))
        except QuotaRefused:
            raise
        except Exception as error:  # the count cannot be trusted: no real traffic
            raise QuotaRefused("store_unavailable",
                               "Catalog lookups are paused: the request counter is not available.") from error

    def status(self) -> dict:
        period = period_of(self._now())
        usable = self.policy.usable(period)
        try:
            with self._pool.connection() as conn:
                row = conn.execute("SELECT used FROM api_quota WHERE provider = %s AND period = %s",
                                   (PROVIDER, period)).fetchone()
                families = conn.execute("SELECT family, used FROM api_quota_family WHERE provider = %s "
                                        "AND period = %s", (PROVIDER, period)).fetchall()
        except Exception:
            return {"period": period, "store": "postgres", "error": "unavailable"}
        used = row["used"] if row else 0
        return {"period": period, "used_by_app": used, "usable": usable, "remaining": max(0, usable - used),
                "by_family": {f["family"]: f["used"] for f in families}, "store": "postgres"}


# --- AI model calls per customer and UTC day (the OpenRouter key). Checked before an action, counted after it with
#     the calls it made (an action may go a few calls over). Same table as the catalog's per-customer counts.
MODEL_PROVIDER = "openrouter"
MODEL_LIMIT_MESSAGE = "You have reached today's limit of AI answers. Please come back tomorrow."
# Shop searches (Tavily and OpenRouter web search together) per customer and UTC day: the same table.
SHOP_PROVIDER = "shop_search"
SHOP_LIMIT_MESSAGE = "You have used today's shop searches. Please try again tomorrow."


def _reason(provider: str) -> str:
    return "model_daily" if provider == MODEL_PROVIDER else f"{provider}_daily"


class InMemoryModelAllowance:
    """Calls per customer and UTC day of one provider (the AI model by default; also the shop searches)."""

    def __init__(self, daily_limit: int = 150, now=lambda: datetime.now(UTC), secret: str = "",
                 provider: str = MODEL_PROVIDER, message: str = MODEL_LIMIT_MESSAGE) -> None:
        self.daily_limit = daily_limit
        self.provider, self.message = provider, message
        self._now = now
        self._secret = secret
        self._lock = threading.Lock()
        self._used: dict[tuple[str, str], int] = {}

    def check(self, user_id: str) -> None:
        with self._lock:
            if self._used.get((counter_key(self._secret, user_id), day_of(self._now())), 0) >= self.daily_limit:
                raise QuotaRefused(_reason(self.provider), self.message)

    def add(self, user_id: str, calls: int) -> None:
        if calls > 0:
            key = (counter_key(self._secret, user_id), day_of(self._now()))
            with self._lock:
                self._used[key] = self._used.get(key, 0) + calls

    def reserve(self, user_id: str, calls: int = 1) -> None:
        """Check and count in one step, before the request (the shop searches: a hard limit, also for two searches
        of the same customer at once). Raises QuotaRefused when the calls do not fit."""
        key = (counter_key(self._secret, user_id), day_of(self._now()))
        with self._lock:
            if self._used.get(key, 0) + calls > self.daily_limit:
                raise QuotaRefused(_reason(self.provider), self.message)
            self._used[key] = self._used.get(key, 0) + calls

    def release(self, user_id: str, calls: int = 1) -> None:
        """A reserved request that was not sent (the provider not configured)."""
        key = (counter_key(self._secret, user_id), day_of(self._now()))
        with self._lock:
            self._used[key] = max(0, self._used.get(key, 0) - calls)

    def purge(self) -> None:
        today = day_of(self._now())
        with self._lock:
            self._used = {k: v for k, v in self._used.items() if k[1] >= today}


class PostgresModelAllowance:
    def __init__(self, pool, daily_limit: int = 150, now=lambda: datetime.now(UTC), secret: str = "",
                 provider: str = MODEL_PROVIDER, message: str = MODEL_LIMIT_MESSAGE) -> None:
        self._pool = pool
        self.daily_limit = daily_limit
        self.provider, self.message = provider, message
        self._now = now
        self._secret = secret

    def purge(self) -> None:
        purge_user_counters(self._pool, self.provider, day_of(self._now()), lambda u: counter_key(self._secret, u))

    def check(self, user_id: str) -> None:
        try:
            with self._pool.connection() as conn:
                row = conn.execute("SELECT used FROM api_quota_user WHERE provider = %s AND user_id = %s AND day = %s",
                                   (self.provider, counter_key(self._secret, user_id),
                                    day_of(self._now()))).fetchone()
        except Exception as error:  # the count cannot be trusted: no model calls (fail closed)
            raise QuotaRefused("store_unavailable", "The assistant is paused: its usage counter is not available.") \
                from error
        if row and row["used"] >= self.daily_limit:
            raise QuotaRefused(_reason(self.provider), self.message)

    def add(self, user_id: str, calls: int) -> None:
        if calls > 0:
            with self._pool.connection() as conn:
                conn.execute("INSERT INTO api_quota_user (provider, user_id, day, used) VALUES (%s, %s, %s, %s) "
                             "ON CONFLICT (provider, user_id, day) DO UPDATE SET used = api_quota_user.used + %s",
                             (self.provider, counter_key(self._secret, user_id), day_of(self._now()), calls, calls))

    def reserve(self, user_id: str, calls: int = 1) -> None:
        """Check and count in one statement (the row is locked by the upsert): two searches of the same customer at
        once cannot both take the last one. Fails closed when the counter is not available."""
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "INSERT INTO api_quota_user (provider, user_id, day, used) SELECT %s, %s, %s, %s WHERE %s <= %s "
                    "ON CONFLICT (provider, user_id, day) DO UPDATE SET used = api_quota_user.used + EXCLUDED.used "
                    "WHERE api_quota_user.used + EXCLUDED.used <= %s RETURNING used",
                    (self.provider, counter_key(self._secret, user_id), day_of(self._now()), calls, calls,
                     self.daily_limit, self.daily_limit)).fetchone()
        except Exception as error:
            raise QuotaRefused("store_unavailable", "The assistant is paused: its usage counter is not available.") \
                from error
        if row is None:
            raise QuotaRefused(_reason(self.provider), self.message)

    def release(self, user_id: str, calls: int = 1) -> None:
        """A reserved request that was not sent (the provider not configured)."""
        with self._pool.connection() as conn:
            conn.execute("UPDATE api_quota_user SET used = GREATEST(used - %s, 0) WHERE provider = %s "
                         "AND user_id = %s AND day = %s",
                         (calls, self.provider, counter_key(self._secret, user_id), day_of(self._now())))


ModelAllowance = InMemoryModelAllowance | PostgresModelAllowance
