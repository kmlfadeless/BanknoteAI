"""The customer's timezone for the times the website and the app show (a preference, Europe/Berlin by default).
Times are stored in UTC; only what is shown is converted. The zone names are the IANA ones (tzdata)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TypeGuard
from functools import cache
from zoneinfo import ZoneInfo, available_timezones

PREFERENCE = "timezone"  # models.Preferences key
DEFAULT = "Europe/Berlin"
_REGIONS = ("Africa", "America", "Antarctica", "Asia", "Atlantic", "Australia", "Europe", "Indian", "Pacific")


@cache
def names() -> tuple[str, ...]:
    """The zones a customer may choose: "UTC" and the Region/City ones, sorted (no aliases such as US/Eastern)."""
    zones = {z for z in available_timezones() if z.split("/")[0] in _REGIONS and "/" in z}
    return ("UTC", *sorted(zones))


def valid(name: object) -> TypeGuard[str]:
    return isinstance(name, str) and name in names()


def show(value: datetime | None, zone: str | None) -> str:
    """"19 Dec 2026, 19:05 CET": a stored time in the customer's zone (UTC when no zone is stored with it)."""
    if value is None:
        return ""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    local = value.astimezone(ZoneInfo(zone if valid(zone) else DEFAULT))
    return f"{local:%d %b %Y, %H:%M} {local.tzname()}"
