"""Example plugin: years in other calendars printed on money, converted to our years (local arithmetic).

Many notes and coins are dated in another calendar: Islamic (AH 1400), Japanese eras (Showa 50), the Thai Buddhist
era (BE 2520), the Republic of China / Minguo (ROC 60) or the Iranian solar calendar (SH 1357).

How a plugin works (see docs/tools.md): a trusted module in this package with an ordinary LangChain `@tool` and
`register(registry)`. It is enabled by listing it in DEFAULT_PLUGINS (app/plugins/__init__.py; this one is on). The
registry gives it the same permission checks and budget as the built-in tools; an agent offers it when its tool group
names it (app/tools/builtin.py). Graph routing is not touched. No user-uploaded code is ever loaded.
"""

from __future__ import annotations

from typing import Literal

from langchain.tools import tool
from pydantic import BaseModel, Field

from app.tools.registry import ToolRegistry, ToolSpec

JAPANESE_ERAS = {"meiji": 1868, "taisho": 1912, "showa": 1926, "heisei": 1989, "reiwa": 2019}


class CalendarArgs(BaseModel):
    year: int = Field(ge=1, le=3000, description="the year as printed")
    calendar: Literal["islamic", "japanese", "thai_buddhist", "minguo", "iranian_solar"]
    era: str | None = Field(None, description="Japanese era name, e.g. 'Showa'")


@tool(args_schema=CalendarArgs)
def convert_calendar_year(year: int, calendar: str, era: str | None = None) -> dict:
    """Convert a year printed in another calendar (Islamic AH, Japanese era, Thai Buddhist BE, Minguo/ROC, Iranian \
solar SH) to our years."""
    if calendar == "islamic":  # lunar years are shorter: an AH year spans two of ours
        start = int(year * 0.970229 + 621.5643)
        return {"year_from": start, "year_to": start + 1, "note": "an Islamic year overlaps two of our years"}
    if calendar == "japanese":
        base = JAPANESE_ERAS.get((era or "").lower())
        if base is None:
            return {"error": f"unknown era; known: {', '.join(JAPANESE_ERAS)}"}
        return {"year_from": base + year - 1, "year_to": base + year - 1}
    if calendar == "thai_buddhist":
        return {"year_from": year - 543, "year_to": year - 543}
    if calendar == "minguo":
        return {"year_from": year + 1911, "year_to": year + 1911}
    return {"year_from": year + 621, "year_to": year + 622,
            "note": "an Iranian solar year starts in March: it overlaps two of our years"}


def register(registry: ToolRegistry) -> None:
    registry.register(ToolSpec(convert_calendar_year, title="Years in other calendars", group="Plugins",
                               plugin=__name__))
