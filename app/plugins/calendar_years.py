"""Example plugin: years in other calendars printed on money, converted to our years (local arithmetic).

Many notes and coins are dated in another calendar: Islamic (AH 1400), Japanese eras (Showa 50), the Thai Buddhist
era (BE 2520), the Republic of China / Minguo (ROC 60) or the Iranian solar calendar (SH 1357).

How a plugin works (see docs/tools.md): a trusted module in this package with `register(registry)`. It is enabled by
listing it in TOOL_PLUGINS (comma separated module names; this one is on by default). The registry gives it a stable
name, typed arguments, a settings switch and the same permission checks as built-in tools; graph routing is not
touched. No user-uploaded code is ever loaded.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.tools.registry import ToolContext, ToolRegistry, ToolSpec

JAPANESE_ERAS = {"meiji": 1868, "taisho": 1912, "showa": 1926, "heisei": 1989, "reiwa": 2019}


class CalendarArgs(BaseModel):
    year: int = Field(ge=1, le=3000, description="the year as printed")
    calendar: Literal["islamic", "japanese", "thai_buddhist", "minguo", "iranian_solar"]
    era: str | None = Field(None, description="Japanese era name, e.g. 'Showa'")


def convert(context: ToolContext | None, args: CalendarArgs) -> dict:
    if args.calendar == "islamic":  # lunar years are shorter: an AH year spans two of ours
        start = int(args.year * 0.970229 + 621.5643)
        return {"year_from": start, "year_to": start + 1, "note": "an Islamic year overlaps two of our years"}
    if args.calendar == "japanese":
        base = JAPANESE_ERAS.get((args.era or "").lower())
        if base is None:
            return {"error": f"unknown era; known: {', '.join(JAPANESE_ERAS)}"}
        return {"year_from": base + args.year - 1, "year_to": base + args.year - 1}
    if args.calendar == "thai_buddhist":
        return {"year_from": args.year - 543, "year_to": args.year - 543}
    if args.calendar == "minguo":
        return {"year_from": args.year + 1911, "year_to": args.year + 1911}
    return {"year_from": args.year + 621, "year_to": args.year + 622,
            "note": "an Iranian solar year starts in March: it overlaps two of our years"}


def register(registry: ToolRegistry) -> None:
    registry.register(ToolSpec(
        "convert_calendar_year", "Convert a year printed in another calendar (Islamic AH, Japanese era, Thai "
        "Buddhist BE, Minguo/ROC, Iranian solar SH) to our years.", CalendarArgs, convert, "our year range",
        title="Years in other calendars", group="Plugins", plugin=__name__))
