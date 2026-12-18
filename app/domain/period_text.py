"""Approximate dates and historical expressions to a year range (local rules, no model).

"around 1990s", "early 60s", "late 1970s", "1961-1970", "from 1961", "until 1996", "19th century", "WWII",
"Soviet times", "Weimar", Ukrainian / Russian decades ("90-ті", "1990-х", "в 80-х"). Unknown text gives None: the
caller asks or uses the model's reading. Two-digit decades are read as the 1900s ("the 60s").
"""

from __future__ import annotations

import re
from dataclasses import dataclass

EVENTS = {  # historical expressions: (from, to)
    r"\b(ww ?ii|wwii|ww2|world war (ii|2|two)|second world war|друга світова|второй мировой|вторая мировая)\b":
        (1939, 1945),
    r"\b(ww ?i|wwi|ww1|world war (i|1|one)|first world war|перша світова|первой мировой|первая мировая)\b":
        (1914, 1918),
    r"\b(soviet times|soviet era|ussr times|радянськ\w*|советск\w* (время|времен\w*))\b": (1922, 1991),
    r"\b(weimar)\b": (1919, 1933),
    r"\b(hyperinflation in germany|german hyperinflation)\b": (1921, 1923),
    r"\b(third reich|nazi germany)\b": (1933, 1945),
    r"\b(perestroika|перестройк\w*|перебудов\w*)\b": (1985, 1991),
}


@dataclass
class Period:
    year_from: int | None
    year_to: int | None
    approximate: bool
    reading: str  # how the text was read, in our words

    def to_dict(self) -> dict:
        return {"year_from": self.year_from, "year_to": self.year_to, "approximate": self.approximate,
                "reading": self.reading}


def _century(number: int) -> tuple[int, int]:
    return (number - 1) * 100 + 1, number * 100


def read_period(text: str, this_year: int = 2026) -> Period | None:
    t = (text or "").lower().strip()
    if not t:
        return None
    approximate = bool(re.search(r"\b(around|about|circa|ca\.?|roughly|approximately|maybe|близько|около|приблизно)\b",
                                 t))
    for pattern, (low, high) in EVENTS.items():
        if re.search(pattern, t):
            return Period(low, high, True, f"historical period {low}-{high}")
    if m := re.search(r"\b(1[5-9]\d\d|20\d\d)\s*(?:-|–|to|until|till|—|до|по)\s*(1[5-9]\d\d|20\d\d)\b", t):
        low, high = sorted((int(m.group(1)), int(m.group(2))))
        return Period(low, high, approximate, f"{low}-{high}")
    if m := re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s*(?:century|cent\.?|століття|век\w*)", t):
        low, high = _century(int(m.group(1)))
        return Period(low, high, True, f"century {m.group(1)}")
    decade = re.search(r"(?:\b|^)(early|mid|late|рані|ранні|начал\w*|кін\w*|конц\w*|середин\w*)?\s*"
                       r"(?:the\s+)?'?(1[5-9]\d0|20\d0|\d0)\s*(?:'?s\b|-?(?:ті|те|х|ых|их|е)\b)", t)
    if decade:
        start = int(decade.group(2))
        start = 1900 + start if start < 100 else start
        part = decade.group(1) or ""
        low, high = start, start + 9
        if part.startswith(("early", "ран", "начал")):
            high = start + 3
        elif part.startswith(("late", "кін", "конц")):
            low = start + 6
        elif part.startswith(("mid", "середин")):
            low, high = start + 3, start + 6
        if approximate:
            low, high = low - 2, min(high + 2, this_year)
        return Period(low, high, True, f"{part + ' ' if part else ''}{start}s".strip())
    if m := re.search(r"\b(from|since|after|від|с|после|з)\s+(1[5-9]\d\d|20\d\d)\b", t):
        return Period(int(m.group(2)), None, approximate, f"from {m.group(2)}")
    if m := re.search(r"\b(until|till|before|up to|до|перед)\s+(1[5-9]\d\d|20\d\d)\b", t):
        return Period(None, int(m.group(2)), approximate, f"until {m.group(2)}")
    if m := re.search(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)", t):
        year = int(m.group(1))
        if approximate:
            return Period(year - 3, min(year + 3, this_year), True, f"around {year}")
        return Period(year, year, False, str(year))
    return None
