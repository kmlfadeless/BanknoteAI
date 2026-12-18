"""Face values read from text: our own conservative parser (no catalog or LLM involvement).

"1,000,000 Karbovantsiv" -> 1000000; "5 000 Mark" -> 5000; "1/2 Penny" -> 0.5; "2½ Shillings" -> 2.5;
"10 Trillion Dollars" -> 1e13; "0.5" / "2,5" -> 0.5 / 2.5.
A four-digit number that looks like a year (1600-2100) counts as a value only when a word follows it directly
("1000 Mark"), never at the end or before punctuation ("Notgeld 1923", "100 Hryven, 2014" -> 100).
Unknown stays unknown: None, never a guess.
"""

from __future__ import annotations

import re

_GROUPED = re.compile(r"(?<![\d/])\d{1,3}(?:([,.'’   ])\d{3})(?:\1\d{3})*(?![\d/])")
_FRACTION = re.compile(r"(?<![\d/])(\d+)\s*/\s*(\d+)(?![\d/])")
_VULGAR = {"½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": 0.125}
_PLAIN = re.compile(r"(?<![\d/])\d+(?:[.,]\d{1,2}(?!\d))?(?![\d/])")
MULTIPLIERS = {"thousand": 1e3, "million": 1e6, "mln": 1e6, "millions": 1e6, "billion": 1e9, "milliard": 1e9,
               "billions": 1e9, "trillion": 1e12, "trillions": 1e12}


def _multiplier(rest: str) -> float:
    word = re.match(r"\s*([a-z]+)", rest.lower())
    return MULTIPLIERS.get(word.group(1), 1) if word else 1


def _looks_like_year(number: str, rest: str) -> bool:
    return len(number) == 4 and 1600 <= int(number) <= 2100 and not re.match(r"\s*[^\W\d_]", rest)


def face_value(text: str | None) -> float | None:
    """The first face value in the text, or None."""
    text = text or ""
    candidates: list[tuple[int, float]] = []
    for match in _FRACTION.finditer(text):
        whole = re.search(r"(\d+)\s+$", text[:match.start()])  # "1 1/2"
        value = int(match.group(1)) / int(match.group(2)) if int(match.group(2)) else None
        if value is not None:
            start = whole.start() if whole else match.start()
            candidates.append((start, value + (int(whole.group(1)) if whole else 0)))
    for symbol, value in _VULGAR.items():
        for match in re.finditer(re.escape(symbol), text):
            whole = re.search(r"(\d+)\s*$", text[:match.start()])
            candidates.append((whole.start() if whole else match.start(), value + (int(whole.group(1)) if whole else 0)))
    grouped = _GROUPED.search(text)
    if grouped:
        rest = text[grouped.end():]
        candidates.append((grouped.start(), float(re.sub(r"\D", "", grouped.group())) * _multiplier(rest)))
    for match in _PLAIN.finditer(text):
        if grouped and grouped.start() <= match.start() < grouped.end():
            continue
        if any(start <= match.start() < start + 6 for start, _ in candidates):
            continue
        rest = text[match.end():]
        if _looks_like_year(match.group(), rest):
            continue
        candidates.append((match.start(), float(match.group().replace(",", ".")) * _multiplier(rest)))
    if not candidates:
        return None
    return min(candidates)[1]
