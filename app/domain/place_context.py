"""Where the item is FROM versus other places a customer mentions (local rules, no model).

"I bought it in Germany, but it is Austrian": Germany is where they got it, Austria is the issuer.
"not Russian, probably Ukrainian": Russia is ruled out, Ukraine is the place.
The issuer text is what is left after removing the "bought / got / found in X" phrases and the negated places; the
caller runs the country finder on each part. Typos ("Ukrane") are handled by the caller's fuzzy fallback.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_ACQUIRED = re.compile(
    r"\b(?:i\s+)?(?:bought|purchased|got|found|received|picked up|was given|inherited)\b"
    r"(?:\s+(?:it|this|them|one))?\s+(?:in|at|from|during a trip to|on a trip to)\s+"
    r"(?:a\s+\w+\s+in\s+)?([^,.;!?]+?)(?=\s*(?:,|\.|;|!|\?|\bbut\b|\band\b|$))", re.IGNORECASE)
_NEGATED = re.compile(r"\b(?:not|isn'?t|is not|no)\s+(?:from\s+|a\s+|an\s+)?([^\W\d_][\w'-]*(?:\s+[^\W\d_][\w'-]*)?)",
                      re.IGNORECASE)
_HEDGES = {"sure", "really", "very", "much", "the", "a", "an", "that", "it", "this", "too", "quite", "exactly",
           "certain", "clear", "known"}


@dataclass
class PlaceContext:
    issuer_text: str  # the text to find the issuer in
    acquired_in: list[str] = field(default_factory=list)  # where they got it: context only
    negated: list[str] = field(default_factory=list)  # places ruled out


def read_place_context(text: str) -> PlaceContext:
    rest = text or ""
    acquired = [m.group(1).strip() for m in _ACQUIRED.finditer(rest)]
    rest = _ACQUIRED.sub(" ", rest)
    negated = []
    for m in _NEGATED.finditer(rest):
        words = m.group(1).split()
        if words and words[0].lower() not in _HEDGES:
            negated.append(words[0])  # "not Russian, ..." -> "Russian"
    rest = _NEGATED.sub(lambda m: " " if m.group(1).split()[0].lower() not in _HEDGES else m.group(0), rest)
    return PlaceContext(issuer_text=" ".join(rest.split()), acquired_in=acquired, negated=negated)
