"""Local reading of short replies and of the search mode a message expresses (plain rules, no model).

"Any", "I don't know", "nothing specific, I am interested in general" mean little on their own: they are read in the
context of the question we asked (`SearchObjective.asked`). These rules run before the model's reading and win over
it for these narrow patterns (program logic first; the model handles everything else).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.domain.objective import SearchMode

_FIELD_WORDS = {
    "denomination": r"denominations?|face values?|values?|amounts?|nominals?",
    "period": r"years?|period|dates?|era|time|age",
    "country": r"country|countries|place|issuer|where",
    "colors": r"colou?rs?",
    "currency": r"currenc(?:y|ies)",
    "material": r"materials?|metal",
}
_UNRESTRICTED = re.compile(
    r"^(?:any|all|all of them|everything|anything|whatever|either|both|no preference|doesn'?t matter|does not matter|"
    r"it doesn'?t matter|not important|i don'?t care|don'?t care|no matter|any is fine|any one|anyone|worldwide|"
    r"anywhere|any country|all countries|nothing specific|no|none|no particular|not really)$")
_UNKNOWN = re.compile(
    r"^(?:i )?(?:don'?t|do not|dont) know|^no idea|^not sure|^unknown$|^(?:i )?(?:can'?t|cannot) remember|^no clue|"
    r"^i have no idea|^(?:i'?m|i am) not sure")
_GENERAL = re.compile(
    r"\b(?:in general|generally|nothing specific|not (?:a )?(?:specific|particular) (?:one|item|note|banknote|coin)|"
    r"just (?:curious|interested)|interested in (?:such|these|them|those|general)|not (?:trying|looking) to identify|"
    r"no,? i (?:am|'m) (?:just )?interested)\b")
_ANY_FIELD = re.compile(r"\b(?:any|all|every|whatever|no particular|doesn'?t matter (?:the|which))\s+(%s)\b"
                        % "|".join(_FIELD_WORDS.values()))
_WORLDWIDE = re.compile(r"\b(?:worldwide|anywhere|any country|all countries|all over the world|every country|"
                        r"from any country|around the world)\b")

_THEMATIC = re.compile(
    r"\b(?:show me|which|what|are there|list|find me|looking for|interested in|i(?:'d| would) like to see)\b.*"
    r"\b(?:banknotes|coins|notes|bills)\b.*\b(?:with|featuring|showing|depict(?:s|ing)?|that show|of)\b|"
    r"\b(?:banknotes|coins|notes|bills)\s+(?:with|featuring|showing|depicting)\b")
_OVERVIEW = re.compile(
    r"\b(?:show (?:me )?all|all (?:the )?(?:\w+ ){0,3}(?:banknotes|coins|notes|denominations)|what denominations|"
    r"which denominations|what (?:banknotes|coins|notes) (?:were|was|did|are)|every (?:banknote|coin|note)|"
    r"all denominations|the whole (?:series|collection))\b")
_IDENTIFY = re.compile(r"\b(?:i have|i own|i found|i got|i inherited|my (?:banknote|coin|note|bill)|what is this|"
                       r"identify|this (?:banknote|coin|note|bill))\b")
_FORGET = re.compile(r"\b(?:forget|drop|remove|ignore|never ?mind|no longer)\b(?: about)?(?: the)?\s+([\w -]+?)"
                     r"(?=[,.;!?]|\s+(?:and|show|just|please|$)|$)")
_NOT_THEME = re.compile(r"\b(?:but not|except|other than|excluding|without|no)\s+(?:the\s+|any\s+)?"
                        r"(?!(?:particular|specific|special|preference|idea|clue|matter|need|one)\b)"
                        r"([a-z][\w-]*(?:\s+[a-z][\w-]*)?)")


@dataclass
class ReplyReading:
    unrestricted: list[str] = field(default_factory=list)  # fields the customer does not care about
    unknown: list[str] = field(default_factory=list)  # fields the customer does not know
    applies_to_asked: str | None = None  # "unrestricted" | "unknown": a bare reply to our last question
    general: bool = False  # "I am interested in general": not identifying one item
    worldwide: bool = False
    mode_hint: SearchMode | None = None
    removed_themes: list[str] = field(default_factory=list)
    excluded_themes: list[str] = field(default_factory=list)

    def is_bare(self) -> bool:
        return self.applies_to_asked is not None


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[!?.,;:]+$", "", (text or "").strip().lower().replace("’", "'")).split())


def read_reply(text: str) -> ReplyReading:
    t = _norm(text)
    reading = ReplyReading()
    if _UNKNOWN.search(t) and len(t.split()) <= 6:
        reading.applies_to_asked = "unknown"
    elif _UNRESTRICTED.match(t):
        reading.applies_to_asked = "unrestricted"
    for match in _ANY_FIELD.finditer(t):
        word = match.group(1)
        for name, pattern in _FIELD_WORDS.items():
            if re.fullmatch(pattern, word) and name not in reading.unrestricted:
                reading.unrestricted.append(name)
    if re.search(r"\b(?:don'?t|do not) know (?:the |its |which )?(%s)\b" % "|".join(_FIELD_WORDS.values()), t):
        for match in re.finditer(r"\b(%s)\b" % "|".join(_FIELD_WORDS.values()), t):
            for name, pattern in _FIELD_WORDS.items():
                if re.fullmatch(pattern, match.group(1)) and name not in reading.unknown:
                    reading.unknown.append(name)
    reading.worldwide = bool(_WORLDWIDE.search(t))
    if reading.worldwide and "country" not in reading.unrestricted:
        reading.unrestricted.append("country")
    reading.general = bool(_GENERAL.search(t))
    for match in _FORGET.finditer(t):
        reading.removed_themes.append(match.group(1).strip())
    for match in _NOT_THEME.finditer(t):
        words = match.group(1).strip()
        if not re.fullmatch(r"(?:sure|idea|clue|preference|matter|one|it|them|that|this|really)", words.split()[0]):
            reading.excluded_themes.append(words)
    if _OVERVIEW.search(t):
        reading.mode_hint = SearchMode.CURRENCY_OVERVIEW
    elif _THEMATIC.search(t):
        reading.mode_hint = SearchMode.THEMATIC_SEARCH
    elif _IDENTIFY.search(t):
        reading.mode_hint = SearchMode.IDENTIFICATION
    if reading.general and reading.mode_hint is None:
        reading.mode_hint = SearchMode.THEMATIC_SEARCH  # refined by the caller: no theme -> currency overview
    return reading
