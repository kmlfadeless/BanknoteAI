"""Face values read from text: our own conservative parser (no catalog or LLM involvement).

"1,000,000 Karbovantsiv" -> 1000000; "5 000 Mark" -> 5000; "1/2 Penny" -> 0.5; "2½ Shillings" -> 2.5;
"10 Trillion Dollars" -> 1e13; "0.5" / "2,5" -> 0.5 / 2.5.
A four-digit number that looks like a year (1600-2100) counts as a value only when a word follows it directly
("1000 Mark"), never at the end or before punctuation ("Notgeld 1923", "100 Hryven, 2014" -> 100).
Unknown stays unknown: None, never a guess.
"""

from __future__ import annotations

import os
import re
import unicodedata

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
    # Only a whole four-digit number can be a year: "0.25" or "2,50" never is (and never raises).
    return len(number) == 4 and number.isdigit() and 1600 <= int(number) <= 2100 \
        and not re.match(r"\s*[^\W\d_]", rest)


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


# --- Printed units ---------------------------------------------------------------------------------------------------
# A small table of common units and their spellings (not a currency database). A unit missing here is compared by
# spelling only, and an unknown unit is missing evidence, never a contradiction.
UNITS = {
    "kopek": "kopek kopeks kopeck kopecks kopeyka kopeyki kopeek kopiyka kopiyky kopiyok kapeek kapeyek kapeika "
             "kapeyka kapeiki kopeika kopeiki",
    "ruble": "ruble rubles rouble roubles rubel rubleu rubley rublei rubli",
    "hryvnia": "hryvnia hryvnias hryvnya hryvna hryven hryvni hrivna hrivnia hriven hrywnia hrywen hrywni grivna "
               "grivnas griven",
    "shah": "shah shahy shahiv shagiv",
    "karbovanets": "karbovanets karbovantsi karbovantsiv karbovanetz karbowanez karbowanetz karbowanzi karbovantsy",
    "cent": "cent cents",
    "dollar": "dollar dollars",
    "euro": "euro euros",
    "pfennig": "pfennig pfennige pfennigs",
    "mark": "mark marks deutsche reichsmark reichsmarks rentenmark",
    "markka": "markka markkaa",
    "paisa": "paisa paise pice",
    "rupee": "rupee rupees",
    "penny": "penny pence pennies",
    "pound": "pound pounds",
    "shilling": "shilling shillings",
    "schilling": "schilling",
    "groschen": "groschen",
    "franc": "franc francs franken",
    "centime": "centime centimes rappen",
    "lira": "lira lire liras",
    "krone": "krone kroner kronor krona kronur",
    "ore": "ore øre öre",
    "yen": "yen",
    "yuan": "yuan",
    "jiao": "jiao",
    "fen": "fen",
}
# --- Spellings of currency words ------------------------------------------------------------------------------------
# One rule for every currency name (no per-currency list): letters without diacritics, then a shared beginning long
# enough for the word. Model-suggested spellings (CurrencyOverview.catalog_words, Identification.unit_aliases) add the
# irregular forms ("rubel" / "ruble", "lira" / "lire").
_LETTERS = str.maketrans({"ł": "l", "ø": "o", "đ": "d", "ß": "ss", "æ": "ae", "œ": "oe", "ı": "i", "ħ": "h",
                          "þ": "th", "ð": "d"})
STEM = 6  # a shared beginning this long is always the same word ("karbovanets" / "karbovantsiv")


def fold(text: str | None) -> str:
    """Lower case without diacritics: "Złoty" -> "zloty", "Pengő" -> "pengo", "Øre" -> "ore"."""
    text = unicodedata.normalize("NFKD", (text or "").lower().translate(_LETTERS))
    return "".join(c for c in text if not unicodedata.combining(c))


def same_name(a: str, b: str) -> bool:
    """Two spellings or grammatical forms of one currency word: "koruna" / "korun" / "koruny", "hryvnia" /
    "hryven", "złotych" / "zloty", "dinar" / "dinara", "Pengő" / "pengo". Words under 4 letters only exactly."""
    a, b = fold(a), fold(b)
    if a == b:
        return True
    shorter = min(len(a), len(b))
    if shorter < 4:
        return False
    return len(os.path.commonprefix([a, b])) >= min(STEM, max(4, shorter - 2))  # noqa: RUF071 (letters, not paths)


def names_meet(ours, theirs) -> bool:
    """Does any word of one text name the same currency word as any of the other?"""
    return any(same_name(a, b) for a in ours for b in theirs)


_CANONICAL = {fold(spelling): unit for unit, spellings in UNITS.items() for spelling in spellings.split()}
_NUMBER = re.compile(r"[\d½¼¾⅓⅔⅛][\d,.'’   /½¼¾]*")
_FILLERS = {"thousand", "million", "billion", "trillion", "milliard", "new", "of", "the"}


def unit_of(text: str | None) -> str | None:
    """The printed unit after the first number: "50 Kapeek" -> "kapeek", "1/2 Penny" -> "penny"; None if none.
    A unit from the table further on wins over a word before it: "20 Demo Dollars" -> "dollars"."""
    match = _NUMBER.search(text or "")
    if not match:
        return None
    found = [word for word in re.findall(r"[^\W\d_]+", (text or "")[match.end():].lower()) if word not in _FILLERS]
    return next((word for word in found if fold(word) in _CANONICAL), found[0] if found else None)


# ISO 4217 codes (current and historical) of the units above, as file names use them ("10UAH2015avers.jpg").
ISO_CODES = {"hryvnia": ("uah",), "karbovanets": ("uak",), "ruble": ("rub", "rur", "sur", "byn", "byr"),
             "euro": ("eur",), "dollar": ("usd", "cad", "aud", "nzd", "hkd", "sgd"), "pound": ("gbp",),
             "franc": ("chf", "frf", "bef"), "mark": ("dem",), "markka": ("fim",), "krone": ("dkk", "nok", "sek"),
             "rupee": ("inr", "pkr", "lkr", "npr"), "yen": ("jpy",), "yuan": ("cny",), "lira": ("itl", "try"),
             "schilling": ("ats",)}


def canonical_unit(word: str | None) -> str | None:
    """The table's name of a printed unit: "Hryven" -> "hryvnia"; None if not in the table."""
    return _CANONICAL.get(fold(word)) if word else None


def _close(a: str, b: str) -> bool:
    """Minor spelling or plural variation of an unknown unit ("kapeek" / "kapeyek", "lats" / "lati")."""
    a, b = fold(a).rstrip("s"), fold(b).rstrip("s")
    return a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b[:4]) and b.startswith(a[:4])))


def same_unit(a: str | None, b: str | None, aliases: tuple[str, ...] | list[str] = (),
              record: bool = False) -> bool | None:
    """True / False when the printed units can be compared, None when one is missing or unknown (missing evidence).
    Two units from the table are compared by the table only: a model-suggested alias never overrides it.
    record: b is a catalog record's unit. When ours (a) is a unit from the table and the record prints another word
    that is none of its spellings ("10 hryven" against "10 Shahiv"), that is another currency: False."""
    if not a or not b:
        return None
    known_a, known_b = _CANONICAL.get(fold(a)), _CANONICAL.get(fold(b))
    if known_a and known_b:
        return known_a == known_b
    if any(_close(c, b) or (known_b and _CANONICAL.get(fold(c)) == known_b)
           for c in (a, *aliases) if c):
        return True
    if record and known_a and not known_b:
        if len(fold(b)) < 3:
            return None
        return any(same_name(b, spelling) for spelling in UNITS[known_a].split())
    return None


def item_value(denomination: str | None, title: str | None) -> float | None:
    """An item's face value: from its value text, else from its title. 0 is a value (zero euro souvenir notes), not a
    missing one: only None falls back."""
    value = face_value(denomination)
    return value if value is not None else face_value(title)


def unit_of_record(denomination: str | None, title: str | None) -> str | None:
    """A catalog record's unit: from its face value text, else from its title when the title has the same amount
    (a summary's value is a bare number: "50"; its title says "50 Kapeek")."""
    unit = unit_of(denomination)
    if unit is None and title and face_value(title) is not None and face_value(title) == face_value(denomination):
        unit = unit_of(title)
    return unit


def compare_denominations(ours: str | None, theirs: str | None, aliases: tuple[str, ...] | list[str] = (),
                          our_unit: str | None = None, their_unit: str | None = None) -> str | None:
    """ours (customer / hypothesis) against theirs (a catalog record): "match" (amount and unit agree), "amount"
    (the same amount, a unit missing on one side), "conflict" (another amount, or incompatible units), or None
    (an amount is missing: nothing to compare)."""
    a, b = face_value(ours), face_value(theirs)
    if a is None or b is None:
        return None
    if a != b:
        return "conflict"
    unit = same_unit(our_unit or unit_of(ours), their_unit or unit_of(theirs), aliases, record=True)
    return "match" if unit else "conflict" if unit is False else "amount"
