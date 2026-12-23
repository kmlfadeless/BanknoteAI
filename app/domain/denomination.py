"""Face values read from text: our own conservative parser (no catalog or LLM involvement).

"1,000,000 Karbovantsiv" -> 1000000; "5 000 Mark" -> 5000; "1/2 Penny" -> 0.5; "2½ Shillings" -> 2.5;
"10 Trillion Dollars" -> 1e13; "0.5" / "2,5" -> 0.5 / 2.5.
A four-digit number that looks like a year (1600-2100) counts as a value only when a word follows it directly
("1000 Mark"), never at the end or before punctuation ("Notgeld 1923", "100 Hryven, 2014" -> 100). In a field that holds
only a face value, a bare "2000" is one (`stated_value`).
Number words follow their language: "10 Millionen Mark" -> 1e7, "5 Milliarden Mark" -> 5e9, "10 Billionen Mark" -> 1e13,
"5 crore Rupees" -> 5e7. A word that is spelled alike but means different numbers is read as in English, except next to
the German "Mark", where "1 Billion Mark" may be 1e9 or 1e12: unknown, unless the text is known to be German.
Unknown stays unknown: None, never a guess.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Callable
from difflib import SequenceMatcher

_GROUPED = re.compile(r"(?<![\d/])(?!0[.,])\d{1,3}(?:([,.'’   ])\d{3})(?:\1\d{3})*(?![\d/])")
_FRACTION = re.compile(r"(?<![\d/])(\d+)\s*/\s*(\d+)(?![\d/])")
_VULGAR = {"½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": 0.125}
_PLAIN = re.compile(r"(?<![\d/])(?:0[.,]\d+|\d+(?:[.,]\d{1,2}(?!\d))?)(?![\d/])")  # "0.500" is a half, not 500
# Number words after a figure, without diacritics (`fold`). Each spelling belongs to one number, in whatever language
# prints it; the spellings that do not are in _BY_SCALE.
NUMBER_WORDS = {word: value for value, words in {
    1e3: "thousand thousands tausend mille mila tysiac tysiace tysiecy tisic tisice duizend tusen hiljada hiljade ezer mii",
    1e5: "lakh lakhs lac lacs",
    1e6: "million millions mln millionen milione milioni millon millones milhao milhoes milion miliony milionow miliona "
         "milioane miljoen miljon miljoner millioner millio milijun milijuna",
    1e7: "crore crores",
    1e9: "milliard milliards mlrd mrd mld milliarde milliarden miliardo miliardi miliard miliardy miliardow miljard "
         "miljarder milliarder milijarda milijarde milijardi miliarde bilhao bilhoes",
    1e12: "billionen billones billon biljoen biljon biljoner billioner billio bilion biliony bilionow biliona trilhao "
          "trilhoes",
    1e15: "billiarde billiarden",
    1e18: "trillionen trillones",
}.items() for word in words.split()}
# One spelling, two numbers: (in English, in a long-scale language such as German).
_BY_SCALE = {"billion": (1e9, 1e12), "billions": (1e9, 1e12), "trillion": (1e12, 1e18), "trillions": (1e12, 1e18)}
_THOUSAND_MILLIONS = re.compile(r"\s*mil\s+(?=millones|milhoes)")  # "10 mil millones": 1e10 ("mil" alone is a unit too)
_GERMAN_UNIT = re.compile(r"\s*(?:papier|gold|reichs|renten)?mark(?![a-z])")


def factors(rest: str, long_scale: bool | None = None) -> tuple[float, ...]:
    """What the number words right after a figure multiply it by: one factor, or both readings of a word that means
    different numbers. long_scale: the text is in a language that counts so (German: a Billion is 1e12); None: not known."""
    text, factor = fold(rest[:80]), 1.0
    if match := _THOUSAND_MILLIONS.match(text):
        text, factor = text[match.end():], 1e3
    while match := re.match(r"\s*([a-z]+)", text):
        word, after = match.group(1), text[match.end():]
        if word in _BY_SCALE:
            english, long = _BY_SCALE[word]
            if long_scale:
                return (factor * long,)
            unsure = long_scale is None and word == "billion" and _GERMAN_UNIT.match(after)
            return (factor * english, factor * long) if unsure else (factor * english,)
        if word not in NUMBER_WORDS:
            break
        text, factor = after, factor * NUMBER_WORDS[word]  # "100 thousand million"
    return (factor,)


def number_words(rest: str) -> list[str]:
    """The number words a text begins with: "Trillion Dollars" -> ["Trillion"]."""
    out = []
    for word in rest.split():
        if fold(word) not in NUMBER_WORDS and fold(word) not in _BY_SCALE:
            break
        out.append(word)
    return out


def amounts(number: str, rest: str = "") -> frozenset[float]:
    """Every value a figure and the words after it can mean, to compare two texts whose language is not known:
    "100.000" -> {100000}, ("1", "Billion Mark") -> {1e9, 1e12}."""
    value = stated_value(number)
    return frozenset() if value is None else frozenset(value * factor for factor in factors(rest))


def _looks_like_year(number: str, rest: str) -> bool:
    # Only a whole four-digit number can be a year: "0.25" or "2,50" never is (and never raises).
    return len(number) == 4 and number.isdigit() and 1600 <= int(number) <= 2100 \
        and not re.match(r"\s*[^\W\d_]", rest)


def face_value(text: str | None, long_scale: bool | None = None) -> float | None:
    """The first face value in the text, or None (also when its number word can mean two numbers: `factors`)."""
    text = text or ""
    candidates: list[tuple[int, float | None]] = []

    def scaled(number: float, rest: str) -> float | None:
        possible = factors(rest, long_scale)
        return number * possible[0] if len(possible) == 1 else None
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
        candidates.append((grouped.start(), scaled(float(re.sub(r"\D", "", grouped.group())), rest)))
    for match in _PLAIN.finditer(text):
        if grouped and grouped.start() <= match.start() < grouped.end():
            continue
        if any(start <= match.start() < start + 6 for start, _ in candidates):
            continue
        rest = text[match.end():]
        if _looks_like_year(match.group(), rest):
            continue
        candidates.append((match.start(), scaled(float(match.group().replace(",", ".")), rest)))
    if not candidates:
        return None
    return min(candidates, key=lambda found: found[0])[1]


def stated_value(text: str | None, long_scale: bool | None = None) -> float | None:
    """The face value in a field that holds one (a denomination): there a number alone is the value, also when it looks
    like a year ("2000" lire or rupees)."""
    alone = re.fullmatch(r"\s*(\d{4})\s*", text or "")
    return float(alone.group(1)) if alone else face_value(text, long_scale)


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
    "krone": "krone kronen kroner kronor krona kronur",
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
_FILLERS = {*NUMBER_WORDS, *_BY_SCALE, "new", "of", "the"}


def unit_of(text: str | None) -> str | None:
    """The printed unit after the first number: "50 Kapeek" -> "kapeek", "1/2 Penny" -> "penny"; None if none.
    A unit from the table further on wins over a word before it: "20 Demo Dollars" -> "dollars"."""
    match = _NUMBER.search(text or "")
    if not match:
        return None
    found = [word for word in re.findall(r"[^\W\d_]+", (text or "")[match.end():].lower()) if fold(word) not in _FILLERS]
    return next((word for word in found if fold(word) in _CANONICAL), found[0] if found else None)


def written_unit(text: str | None) -> str | None:
    """`unit_of` as the text writes it ("100 Mark" -> "Mark"), to quote it back."""
    unit = unit_of(text)
    return next((w for w in re.findall(r"[^\W\d_]+", text or "") if w.lower() == unit), unit)


# ISO 4217 codes (current and historical) of the units above, as file names use them ("10UAH2015avers.jpg").
ISO_CODES = {"hryvnia": ("uah",), "karbovanets": ("uak",), "ruble": ("rub", "rur", "sur", "byn", "byr"),
             "euro": ("eur",), "dollar": ("usd", "cad", "aud", "nzd", "hkd", "sgd"), "pound": ("gbp",),
             "franc": ("chf", "frf", "bef"), "mark": ("dem",), "markka": ("fim",), "krone": ("dkk", "nok", "sek"),
             "rupee": ("inr", "pkr", "lkr", "npr"), "yen": ("jpy",), "yuan": ("cny",), "lira": ("itl", "try"),
             "schilling": ("ats",)}


def canonical_unit(word: str | None) -> str | None:
    """The table's name of a printed unit: "Hryven" -> "hryvnia"; None if not in the table."""
    return _CANONICAL.get(fold(word)) if word else None


# To see that two texts name different money (`currency_names`, `other_currency`). Any other name is compared by its spelling
# (`same_name`): only names whose forms do not begin alike are listed here, and two names that do begin alike.
_IRREGULAR = ("thaler taler talers", "guilder guilders gulden florin florins", "lats lati latu",
              "litas litai litu", "kuna kune", "lek leke", "real reais reis milreis", "sol soles", "peso pesos piso",
              "yuan renminbi", "riyal riyals rial rials", "shekel shekels sheqel sheqalim", "tugrik tugriks togrog", "som sum",
              "lev leva", "leu lei", "pound sterling quid", "dollar buck bucks", "mark dm", "pfennig reichspfennig rentenpfennig", "rupee rupie rupien", "karbovanets kupon coupon coupons",
              "bolivar bolivars bolivares", "boliviano bolivianos", "zaire zaires", "baht bahts tical ticals", "tael taels liang",
              "heller haler halere", "kreuzer krajczar", "grosz grosze groszy", "ban bani", "stotinka stotinki", "lepton lepta")
# "Crown" is the English name of all of these.
_CROWNS = dict.fromkeys("crown crowns koruna korun koruny korona".split(), "krone")
_CURRENCIES = {**{name: names.split()[0] for names in _IRREGULAR for name in names.split()}, **_CROWNS, **_CANONICAL}
_CODES = {code.upper(): unit for unit, codes in ISO_CODES.items() for code in codes}
# A part of a currency, not a currency beside it.
_PARTS = {"kopek", "shah", "cent", "pfennig", "paisa", "penny", "shilling", "groschen", "centime", "ore", "jiao", "fen",
          "heller", "kreuzer", "grosz", "ban", "stotinka", "lepton", "centavo", "centimo", "filler", "para", "sen", "satang"}
_NO_NAME = {*_FILLERS, *("money currency cash change coin coins note notes banknote banknotes bill bills token tokens notgeld "
                         "scrip old gold silver paper local national foreign official military emergency unknown and").split()}


def currency_names(text: str | None, is_place: Callable[[str], object] = lambda word: False) -> set[str]:
    """The names of money in a text, spelled one way: "US Dollar" or "USD" -> {"dollar"}, "10 pengő" -> {"pengo"}. Without a
    name we know, every word that may be one; is_place leaves out "Hungarian" of "Hungarian pengő". Empty: nothing to
    compare, also for another script or a code we do not know."""
    words = re.findall(r"[^\W\d_]+", re.sub(r"['’‘`ʻʼ]", "", text or ""))
    known = {_CURRENCIES.get(fold(word)) or _CODES.get(word) for word in words} - {None}
    if known:
        return {name for name in known if name}
    return {fold(word) for word in words if len(word) > 2 and fold(word).isascii() and fold(word) not in _NO_NAME
            and not (word.isupper() and len(word) == 3) and not is_place(word)}


def _one_money(a: str, b: str) -> bool:
    if a == b or (a in _CURRENCIES and b in _CURRENCIES):
        return a == b
    return any(_alike(x, y) for x in _spellings(a) for y in _spellings(b))


def _alike(a: str, b: str) -> bool:
    """Two spellings of one name, more widely than `same_name`: "kip" / "kips", "ducat" / "dukat", "shilling" / "shilingi"."""
    a, b = (name.replace("c", "k").removesuffix("s") for name in (a, b))
    return a == b or same_name(a, b) or (min(len(a), len(b)) >= 6 and SequenceMatcher(None, a, b).ratio() >= 0.85)


def _spellings(name: str) -> list[str]:
    return [name, *(spelling for spelling, known in _CURRENCIES.items() if known == name)]


def other_currency(a: set[str], b: set[str], units: bool) -> bool:
    """Do two sets of names (`currency_names`) mean different money? units: both are the units of a face value (50 kopeks are
    not 50 rubles). Else one may be the currency and the other a part of it: unknown, no difference."""
    if not a or not b or any(_one_money(x, y) for x in a for y in b):
        return False
    return units or not any(_one_money(name, part) for name in a | b for part in _PARTS)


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


def amount_only(text: str | None) -> str | None:
    """A face value without its unit: "100 Mark" -> "100", "5 Million Mark" -> "5 Million". Unchanged when the amount would
    not stay the same: "1 Billion Mark" can mean two numbers only because it says Mark."""
    match = _NUMBER.search(text or "")
    if not match:
        return text
    amount = " ".join([match.group().strip(" ,.'’"), *number_words((text or "")[match.end():])])
    return amount if stated_value(amount) == stated_value(text) else text


def item_value(denomination: str | None, title: str | None, long_scale: bool | None = None) -> float | None:
    """An item's face value: from its value text, else from its title. 0 is a value (zero euro souvenir notes), not a
    missing one: only None falls back."""
    value = stated_value(denomination, long_scale)
    return value if value is not None else face_value(title, long_scale)


def unit_of_record(denomination: str | None, title: str | None) -> str | None:
    """A catalog record's unit: from its face value text, else from its title when the title has the same amount
    (a summary's value is a bare number: "50"; its title says "50 Kapeek")."""
    unit = unit_of(denomination)
    if unit is None and title and face_value(title) is not None and face_value(title) == stated_value(denomination):
        unit = unit_of(title)
    return unit


def compare_denominations(ours: str | None, theirs: str | None, aliases: tuple[str, ...] | list[str] = (),
                          our_unit: str | None = None, their_unit: str | None = None) -> str | None:
    """ours (customer / hypothesis) against theirs (a catalog record): "match" (amount and unit agree), "amount"
    (the same amount, a unit missing on one side), "conflict" (another amount, or incompatible units), or None
    (an amount is missing: nothing to compare)."""
    a, b = stated_value(ours), stated_value(theirs)
    if a is None or b is None:
        return None
    if a != b:
        return "conflict"
    unit = same_unit(our_unit or unit_of(ours), their_unit or unit_of(theirs), aliases, record=True)
    return "match" if unit else "conflict" if unit is False else "amount"
