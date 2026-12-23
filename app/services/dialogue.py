"""Dialogue policy: how one message changes the search objective, and what to do next (no model, no HTTP).

`apply_turn` (the constraint manager) folds the analyzer's typed reading of one message into the objective. The
analyzer (one structured LLM call) says what the message means; this code only applies it, with a few safeguards:
- values the customer gave become required and clear an earlier "unknown";
- a reply to our last question ("any", "I don't know": CriteriaUpdate.answers_last_question) applies to the fields
  we asked about; a SHORT reply never removes a theme or another value and never switches the mode;
- named fields are relaxed (unrestricted_fields) or marked unknown; removed / excluded themes come from the reading;
- the mode changes only when the customer means it, and an overview never silently drops a required theme.

`decide` (the clarification policy) chooses ONE next step: ask about the most useful open field (never one that is
unknown, unrestricted or already asked in this mode), search, show a currency, acknowledge without a new search, or
explain that the information is insufficient. The round limit is a safety net, not a target.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from dataclasses import dataclass, field

from app.agent import countries
from app.agent.schemas import CriteriaUpdate, SearchCriteria
from app.agent.state import ReadState
from app.domain.denomination import amount_only, canonical_unit, names_meet, unit_of, written_unit
from app.domain.objective import (
    FIELDS,
    SETTLED,
    SOFT,
    Asked,
    ConstraintStatus,
    SearchMode,
    SearchObjective,
    ThemeTerm,
    status_of,
)
S = ConstraintStatus
# (text) -> country codes: the local country finder (to tell "except India" from "except birds").
Resolve = Callable[[str], list[str]]

# How much one answer narrows the search, per mode (a simple, explainable proxy for information gain).
GAIN = {
    SearchMode.IDENTIFICATION: {"country": 3.0, "denomination": 2.0, "theme": 2.0, "period": 1.5, "colors": 1.0},
    SearchMode.THEMATIC_SEARCH: {"theme": 3.0, "country": 2.0},
    SearchMode.CURRENCY_OVERVIEW: {"country": 3.0},
    SearchMode.CATALOG_LOOKUP: {"country": 3.0},
}
MIN_EVIDENCE_TO_SEARCH = 4  # SearchCriteria.specificity() for identifying one item
SHORT_REPLY_WORDS = 4  # "any", "I don't know", "no preference": an answer, never a new objective
# Safeguard for the commonest bare replies (exact, whole message): they answer our last question even when the
# analyzer misreads them (e.g. "any" as an overview request). Everything else is the analyzer's reading.
BARE_REPLIES = {"any": "unrestricted", "all": "unrestricted", "anything": "unrestricted", "either": "unrestricted",
                "no preference": "unrestricted", "doesn't matter": "unrestricted", "any is fine": "unrestricted",
                "i don't know": "unknown", "don't know": "unknown", "no idea": "unknown", "not sure": "unknown",
                "no clue": "unknown", "i can't remember": "unknown", "can't remember": "unknown"}


def bare_reply(text: str) -> str | None:
    return BARE_REPLIES.get(" ".join(text.lower().replace("’", "'").strip(" .!?").split()))


# Safeguard for a hedged origin the reading left certain ("I think this is a German banknote"): a hedge shortly before
# the place the customer named, and no word of certainty in the message.
HEDGES = r"i think|i believe|probably|maybe|might be|could be|perhaps|not sure if|looks like|seems to be"
CERTAIN = re.compile(r"\b(?:i'?m sure|i am sure|definitely|certainly|for sure)\b", re.IGNORECASE)


def hedges_place(text: str, place: str | None) -> bool:
    if not place or not place.strip() or CERTAIN.search(text.replace("’", "'")):
        return False
    pattern = rf"\b(?:{HEDGES})\b\W+(?:[\w'-]+\W+){{0,4}}?{re.escape(place.strip())}"
    return bool(re.search(pattern, text.replace("’", "'"), re.IGNORECASE))


# Safeguard for a physical trait the reading left out ("Show me polymer banknotes", "notes with unusual shapes"): our
# own vocabulary, matched in the customer's words. A word that is also a colour or a part of the design ("a silver
# strip", "a round seal") counts only next to the item ("silver coins", "made of paper", "round-shaped notes").
ITEM = r"(?:bank\s?notes?|notes?|bills?|coins?|money|currency|issues?)"
SURE_MATERIALS = {"polymer": "polymer", "plastic": "polymer", "bimetallic": "bimetallic", "bi-metallic": "bimetallic"}
MATERIALS = {**SURE_MATERIALS, "paper": "paper", "silver": "silver", "gold": "gold", "copper": "copper",
             "nickel": "nickel"}
SURE_SHAPES = r"(?:unusual|non-?standard|odd|strange|irregular|non-?rectangular)(?:[\s-]+shaped?s?)?"
SHAPES = r"round|circular|triangular|triangle|square|oval|hexagonal|polygonal"
NEGATION = r"(?:not|no|non|without|never|isn'?t|aren'?t|except)[\s-]+(?:\w+\s+){0,2}?"


def _found(pattern: str, text: str) -> re.Match | None:
    """The first match that is not negated ("not polymer", "non-polymer", "without an odd shape")."""
    for match in re.finditer(pattern, text, re.IGNORECASE):
        if not re.search(rf"\b{NEGATION}$", text[:match.start()], re.IGNORECASE):
            return match
    return None


def local_traits(text: str) -> tuple[str | None, list[str]]:
    """(material, shapes) the customer's words name, from our own vocabulary."""
    text = text.replace("’", "'")
    material = None
    for word, name in MATERIALS.items():
        loose = word in SURE_MATERIALS
        pattern = (rf"\b{re.escape(word)}\b" if loose else
                   rf"\b(?:made of|printed on)\s+{re.escape(word)}\b|\b{re.escape(word)}[\s-]+{ITEM}\b")
        if _found(pattern, text):
            material = name
            break
    shapes = []
    if match := _found(rf"\b{SURE_SHAPES}\b|\bnon-?rectangular\b", text):
        shapes.append("unusual shape" if "rectangular" not in match.group(0).lower() else "non-rectangular")
    elif match := _found(rf"\b({SHAPES})(?:[\s-]+(?:shaped?|{ITEM}))\b|\bin the shape of an?\s+({SHAPES})\b", text):
        shapes.append(f"{(match.group(1) or match.group(2)).lower()} shape")
    return material, shapes


# A request for examples, not one item: "show me ...", "examples of", "from different countries"; or a question about
# items in the plural ("which banknotes ...", "banknotes with ..."). An item in hand ("my note", "this one") is not.
ASKS_EXAMPLES = re.compile(r"\b(?:show me|list|examples? of|from (?:different|various|many|other|all) countries|"
                           r"around the world)\b", re.IGNORECASE)
PLURAL_ITEMS = re.compile(r"\b(?:which|what|are there|any)\b.*\b(?:bank\s?notes|notes|bills|coins)\b|"
                          r"\b(?:bank\s?notes|notes|bills|coins)\s+(?:with|made of|in)\b", re.IGNORECASE)
IN_HAND = re.compile(r"\b(?:my|mine|this|i have|i've got|i got|i found)\b", re.IGNORECASE)


def asks_for_examples(text: str) -> bool:
    text = text.replace("’", "'")
    return bool((ASKS_EXAMPLES.search(text) or PLURAL_ITEMS.search(text)) and not IN_HAND.search(text))


def has_value(criteria: SearchCriteria, objective: SearchObjective, name: str) -> bool:
    if name == "country":
        return bool(criteria.countries or criteria.regions or criteria.place_text)
    if name == "period":
        return bool(criteria.year_from or criteria.year_to or criteria.era in ("current", "old"))
    if name == "theme":
        return bool(objective.required_themes() or any(s.features or s.inscriptions for s in criteria.sides))
    if name == "colors":
        return any(s.colors for s in criteria.sides)
    return bool(getattr(criteria, name, None))


def settled_fields(objective: SearchObjective) -> set[str]:
    """Fields the customer cannot answer or does not care about: never asked again."""
    return {f for f, s in objective.statuses.items() if s in (S.UNKNOWN, S.UNRESTRICTED)}


def statuses(objective: SearchObjective, criteria: SearchCriteria) -> dict[str, str]:
    return {f: str(status_of(objective, f, has_value(criteria, objective, f))) for f in FIELDS}


@dataclass
class TurnResult:
    objective: SearchObjective
    criteria: SearchCriteria
    changes: dict = field(default_factory=dict)  # added / removed / relaxed / unknown / mode / codes (developer log)

    @property
    def material(self) -> bool:
        """Did the search target change (a new value, a removed one, a new or removed theme, a new mode)?"""
        c = self.changes
        return bool(c.get("added") or c.get("removed") or c.get("themes_added") or c.get("themes_removed")
                    or c.get("themes_excluded") or c.get("mode") or c.get("relaxed_values") or c.get("details")
                    or c.get("withdrawn") or c.get("softened"))


def _stem(word: str) -> str:
    word = word.lower().strip()
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _same_theme(a: str, b: str) -> bool:
    """The same theme term (plural ignored): "cows" is "cow"; "electric trains" is not "trains"."""
    return {_stem(w) for w in a.split()} == {_stem(w) for w in b.split()}


def _covers(removed: str, term: str) -> bool:
    """A removal names the theme or part of it: "forget the cow" drops "brown cow", never the other way round."""
    gone, words = {_stem(w) for w in removed.split()}, {_stem(w) for w in term.split()}
    return bool(gone) and gone <= words


def stated_fields(update: CriteriaUpdate) -> set[str]:
    """The fields this message gives a value for (also a value it only restates)."""
    sides = update.sides
    return {name for name, given in (
        ("country", update.place), ("denomination", update.denomination), ("currency", update.currency),
        ("period", update.year_from or update.year_to or update.era in ("current", "old")),
        ("material", update.material), ("catalog_number", update.catalog_number),
        ("colors", any(s.colors for s in sides)), ("theme", any(s.features for s in sides))) if given}


def values_of(criteria: SearchCriteria) -> dict[str, object]:
    """The value of each field the dialogue compares between messages (our own data)."""
    return {"country": (tuple(criteria.countries), tuple(criteria.regions), criteria.place_text),
            "denomination": criteria.denomination, "currency": criteria.currency,
            "period": (criteria.year_from, criteria.year_to, criteria.era if criteria.era != "unknown" else None),
            "catalog_number": criteria.catalog_number, "material": criteria.material,
            "colors": tuple(c for s in criteria.sides for c in s.colors)}


def _cleared(criteria: SearchCriteria, name: str) -> SearchCriteria:
    """Relaxing a field removes its value (a broader search), nothing else."""
    if name == "country":
        return criteria.with_place([], [], [], None)
    if name == "period":
        return criteria.model_copy(update={"year_from": None, "year_to": None, "era": None,
                                           "approximate_years": False})
    if name == "colors":
        return criteria.model_copy(update={"sides": [s.model_copy(update={"colors": []}) for s in criteria.sides]})
    if name in ("denomination", "currency", "catalog_number", "material"):
        return criteria.model_copy(update={name: None})
    return criteria


def apply_turn(objective: SearchObjective, before: SearchCriteria, after: SearchCriteria,
               update: CriteriaUpdate | None, text: str, proposed_mode: SearchMode | None,
               resolve: Resolve, intent: str = "describe") -> TurnResult:
    """`before`: the criteria before this message; `after`: with this message's values merged (place, period).

    The rules below run in this order, and the order matters: values before themes, both before what is unknown or
    does not matter, all of them before the mode. Each changes `obj` (a copy of the objective) and notes what it did in
    `changes`; one that changes the criteria returns them."""
    obj = objective.model_copy(deep=True)
    criteria = after.model_copy(deep=True)
    update = update or CriteriaUpdate()
    answer = bare_reply(text) or update.answers_last_question
    short = bool(answer) and len(text.split()) <= SHORT_REPLY_WORDS
    changes: dict = {"added": [], "removed": [], "relaxed": [], "relaxed_values": [], "unknown": [],
                     "withdrawn": [], "softened": [], "confirmed": [],
                     "themes_added": [], "themes_removed": [], "themes_excluded": [], "mode": None, "codes": []}
    if not short:
        criteria, update = add_local_traits(criteria, update, text, changes)
        proposed_mode = examples_wanted(obj, criteria, update, text, proposed_mode, changes)

    before, criteria, update = reassess_currency(obj, before, criteria, update, text, changes)
    given, stated = given_fields(obj, before, criteria), stated_fields(update)
    if "country" in given and "country" not in update.uncertain_fields and hedges_place(text, update.place):
        update = update.model_copy(update={"uncertain_fields": [*update.uncertain_fields, "country"]})
        changes["codes"].append("hedged_origin")
    note_values(obj, before, criteria, update, given, changes)

    forgotten = [] if short else update.removed_features  # a short answer never drops a theme
    criteria = remove_themes(obj, criteria, forgotten, changes)
    add_themes(obj, update, forgotten, changes)
    criteria = exclude_themes(obj, criteria, update.excluded_features, resolve, changes)

    unrestricted, unknown = answered_fields(obj, criteria, update, answer, short, changes)
    criteria = relax_fields(obj, criteria, [f for f in unrestricted if f not in given], changes)
    criteria = withdraw_fields(obj, criteria, [f for f in unknown if f not in given and f not in stated], changes)
    if not short:
        soften_hedged(obj, criteria, update, changes)
    if criteria.era == "unknown" and not (criteria.year_from or criteria.year_to):
        obj.statuses.setdefault("period", S.UNKNOWN)

    if not short:
        traits_as_themes(obj, criteria, update, proposed_mode, changes)
    mode = _next_mode(obj, criteria, short, proposed_mode, changes, intent, update, given)
    if mode != obj.mode:
        switch_mode(obj, criteria, mode, stated, changes)
    obj.asked = []  # the message answered (or moved past) the last question
    return TurnResult(obj, criteria, {k: v for k, v in changes.items() if v})


# --- The rules of one turn, in the order `apply_turn` runs them -------------------------------------------------------
def add_local_traits(criteria: SearchCriteria, update: CriteriaUpdate, text: str,
                     changes: dict) -> tuple[SearchCriteria, CriteriaUpdate]:
    """A material or shape the customer's words name and the reading left out."""
    material, shapes = local_traits(text)
    if material and not update.material and not criteria.material:
        criteria = criteria.model_copy(update={"material": material})
        update = update.model_copy(update={"material": material})
        changes["codes"].append("local_material")
    known = [*update.other, *criteria.other]
    shapes = [s for s in shapes if not any("shape" in o.lower() or s.split()[0] in o.lower() for o in known)]
    if shapes:
        criteria = criteria.model_copy(update={"other": list(dict.fromkeys([*criteria.other, *shapes]))})
        update = update.model_copy(update={"other": [*update.other, *shapes]})
        changes["codes"].append("local_shape")
    return criteria, update


def examples_wanted(obj: SearchObjective, criteria: SearchCriteria, update: CriteriaUpdate, text: str,
                    proposed: SearchMode | None, changes: dict) -> SearchMode | None:
    """The proposed mode, or a thematic search where the customer wants examples of a trait: neither one item nor a
    whole currency."""
    trait = update.material or any("shape" in o.lower() or "rectangular" in o.lower() for o in update.other)
    if (trait and obj.mode == SearchMode.IDENTIFICATION and proposed in (None, SearchMode.IDENTIFICATION)
            and asks_for_examples(text) and not (criteria.denomination or criteria.catalog_number)):
        # "Show me polymer banknotes from different countries": examples of a trait, never one item to identify
        # (the reading's default mode when it left the trait out).
        proposed = SearchMode.THEMATIC_SEARCH
        changes["codes"].append("trait_discovery")
    overview = proposed == SearchMode.CURRENCY_OVERVIEW or (
        proposed is None and obj.mode == SearchMode.CURRENCY_OVERVIEW)
    if (overview and (update.material or update.category) and not criteria.denomination
            and (has_value(criteria, obj, "country") or criteria.currency)):
        # "Transnistria, plastic tokens which served as coins": a currency's items of one material or category, not
        # the whole currency (an overview would ignore the material and list its ordinary coins).
        proposed = SearchMode.THEMATIC_SEARCH
        changes["codes"].append("material_narrows_overview")
    return proposed


def given_fields(obj: SearchObjective, before: SearchCriteria, criteria: SearchCriteria) -> list[str]:
    """The fields this message gave a new value."""
    old, new = values_of(before), values_of(criteria)
    return [f for f in new if new[f] != old[f] and has_value(criteria, obj, f)]


CURRENCY_ONLY_A_HINT = "currency_of_another_country"  # code of a turn after which the earlier currency is only a hint
_MONEY_SIGN = re.compile(r"[€$£¥₽₴₤]|\d\s*(?!I\b)[A-Z]{1,4}\b")  # "100 €", "100 RM": written, but not as the word


def _words(text: str | None) -> list[str]:
    return re.findall(r"[^\W\d_]+", text or "")


def _says_currency(text: str, currency: str) -> bool:
    """Does the customer's own message name this currency? The reading may repeat one it was told is known."""
    said, named = _words(text), _words(currency)
    units = {canonical_unit(w) for w in named} - {None}
    return names_meet(said, named) or bool(units & {canonical_unit(w) for w in said}) or bool(_MONEY_SIGN.search(text))


def _another_country(before: SearchCriteria, after: SearchCriteria) -> bool:
    """Was the country replaced ("sorry, I meant Austria")? Not when it was only made more exact (Germany, then the
    Weimar Republic) or when both can be right (Russia, then Spitsbergen)."""
    old, new = set(before.countries), set(after.countries)
    if not old or not (new or after.place_text):
        return False
    earlier = {other for code in old if (entry := countries.country(code)) and entry.status == "current"
               for other in entry.related}
    return not (new & earlier or countries.may_be_one_place(old, new))


def reassess_currency(obj: SearchObjective, before: SearchCriteria, criteria: SearchCriteria, update: CriteriaUpdate,
                      text: str, changes: dict) -> tuple[SearchCriteria, SearchCriteria, CriteriaUpdate]:
    """"A German 100 Mark note", then "sorry, I meant Austria": the currency belonged to the country that was wrong, so it
    stays only as a hint, apart from the amount; the amount, the years and all else stay as they were. An overview drops it:
    another country's currency names none of its money. A currency named in this very message is the customer's word and
    is required, whatever we know about the country (a contradiction is then said, never silently resolved).
    Returns before, criteria and update without the earlier currency's name in the face value: no new value by itself."""
    currency = before.currency or written_unit(before.denomination)
    moved = _another_country(before, criteria)
    if not currency or not (moved or obj.statuses.get("currency") in SOFT):
        return before, criteria, update
    named = update.currency or unit_of(update.denomination)
    if named and _says_currency(text, named):
        obj.statuses.pop("currency", None)
        if not update.currency and not names_meet(_words(named), _words(currency)):
            criteria = criteria.model_copy(update={"currency": None})  # "1000 Kronen": the earlier Mark is replaced
        return before, criteria, update
    kept = None if moved and obj.mode == SearchMode.CURRENCY_OVERVIEW else currency
    before = before.model_copy(update={"currency": currency, "denomination": amount_only(before.denomination)})
    criteria = criteria.model_copy(update={"currency": kept, "denomination": amount_only(criteria.denomination)})
    update = update.model_copy(update={"currency": None, "denomination": amount_only(update.denomination)})
    if moved and kept:
        obj.statuses["currency"] = S.UNCERTAIN
        changes["softened"].append("currency")
        changes["codes"].append(CURRENCY_ONLY_A_HINT)
    return before, criteria, update


def note_values(obj: SearchObjective, before: SearchCriteria, criteria: SearchCriteria, update: CriteriaUpdate,
                given: list[str], changes: dict) -> None:
    """New, confirmed and removed values, and the other searchable details that changed."""
    for name in given:  # a value supersedes an earlier "unknown" / "any"
        obj.statuses.pop(name, None)
        changes["added"].append(name)
    hedged = {*update.uncertain_fields, *update.preferred_fields}
    for name in sorted(stated_fields(update) - set(given) - hedged):  # restated without a hedge: a confirmed fact again
        if obj.statuses.get(name) in SOFT:
            obj.statuses.pop(name)
            changes["confirmed"].append(name)
    old, new = values_of(before), values_of(criteria)
    changes["removed"] += [f for f in new if new[f] != old[f] and not has_value(criteria, obj, f)
                           and has_value(before, obj, f)]
    # Words printed on it, other features, side claims, era, excluded countries.
    other_fields = ("other", "sides", "era", "excluded_countries", "place_text", "regions", "category")
    changes["details"] = [f for f in other_fields if getattr(before, f) != getattr(criteria, f) and f not in given]


def remove_themes(obj: SearchObjective, criteria: SearchCriteria, words: list[str], changes: dict) -> SearchCriteria:
    """"Forget the cow": the theme goes, and with it the feature on a side that says the same."""
    for word in words:
        if any(_covers(word, t.term) for t in obj.themes) or any(
                _covers(word, f) for s in criteria.sides for f in s.features):
            obj.themes = [t for t in obj.themes if not _covers(word, t.term)]
            sides = [s.model_copy(update={"features": [f for f in s.features if not _covers(word, f)]})
                     for s in criteria.sides]
            criteria = criteria.model_copy(update={"sides": [s for s in sides if not s.is_empty()]})
            changes["themes_removed"].append(word)
    return criteria


def add_themes(obj: SearchObjective, update: CriteriaUpdate, forgotten: list[str], changes: dict) -> None:
    """What the customer wants to see on the item, except what the same message tells us to forget."""
    for feature in (f for side in update.sides for f in side.features):
        if any(_covers(word, feature) for word in forgotten) or any(_same_theme(feature, t.term) for t in obj.themes):
            continue
        obj.themes.append(ThemeTerm(term=feature.strip().lower()))
        changes["themes_added"].append(feature)


def exclude_themes(obj: SearchObjective, criteria: SearchCriteria, words: list[str], resolve: Resolve,
                   changes: dict) -> SearchCriteria:
    """"No birds": a theme the item must not show. "Any country except India": a country, not a theme."""
    for word in words:
        codes = resolve(word)
        if codes:
            criteria = criteria.model_copy(update={
                "countries": [c for c in criteria.countries if c not in codes],
                "excluded_countries": list(dict.fromkeys([*criteria.excluded_countries, *codes]))})
            changes["codes"].append("country_excluded")
        elif not any(_same_theme(word, t.term) and t.status == S.EXCLUDED for t in obj.themes):
            obj.themes = [t for t in obj.themes if not _same_theme(word, t.term)]
            obj.themes.append(ThemeTerm(term=word.lower(), status=S.EXCLUDED))
            changes["themes_excluded"].append(word)
    return criteria


def answered_fields(obj: SearchObjective, criteria: SearchCriteria, update: CriteriaUpdate, answer: str | None,
                    short: bool, changes: dict) -> tuple[list[str], list[str]]:
    """(unrestricted, unknown): the fields the message says do not matter or are not known. An answer that names none
    ("any", "I don't know") is about the fields we asked for."""
    unrestricted: list[str] = list(update.unrestricted_fields)
    unknown: list[str] = list(update.unknown_fields)
    if short:  # a short answer only concerns what we asked (or, nothing asked, fields without a value)
        allowed = obj.asked or [f for f in FIELDS if not has_value(criteria, obj, f)]
        unrestricted = [f for f in unrestricted if f in allowed]
        unknown = [f for f in unknown if f in allowed]
    if answer and not (unknown or unrestricted):  # named fields: just those
        if obj.asked:
            (unknown if answer == "unknown" else unrestricted).extend(obj.asked)
            changes["codes"].append(f"reply_{answer}_for_asked")
        elif answer == "unrestricted":
            unrestricted.extend(f for f in ("country", "denomination", "period", "colors")
                                if status_of(obj, f, has_value(criteria, obj, f)) == S.UNSPECIFIED)
            changes["codes"].append("reply_relaxes_open_fields")
    return unrestricted, unknown


def relax_fields(obj: SearchObjective, criteria: SearchCriteria, names: list[str], changes: dict) -> SearchCriteria:
    """"Any denomination": the field does not matter, so an earlier value goes. (A theme is removed or excluded, never
    relaxed.)"""
    for name in dict.fromkeys(names):
        if name not in FIELDS or name == "theme":
            continue
        if has_value(criteria, obj, name):
            criteria = _cleared(criteria, name)
            changes["relaxed_values"].append(name)
        obj.statuses[name] = S.UNRESTRICTED
        changes["relaxed"].append(name)
    return criteria


def withdraw_fields(obj: SearchObjective, criteria: SearchCriteria, names: list[str], changes: dict) -> SearchCriteria:
    """"I don't know the year": the field is unknown, and a value given earlier is withdrawn (never by a short reply:
    `answered_fields`)."""
    for name in dict.fromkeys(names):
        if name not in FIELDS:
            continue
        # Place words read from the item ("Spitsbergen") are not the customer's claim to withdraw: they stay as
        # evidence, the country is unknown.
        only_words = name == "country" and not (criteria.countries or criteria.regions)
        if only_words or not has_value(criteria, obj, name):
            obj.statuses[name] = S.UNKNOWN
            changes["unknown"].append(name)
            continue
        if name == "theme":  # it stays as a hint: what is shown is still worth looking for
            _soften_themes(obj, obj.required_themes())
        else:
            criteria = _cleared(criteria, name)
            obj.statuses[name] = S.UNKNOWN
        changes["withdrawn"].append(name)
    return criteria


def soften_hedged(obj: SearchObjective, criteria: SearchCriteria, update: CriteriaUpdate, changes: dict) -> None:
    """"Probably Russian", "maybe the 1980s", "preferably blue": the value stays as a hint; it is no longer a
    requirement (a withdrawn certainty relaxes an earlier mandatory value the same way)."""
    for name, status in [*((f, S.UNCERTAIN) for f in update.uncertain_fields),
                         *((f, S.PREFERRED) for f in update.preferred_fields)]:
        if name in changes["relaxed"] or name in changes["withdrawn"]:
            continue
        if name == "theme":
            if obj.mode == SearchMode.THEMATIC_SEARCH:
                continue  # the theme IS the objective of a thematic search, never a mere hint
            fresh = [t.term for t in obj.themes if any(_same_theme(t.term, f) for f in changes["themes_added"])]
            if _soften_themes(obj, fresh or obj.required_themes()):
                changes["softened"].append(name)
        elif has_value(criteria, obj, name) and obj.statuses.get(name) != status:
            obj.statuses[name] = status
            changes["softened"].append(name)


def traits_as_themes(obj: SearchObjective, criteria: SearchCriteria, update: CriteriaUpdate,
                     proposed: SearchMode | None, changes: dict) -> None:
    """A thematic search without a theme ("polymer notes", "unusual shapes", "with USSR printed on them"): the trait IS
    what the items must show, so it becomes a required theme and is never silently dropped."""
    if (proposed or obj.mode) != SearchMode.THEMATIC_SEARCH or obj.required_themes():
        return
    traits = [criteria.material] if criteria.material else []
    if update.category and "material_narrows_overview" in changes["codes"]:
        traits.append(update.category)  # "tokens", "commemorative": a theme only when it narrows an overview
    traits += [*update.other, *(i for s in update.sides for i in s.inscriptions)]
    for trait in traits:
        if trait.strip() and not any(_same_theme(trait, t.term) for t in obj.themes):
            obj.themes.append(ThemeTerm(term=" ".join(trait.lower().split())))
            changes["themes_added"].append(trait)
            changes["codes"].append("trait_is_the_theme")


def switch_mode(obj: SearchObjective, criteria: SearchCriteria, mode: SearchMode, stated: set[str],
                changes: dict) -> None:
    changes["mode"] = {"from": str(obj.mode), "to": str(mode)}
    obj.mode = mode
    obj.mode_source = "customer"
    if mode == SearchMode.CURRENCY_OVERVIEW and criteria.denomination and "denomination" not in stated:
        # "These notes in general": a face value from an earlier message is kept, as a preference; only a value
        # named for the overview itself narrows it.
        obj.statuses["denomination"] = S.PREFERRED
        changes["codes"].append("earlier_value_kept_as_preference")


def _soften_themes(obj: SearchObjective, terms: list[str]) -> bool:
    """Required themes become preferences (hints for the search, never a requirement)."""
    changed = False
    for theme in obj.themes:
        if theme.term in terms and theme.status == S.REQUIRED:
            theme.status = S.PREFERRED
            changed = True
    return changed


def _next_mode(obj: SearchObjective, criteria: SearchCriteria, short: bool, proposed: SearchMode | None,
               changes: dict, intent: str, update: CriteriaUpdate, given: Collection[str] = ()) -> SearchMode:
    current = obj.mode
    if short:  # "any", "I don't know": an answer, never a new objective
        if proposed and proposed != current:
            changes["codes"].append("short_reply_keeps_mode")
        return current
    if current == SearchMode.CURRENCY_OVERVIEW and proposed != SearchMode.CURRENCY_OVERVIEW \
            and {"denomination", "catalog_number"} & set(given):
        # From a broad overview to one item: a face value or catalogue number the customer now names is the item
        # they mean (an explicit "all of the currency" keeps the overview, filtered by that value).
        changes["codes"].append("specific_value_ends_overview")
        return SearchMode.IDENTIFICATION
    if current == SearchMode.CURRENCY_OVERVIEW and proposed != SearchMode.CURRENCY_OVERVIEW \
            and (changes["themes_added"] or any(s.features or s.inscriptions for s in update.sides)) \
            and "theme" not in update.uncertain_fields and "theme" not in update.preferred_fields \
            and (criteria.denomination or proposed == SearchMode.IDENTIFICATION):
        # "Mine has Mount Fuji on it" after a currency's list: a design clue (not a mere preference) about one note
        # the customer has, so their item is identified from now on.
        changes["codes"].append("item_clue_ends_overview")
        return SearchMode.IDENTIFICATION
    candidate = proposed
    if candidate is None:
        if update.catalog_number and current == SearchMode.IDENTIFICATION and not obj.required_themes():
            return SearchMode.CATALOG_LOOKUP
        return current
    if candidate == SearchMode.CURRENCY_OVERVIEW and obj.required_themes():
        changes["codes"].append("overview_keeps_required_theme")  # relaxing never drops "cow"
        return SearchMode.THEMATIC_SEARCH
    if candidate == SearchMode.THEMATIC_SEARCH and not obj.required_themes() and not criteria.material \
            and not update.other:
        # "In general", but no theme to look for: the customer's currency or country as a whole, else no change.
        return SearchMode.CURRENCY_OVERVIEW if has_value(criteria, obj, "country") or criteria.currency else current
    if candidate == SearchMode.IDENTIFICATION and current != SearchMode.IDENTIFICATION \
            and intent != "change_search_mode":
        return current  # the model's default reading does not undo a thematic or overview objective
    if candidate == SearchMode.CATALOG_LOOKUP and not criteria.catalog_number:
        return current
    return candidate


# --- What next ------------------------------------------------------------------------------------------------------
@dataclass
class Decision:
    action: str  # ask | ask_period | search | overview | acknowledge | insufficient
    fields: list[str] = field(default_factory=list)
    code: str = ""

    def to_dict(self) -> dict:
        return {"action": self.action, "fields": self.fields, "code": self.code}


def searchable(criteria: SearchCriteria, objective: SearchObjective) -> bool:
    """Anything a search could start from: a place, a theme, a value with a currency, an inscription, a number."""
    return bool(has_value(criteria, objective, "country") or objective.required_themes() or criteria.catalog_number
                or criteria.currency or any(s.inscriptions or s.features for s in criteria.sides)
                or (criteria.denomination and criteria.year_from))


def decide(objective: SearchObjective, criteria: SearchCriteria, rounds: int, max_rounds: int,
           after_results: bool = False, material: bool = True) -> Decision:
    mode = objective.mode
    if after_results and not material:
        return Decision("acknowledge", code="no_new_constraint")
    open_fields = _askable(objective, criteria, mode)
    if mode == SearchMode.CURRENCY_OVERVIEW:
        if has_value(criteria, objective, "country") or criteria.currency:
            return Decision("overview", code="overview_ready")
        return Decision("ask", ["country"], "overview_needs_place") if "country" in open_fields and rounds < max_rounds \
            else Decision("insufficient", code="overview_without_place")
    if mode == SearchMode.CATALOG_LOOKUP:
        if not has_value(criteria, objective, "country") and "country" in open_fields and rounds < max_rounds:
            return Decision("ask", ["country"], "number_needs_issuer")
        return Decision("search", code="catalog_number")
    if mode == SearchMode.THEMATIC_SEARCH:
        if not objective.required_themes():
            if "theme" in open_fields and rounds < max_rounds:
                return Decision("ask", ["theme"], "thematic_needs_theme")
            return Decision("insufficient", code="thematic_without_theme")
        # Examples first: the place is an optional narrowing offered with the results. The search step asks it only
        # when our model has no example to offer (search_flow.run_search: "thematic_scope").
        return Decision("search", code="thematic_ready" if not scope_open(objective, criteria)
                        else "thematic_examples_first")
    # Identification of one item.
    if criteria.specificity() >= MIN_EVIDENCE_TO_SEARCH:
        return Decision("search", code="enough_evidence")
    if rounds < max_rounds and open_fields:
        best = open_fields[0]
        return Decision("ask_period" if best == "period" else "ask", [best], f"most_informative_{best}")
    if searchable(criteria, objective):
        return Decision("search", code="search_with_what_is_known" if open_fields else "nothing_left_to_ask")
    return Decision("insufficient", code="no_searchable_evidence")


def scope_open(objective: SearchObjective, criteria: SearchCriteria) -> bool:
    """A discovery search whose place is still open (not given, not "anywhere"), and not asked about yet."""
    status = status_of(objective, "country", has_value(criteria, objective, "country"))
    return status in (S.UNSPECIFIED, S.UNKNOWN) and not objective.was_asked("country", objective.mode)


def _askable(objective: SearchObjective, criteria: SearchCriteria, mode: SearchMode) -> list[str]:
    gains = GAIN[mode]
    out = []
    for name in sorted(gains, key=lambda f: -gains[f]):
        status = status_of(objective, name, has_value(criteria, objective, name))
        if status in SETTLED or status != S.UNSPECIFIED:
            continue
        if objective.was_asked(name, mode):
            continue  # never the same question twice in one mode
        out.append(name)
    return out


def ask_record(objective: SearchObjective, decision: Decision) -> SearchObjective:
    """The objective after asking: the fields are open questions (a bare reply refers to them)."""
    obj = objective.model_copy(deep=True)
    obj.asked = list(decision.fields)
    obj.history.append(Asked(fields=list(decision.fields), mode=obj.mode, code=decision.code))
    return obj


def objective_of(state: ReadState) -> SearchObjective:
    """The chat's search objective; chats saved before objectives existed get one from their criteria."""
    data = state.get("objective")
    return SearchObjective(**data) if data else objective_from_legacy(state)


def objective_from_legacy(state: ReadState) -> SearchObjective:
    """A chat saved before objectives existed: identification, with what its criteria imply."""
    obj = SearchObjective(mode=SearchMode.CURRENCY_OVERVIEW if state.get("overview") else SearchMode.IDENTIFICATION,
                          mode_source="legacy")
    criteria = SearchCriteria(**state.get("criteria", {}))
    for side in criteria.sides:
        for feature in side.features:
            if not any(_same_theme(feature, t.term) for t in obj.themes):
                obj.themes.append(ThemeTerm(term=feature.lower()))
    if criteria.era == "unknown":
        obj.statuses["period"] = S.UNKNOWN
    return obj
