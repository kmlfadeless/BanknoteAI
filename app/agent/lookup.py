"""From the customer's criteria and our model's hypotheses to catalog items: ONE catalog request per turn.

Planning is local and free (no request): every sensible lookup becomes a `Plan`, ranked by how much one request
is likely to cover:
1. a catalogue number the CUSTOMER gave, with a known country (direct lookup);
2. one page of a country's items in the right years, for ALL hypotheses of that country at once (grouped by issuer
   and compatible years): usually the most informative single request;
3. a catalogue number our model suggested (a hypothesis: catalogue numbers are not printed on the item, so it is
   our model's recollection; never the turn's automatic request while a page of the customer's country narrowed to
   the face value they named covers the same hypotheses: `stronger_page`);
4. a search by the customer's description.
Only the first plan is executed (one /types request; metadata lists are separate, cached, and budgeted). The others
are kept (state `search_plans`, those not in `plans_done`): the customer can explicitly ask for "one more search"
(exactly one more request), and after an unclear search the review step may choose one of them
(app/agent/review_agent.py: at most one extra request per message). There is no other second query, per-candidate
lookup, base-number retry, second country or pagination.

Items found are summaries. Local code links them to the hypotheses (app/agent/compare.py) and ranks them by
independent evidence (app/services/evaluation.py).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date

from app.agent import countries
from app.agent.catalog import Catalog, catalog_number
from app.agent.compare import Comparator
from app.agent.periods import CURRENT_SPAN, OLD_AGE, search_years
from app.agent.schemas import Identification, ItemDetails, ItemKind, SearchCriteria
from app.domain.denomination import stated_value

MAX_CANDIDATES = 5
PERIOD_TOLERANCE = 5  # years: a candidate from 1967 still fits "the early 1960s"
BY_NUMBER, BY_COUNTRY, BY_DESCRIPTION = "catalogue number", "country and years", "description"

# (text, year_from, year_to) -> our country codes: the local country finder.
Resolve = Callable[[str, int | None, int | None], list[str]]


@dataclass
class Hit:
    item: ItemDetails  # Numista data: short-term memory only
    found_by: str
    identification: int | None  # index of the hypothesis it belongs to


@dataclass
class Plan:
    """One possible catalog request, in our own data only (our country codes, years, numbers)."""

    method: str  # BY_NUMBER | BY_COUNTRY | BY_DESCRIPTION
    source: str  # customer | hypothesis | description
    codes: list[str] = field(default_factory=list)
    country: str = ""  # the place in words (hypothesis / customer), when no code is known
    year_from: int | None = None
    year_to: int | None = None
    number: str | None = None
    members: list[int] = field(default_factory=list)  # hypothesis indexes it covers
    value: str | None = None  # the face value its hypotheses share ("10"): the country's page is narrowed to it
    fallback: bool = False  # the photo reader's own country (`Identification.country_read`): "One more search" only
    # Title words: a text search's, chosen by an agent from our own evidence (title_words), or the landmark of a zero
    # euro note (`_landmark`): there are thousands of them, all of one face value, so nothing else narrows the page.
    words: str = ""

    def key(self) -> tuple:
        """What the request asks for. A number lookup sends no years (`execute`), so they do not make it another one."""
        years = (None, None) if self.method == BY_NUMBER else (self.year_from, self.year_to)
        return (self.method, tuple(self.codes), self.country.lower() if not self.codes else "", *years,
                self.number, self.value, self.words.casefold())

    def to_dict(self) -> dict:
        return asdict(self)


def request_key(plan: Plan, criteria: SearchCriteria) -> tuple:
    """What makes two requests equivalent (never paid twice in a chat). A text search sends the customer's words, so
    they are part of its key. Taken from the plan as it is sent: with the title words an agent chose."""
    key = tuple(str(v) for v in plan.key())
    if plan.method == BY_DESCRIPTION:
        words = criteria.model_dump(exclude={"observations"}, mode="json")
        key += (hashlib.sha256(json.dumps(words, sort_keys=True).encode()).hexdigest()[:16],)
    return key


def from_customer(plan: Plan, criteria: SearchCriteria) -> bool:
    """Is this a lookup of the catalogue number the customer gives now (not of one our model inferred)?"""
    return plan.method == BY_NUMBER and plan.source == "customer" \
        and plan.number == catalog_number(criteria.catalog_number)


def _open_candidates(candidates: list[Identification], criteria: SearchCriteria, resolve: Resolve,
                     trace: list[dict]) -> list[tuple[int, list[str]]]:
    """(hypothesis index, the issuers to look it up under) of the hypotheses worth a lookup."""
    open_candidates: list[tuple[int, list[str]]] = []
    for index, candidate in enumerate(candidates[:MAX_CANDIDATES]):
        if not fits_period(candidate, criteria):
            trace.append({"skipped": candidate.title, "reason": "outside the customer's period"})
            continue
        codes = resolve(candidate.country, candidate.year_from, candidate.year_to) or criteria.countries
        codes = [c for c in codes if c not in criteria.excluded_countries]
        if countries.ZERO_EURO in codes or is_zero_euro_claim(candidate):
            # A souvenir note, whatever country our model names for it: with the country it is about, if known.
            about = [c for c in codes if c != countries.ZERO_EURO] or [
                c for c in criteria.countries if c != countries.ZERO_EURO]
            codes = [countries.ZERO_EURO, *about]
        elif codes and criteria.countries and not set(codes) & set(criteria.countries) \
                and _related(codes, criteria.countries):
            # The customer named an issuer (e.g. a historical state) and our model named its predecessor or
            # successor: the customer's issuer is looked up first, the model's with it; never only the model's.
            trace.append({"issuer": candidate.title, "customer": criteria.countries, "model": codes})
            codes = list(dict.fromkeys([*criteria.countries, *codes]))
        if not codes and criteria.excluded_countries and resolve(candidate.country, None, None):
            trace.append({"skipped": candidate.title, "reason": "a country the customer ruled out"})
            continue
        open_candidates.append((index, codes))
    return open_candidates


def plan_searches(kind: ItemKind, candidates: list[Identification], criteria: SearchCriteria,
                  resolve: Resolve, trace: list[dict]) -> list[Plan]:
    """All sensible single-request lookups, best first, without duplicates. No request is sent."""
    plans: list[Plan] = []
    open_candidates = _open_candidates(candidates, criteria, resolve, trace)

    # 1. The customer's own catalogue number, with a country.
    number = catalog_number(criteria.catalog_number)
    if number and (criteria.countries or open_candidates):
        codes = criteria.countries or open_candidates[0][1]
        plans.append(Plan(BY_NUMBER, "customer", codes=list(codes), number=number,
                          year_from=criteria.year_from, year_to=criteria.year_to))

    # 2. One page per country for all its hypotheses; the country with most hypotheses (then the likeliest) first.
    groups: dict[tuple, list[tuple[int, list[str]]]] = {}
    for index, codes in open_candidates:
        groups.setdefault(_group(candidates[index], codes), []).append((index, codes))
    ranked_groups = sorted(groups.values(), key=lambda members: (-len(members), members[0][0]))
    for members in ranked_groups:
        indexes = [index for index, _ in members]
        year_from, year_to = _years(criteria, [candidates[i] for i in indexes])
        plans.append(Plan(BY_COUNTRY, "hypothesis", codes=list(members[0][1]), country=candidates[indexes[0]].country,
                          year_from=year_from, year_to=year_to, members=indexes,
                          value=_named_value(criteria, [candidates[i] for i in indexes]),
                          words=_landmark(criteria, [candidates[i] for i in indexes])
                          if members[0][1][:1] == [countries.ZERO_EURO] else ""))

    # 2b. The photo reader's own country, where the item showed a more specific issuer: the next page, never the
    # turn's automatic one (`stronger_page`). Only that country, not every related one.
    for index, codes in open_candidates:
        candidate = candidates[index]
        if not candidate.country_read:
            continue
        read = [c for c in resolve(candidate.country_read, candidate.year_from, candidate.year_to)
                if c not in criteria.excluded_countries and c not in codes]
        if read:
            year_from, year_to = _years(criteria, [candidate])
            plans.append(Plan(BY_COUNTRY, "hypothesis", codes=read, country=candidate.country_read,
                              year_from=year_from, year_to=year_to, members=[index],
                              value=_named_value(criteria, [candidate]), fallback=True))

    # 3. Our model's numbers: hypotheses, one request each, only as explicit further options.
    for index, codes in open_candidates:
        candidate = candidates[index]
        suggested = catalog_number(candidate.pick if kind == "banknote" else candidate.km)
        if suggested:
            plans.append(Plan(BY_NUMBER, "hypothesis", codes=list(codes), country=candidate.country, number=suggested,
                              year_from=candidate.year_from, year_to=candidate.year_to, members=[index]))

    # 4. The customer's description: the last resort, always possible.
    plans.append(Plan(BY_DESCRIPTION, "description", codes=list(criteria.countries)))

    unique: dict[tuple, Plan] = {}
    for plan in plans:
        first = unique.setdefault(plan.key(), plan)
        if plan.method == BY_NUMBER:  # one request for all hypotheses with this number, whatever their years
            first.members = list(dict.fromkeys([*first.members, *plan.members]))
    return list(unique.values())


def stronger_page(plan: Plan, plans: list[Plan], observed_countries: set[str]) -> int | None:
    """For a catalogue number our model inferred (not the customer's): the index of a plan that should be the turn's
    request instead, a page of a country the customer named (or their photo showed), narrowed to the face value they
    named, covering every hypothesis the number covers. None: the number may be looked up (the customer's own, or no
    such page). A number the model named for no hypothesis covers none: any such page is stronger.
    A fallback page (the photo reader's country) gives way to the page of the issuer the item showed."""
    if plan.fallback:
        return next((index for index, other in enumerate(plans) if other.method == BY_COUNTRY and not other.fallback
                     and set(plan.members) <= set(other.members)), None)
    if plan.method != BY_NUMBER or plan.source == "customer":
        return None
    return next((index for index, other in enumerate(plans)
                 if other.method == BY_COUNTRY and other.value and other.codes
                 and set(other.codes) <= observed_countries and set(plan.members) <= set(other.members)), None)


_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def evidence_words(candidates: list[Identification], criteria: SearchCriteria) -> set[str]:
    """The words a text search may use: our own hypotheses (names, issuers, what is shown, their summary) and the
    customer's description (place, face value, currency, what is shown and written). Never catalog text."""
    texts = [criteria.place_text, criteria.denomination, criteria.currency,
             *(w for s in criteria.sides for w in (*s.features, *s.inscriptions))]
    for c in candidates:
        texts += [c.title, c.country, c.denomination, c.currency, c.obverse, c.reverse, c.description]
    return {w.casefold() for t in texts if t for w in _TOKEN.findall(str(t))}


def title_words(wanted: str, allowed: set[str]) -> str:
    """An agent's words for the catalog's title search, when every word is in our evidence (evidence_words): at
    most five words, 60 characters. "" when not allowed."""
    words = " ".join(str(wanted or "").split())
    tokens = _TOKEN.findall(words)
    if not tokens or len(words) > 60 or len(tokens) > 5 or any(t.casefold() not in allowed for t in tokens):
        return ""
    return " ".join(tokens)


def execute(plan: Plan, catalog: Catalog, comparator: Comparator, kind: ItemKind, candidates: list[Identification],
            criteria: SearchCriteria, trace: list[dict], limit: int = 24) -> list[Hit]:
    """Exactly one catalog lookup (the catalog adapter sends at most one /types request per call)."""
    trace.append({"plan": plan.method, "source": plan.source, "countries": plan.codes, "years": [plan.year_from,
                                                                                               plan.year_to],
                  **({"number": plan.number} if plan.number else {})})
    indexes = [i for i in plan.members if i < len(candidates)]  # plans saved before the hypotheses changed
    members = [candidates[i] for i in indexes]
    if plan.method == BY_DESCRIPTION:
        extra = {"words": plan.words} if plan.words else {}
        return [Hit(item, BY_DESCRIPTION, None) for item in catalog.search(kind, criteria, limit, trace, **extra)]
    if plan.method == BY_NUMBER:
        found = catalog.find_by_number(kind, plan.codes, plan.country, plan.number or "", trace)
        return _linked(found, BY_NUMBER, indexes, members, comparator)
    page = catalog.browse(kind, plan.codes, plan.country, plan.year_from, plan.year_to, trace, value=plan.value,
                          **({"words": plan.words} if plan.words else {}))
    return _linked(page, BY_COUNTRY, indexes, members, comparator)


def is_zero_euro_claim(candidate: Identification) -> bool:
    """Does our model mean a zero euro souvenir note? By its face value: the country it names may be the one the note
    is about."""
    return stated_value(candidate.denomination) == 0 and "euro" in " ".join(
        v or "" for v in (candidate.denomination, candidate.currency, candidate.title)).lower()


_SOUVENIR_WORDS = {"zero", "euro", "euros", "souvenir", "note", "banknote", "schein", "billet", "eur", "the", "of"}
LANDMARK_WORDS = 4


def _landmark(criteria: SearchCriteria, candidates: list[Identification]) -> str:
    """What a zero euro note is about, for the catalog's title search: the first thing the customer said is on it, else
    the name our only hypothesis gives it. "" when neither names one in a few words."""
    said = [text for side in criteria.sides for text in (*side.features, *side.inscriptions)]
    titles = {c.title for c in candidates}
    for text in said or (titles if len(titles) == 1 else ()):
        tokens = [t for t in _TOKEN.findall(text) if not t.isdigit() and t.casefold() not in _SOUVENIR_WORDS]
        if 0 < len(tokens) <= LANDMARK_WORDS:
            return " ".join(tokens)
    return ""


def _named_value(criteria: SearchCriteria, candidates: list[Identification]) -> str | None:
    """The face value to narrow a country's page to: only one the customer (or the photo) named and all these
    hypotheses share. A thematic search ("any note with elephants") names none, so it keeps the whole page."""
    value = shared_face_value(candidates)
    return value if value is not None and stated_value(criteria.denomination) == float(value) else None


def shared_face_value(candidates: list[Identification]) -> str | None:
    """The face value all these hypotheses share, as it is written ("10" of "10 hryven"), to narrow a country's page:
    one page holds at most 50 of a country's items (Ukraine has 113 banknotes), and without the value the right
    one can be on a page never asked for. Only a whole number written as such: not "10 Millionen" (the catalog
    writes the word), not "1/2", not "1,000"."""
    found = set()
    for candidate in candidates:
        text = candidate.denomination or ""
        value = stated_value(text)
        if value is None or value < 1 or value != int(value):
            return None
        written = str(int(value))
        if not re.match(rf"\s*{written}\s*(?:$|[^\W\d_])", text):  # "10" or "10 hryven": the number, then the unit
            return None
        found.add(written)
    return found.pop() if len(found) == 1 else None


def _linked(items: list[ItemDetails], found_by: str, indexes: list[int], members: list[Identification],
            comparator: Comparator) -> list[Hit]:
    """Every item of the page, each linked to the plan's hypothesis it agrees with (local comparison) or to none.
    Nothing is dropped here: a record that does not fit a (possibly wrong) hypothesis is still a candidate; the
    ranking and the presentation policy decide what is shown (app/services/presentation.py)."""
    hits = []
    for item in items:
        link = None
        if members:
            [comparison] = comparator.compare(members, [item])
            if comparison.identification is not None:
                link = indexes[comparison.identification]
        hits.append(Hit(item, found_by, link))
    return hits


def _related(codes: list[str], others: list[str]) -> bool:
    """Is one of `codes` a predecessor or successor of one of `others` (our country data)?"""
    linked = {r for c in [*codes, *others] if (entry := countries.country(c)) for r in entry.related}
    return bool(linked & set(codes) or linked & set(others))


def _group(candidate: Identification, codes: list[str]) -> tuple:
    if codes[:1] == [countries.ZERO_EURO]:
        return tuple(codes[:2])  # the souvenir notes of one country are one page, those of another are not
    return tuple(codes[:1]) or (candidate.country.lower(),)


def fits_period(candidate: Identification, criteria: SearchCriteria, this_year: int | None = None) -> bool:
    """The customer's years (with some tolerance), or else the era: "Modern" leaves out series that stopped being
    issued long ago (a 1935 dollar, though still legal tender), "Old" those first issued in recent decades."""
    if not (candidate.year_from or candidate.year_to):
        return True
    this_year = this_year or date.today().year
    if not (criteria.year_from or criteria.year_to):
        if criteria.era == "current":  # no end year: still issued
            return candidate.year_to is None or candidate.year_to >= this_year - CURRENT_SPAN
        if criteria.era == "old":
            return (candidate.year_from or candidate.year_to) <= this_year - OLD_AGE + PERIOD_TOLERANCE
        return True
    low, high = search_years(criteria.year_from, criteria.year_to, None, this_year)  # one end only: open
    c_low, c_high = candidate.year_from or candidate.year_to, candidate.last_year(this_year)  # no end: still issued
    return c_low <= high + PERIOD_TOLERANCE and c_high >= low - PERIOD_TOLERANCE


def _years(criteria: SearchCriteria, candidates: list[Identification],
           this_year: int | None = None) -> tuple[int | None, int | None]:
    """The years to browse: the candidates' own span (with some tolerance) within the customer's period; the
    customer's period alone when the candidates have no years or fall outside it ("until 1996" and candidates of
    1994-1995: 1989-1996, not 1946-1996); the candidates' span when the customer gave no period."""
    this_year = this_year or date.today().year
    customer = search_years(criteria.year_from, criteria.year_to, criteria.era, this_year)
    starts = [c.year_from or c.year_to for c in candidates if c.year_from or c.year_to]
    ends = [c.last_year(this_year) or c.year_from for c in candidates if c.year_from or c.year_to]
    if not starts:
        return customer
    low, high = min(starts) - PERIOD_TOLERANCE, min(max(ends) + PERIOD_TOLERANCE, this_year)
    if customer[0] is None:
        return low, high
    low, high = max(low, customer[0]), min(high, customer[1])
    return (low, high) if low <= high else customer
