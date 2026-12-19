"""Behaviour through the whole offline workflow: what the customer sees (results, their order, their statuses, the
reply), how many catalog requests were made, what is kept in memory. Synthetic catalog content and scripted model
readings only: no network, no model, no Numista."""

import re

import pytest

from app.agent import overview, pictures
from app.agent.schemas import CurrencyOverview, Identification, NoteName, Picture
from app.domain.denomination import face_value, item_value
from tests.test_scenarios import FixtureCatalog, note, texts


def side_note(id_, country, value, currency, years, reverse="", obverse="", title=None):
    return note(id_, country, value, currency, years, title=title, obverse=obverse, reverse=reverse)


# Synthetic items: titles and sides are invented for these tests.
ZERO_EURO = [side_note(f"zx-{i}", "Zero euro souvenir notes", "0", "Euro", str(year), obverse=landmark,
                       title=f"0 Euro - {landmark} {year}")
             for i, (landmark, year) in enumerate([("Eiffel Tower", 2015), ("Colosseum", 2016), ("Big Ben", 2017),
                                                   ("Brandenburg Gate", 2018), ("Sagrada Familia", 2019),
                                                   ("Atomium", 2020), ("Charles Bridge", 2021),
                                                   ("Little Mermaid", 2022)])]
INDIA = [side_note("ix-5", "India", "5", "Rupees", "2001-2010", reverse="tractor"),
         side_note("ix-10", "India", "10", "Rupees", "2001-2010", reverse="elephant, rhinoceros and tiger"),
         side_note("ix-20", "India", "20", "Rupees", "2001-2010", reverse="palm trees"),
         side_note("ix-50", "India", "50", "Rupees", "2001-2010", reverse="parliament"),
         side_note("ix-100", "India", "100", "Rupees", "2001-2010", reverse="mountains"),
         side_note("ix-500", "India", "500", "Rupees", "2001-2010", reverse="salt march")]
BELARUS = [side_note(f"bx-{v}", "Belarus", str(v), "Rubles", "1992", reverse=animal)
           for v, animal in ((1, "hare"), (5, "elk"), (25, "bison"), (1000, "squirrel"), (5000, "lynx"))]
SYNTHETIC = ZERO_EURO + INDIA + BELARUS


class SyntheticCatalog(FixtureCatalog):
    """Lookups give summaries (like the real catalog); `get` gives the full record, optionally a different one."""

    def __init__(self, items, full=None, broken=False):
        super().__init__(items)
        self.full, self.broken = full or {}, broken

    def search(self, *args, **kwargs):  # like Numista's search: summaries only
        from app.agent.catalog import _summary
        return [_summary(i).model_copy(update={"match": i.match}) for i in super().search(*args, **kwargs)]

    def get(self, item_id):
        self.calls["details"] += 1
        if self.broken:
            from app.agent.catalog import CatalogError
            raise CatalogError("unavailable")
        return self.full.get(item_id) or self._items.get(item_id)


@pytest.fixture
def bx(chat):
    def use(catalog):
        chat.graph_deps.catalog = catalog
        chat.service._catalog = catalog
        chat.fixture = catalog
        return catalog

    chat.use = use
    use(SyntheticCatalog(SYNTHETIC))
    return chat


def shown(chat):
    return [r["id"] for r in chat.state().get("results", [])]


def requests_of(chat, family):
    return chat.fixture.calls[family]


def lookups(chat):
    """Search-type requests (the "zero or one per message" rule); details are counted apart."""
    return sum(chat.fixture.calls[f] for f in ("search", "browse", "number"))


POPULARITY = re.compile(r"popular|best[- ]?sell|most (collected|wanted|common)|\d+\s?%|collectors? (love|prefer)", re.I)


# --- Zero euro souvenir notes ---------------------------------------------------------------------------------------
ZERO_EURO_OVERVIEW = CurrencyOverview(country="Zero euro souvenir notes", currency="Euro", catalog_words=["Euro"],
                                      year_from=2015, notes=[NoteName(title="0 Euro souvenir", denomination="0")])


def test_broad_zero_euro_discovery_shows_a_few_real_examples_with_an_honest_scope(bx):
    bx.brain.overview_info = ZERO_EURO_OVERVIEW
    bx.start(era="modern")
    reply = bx.say("Show me zero euro souvenir banknotes", intent="describe", search_mode="currency_overview",
                   criteria_update={"place": "zero euro", "denomination": "0"})
    ids = shown(bx)
    assert bx.fixture.calls == {"search": 0, "browse": 1, "number": 0, "details": 0, "figures": 0}
    assert 3 <= len(ids) <= 5 and set(ids) <= {i.id for i in ZERO_EURO}  # only zero euro notes, a few of them
    assert len(set(ids)) == len(ids)
    text = texts(reply)[-1]
    assert f"{len(ids)} of the {len(ZERO_EURO)}" in text  # the scope in counts we really have
    assert not POPULARITY.search(text)


def test_asking_for_popular_zero_euro_notes_never_invents_popularity(bx):
    bx.brain.overview_info = ZERO_EURO_OVERVIEW
    bx.start(era="modern")
    reply = bx.say("What are the most popular zero euro notes?", intent="describe", search_mode="currency_overview",
                   criteria_update={"place": "zero euro"})
    text = " ".join(texts(reply))
    assert not POPULARITY.search(text)  # no popularity claim, figure or ranking we do not have
    assert 3 <= len(shown(bx)) <= 5 and bx.fixture.requests == 1
    bx.say("show me the others", intent="request_more_results")
    assert len(shown(bx)) == len(ZERO_EURO) - 5 and bx.fixture.requests == 1  # the rest, at no new request


def test_a_zero_euro_note_with_a_landmark_is_found_by_its_zero_value(bx):
    bx.brain.identifications = [Identification(title="0 Euro Eiffel Tower", country="Zero euro souvenir notes",
                                               denomination="0", currency="Euro", year_from=2015, year_to=2015,
                                               obverse="Eiffel Tower", description="Scripted hypothesis.")]
    bx.start(era="modern")
    bx.say("A 0 euro souvenir note with the Eiffel Tower, from 2015", intent="describe",
           search_mode="identification", criteria_update={"place": "zero euro", "denomination": "0",
                                                          "year_from": 2015, "year_to": 2015,
                                                          "sides": [{"features": ["Eiffel Tower"]}]})
    state = bx.state()
    assert state["criteria"]["countries"] == ["zero_euro"] and face_value(state["criteria"]["denomination"]) == 0
    assert shown(bx)[:1] == ["zx-0"] and lookups(bx) <= 1


# --- Zero as a face value: sorting and pictures ----------------------------------------------------------------------
def test_zero_is_a_face_value_when_sorting_not_a_missing_one():
    zero = side_note("z", "Zero euro souvenir notes", "0", "Euro", "2019", title="0 Euro - 5th anniversary edition")
    one = side_note("o", "Demo Republic", "1", "Dollar", "2019")
    unknown = side_note("u", "Demo Republic", "", "Dollar", "2019", title="Souvenir sheet")
    assert item_value(zero.denomination, zero.title) == 0  # not the "5" of the title
    assert item_value("", "2 Dollars") == 2 and item_value(None, None) is None
    assert [i.id for i in overview.by_face_value([unknown, one, zero])] == ["z", "o", "u"]


def test_a_zero_euro_picture_must_name_the_zero_value():
    item = side_note("z", "Zero euro souvenir notes", "0", "Euro", "2018", title="0 Euro - 5 years of the bridge")

    def picture(name):
        return Picture(file=f"File:{name}", image="https://upload.example/x.jpg", page="https://commons.example/x")

    found = [picture("0 Euro souvenir note 2018 obverse.jpg"), picture("5 Euro note 2018 obverse.jpg")]
    assert [p.file for p in pictures.fitting(item, found)] == ["File:0 Euro souvenir note 2018 obverse.jpg"]


# --- Thematic search with relevant results ---------------------------------------------------------------------------
def test_a_thematic_search_shows_the_relevant_notes_in_the_models_order(bx):
    bx.brain.identifications = [  # the model's relevance order: not the face value order
        Identification(title="10 Rupees elephant", country="India", denomination="10", currency="Rupees",
                       year_from=2001, year_to=2010, reverse="elephant", description="Scripted."),
    ]
    bx.start(era="modern")
    bx.say("Indian banknotes with elephants, any denomination", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", "unrestricted_fields": ["denomination"],
                            "sides": [{"features": ["elephants"]}]})
    ids = shown(bx)
    assert ids == ["ix-10"]  # the note that shows elephants; tractors, palms and parliaments are not presented
    assert bx.fixture.requests == 1
    assert bx.state()["results"][0]["theme_status"] in ("hypothesis", "reference")  # a summary never verifies it


# --- Denominations of all kinds -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("value, expected", [("0", 0), ("1/2", 0.5), ("5 000", 5000), ("1 million", 1_000_000),
                                             ("25", 25), ("0.5", 0.5), ("100", 100)])
def test_face_values_of_all_kinds_are_read(value, expected):
    assert face_value(value) == expected


@pytest.mark.parametrize("value, expected", [("5 000", "bx-5000"), ("25", "bx-25"), ("1", "bx-1")])
def test_the_customers_face_value_picks_the_right_note(bx, value, expected):
    bx.start(era="historical")
    bx.say(f"A Belarusian {value} rubles note from 1992", intent="describe",
           criteria_update={"place": "Belarus", "denomination": value, "year_from": 1992, "year_to": 1992})
    assert shown(bx)[:1] == [expected] and lookups(bx) == 1 and requests_of(bx, "details") <= 1


# --- Corrections ---------------------------------------------------------------------------------------------------------
def test_a_correction_replaces_the_country_value_and_years(bx):
    bx.start(era="historical")
    bx.say("A Russian 1 ruble note from 1961", intent="describe",
           criteria_update={"place": "Russia", "denomination": "1", "year_from": 1961, "year_to": 1961})
    before = lookups(bx)
    bx.say("Sorry, it is Belarusian, 5 rubles from 1992", intent="correct",
           criteria_update={"place": "Belarus", "denomination": "5", "year_from": 1992, "year_to": 1992})
    criteria = bx.state()["criteria"]
    assert criteria["countries"] == ["by"] and "ru" not in criteria["countries"]
    assert face_value(criteria["denomination"]) == 5 and (criteria["year_from"], criteria["year_to"]) == (1992, 1992)
    assert shown(bx)[:1] == ["bx-5"] and lookups(bx) - before <= 1
    words = bx.brain.last_description
    assert words.index("Russian") < words.index("Belarusian")  # the hypotheses see the correction last


# --- Details preload through the whole search -----------------------------------------------------------------------
def squirrel_search(chat):
    chat.start(era="historical")
    chat.say("A Belarusian 1000 rubles note from 1992", intent="describe",
             criteria_update={"place": "Belarus", "denomination": "1000", "year_from": 1992, "year_to": 1992})
    return chat.state()


def test_a_confident_match_is_shown_from_its_full_record(bx):
    state = squirrel_search(bx)
    result = state["results"][0]
    assert result["id"] == "bx-1000" and state["search_outcome"] == "strong"
    assert result["verification"] == "verified" and result["confidence"] == "strong"
    assert bx.memory.get(bx.id, "bx-1000").record == "full"  # preloaded once
    assert bx.fixture.calls["details"] == 1 and lookups(bx) == 1
    bx.service.details(bx.id, 1, user_id="user-1")  # "More details" now costs nothing
    assert bx.fixture.calls["details"] == 1


def test_a_full_record_that_contradicts_the_summary_is_never_shown_as_a_verified_match(bx):
    contradicting = side_note("bx-1000", "Belarus", "1000", "Rubles", "1965", reverse="squirrel")  # other years
    bx.use(SyntheticCatalog(SYNTHETIC, full={"bx-1000": contradicting}))
    state = squirrel_search(bx)
    assert state["search_outcome"] != "strong"
    for result in state.get("results", []):
        assert result["verification"] != "verified" and result["confidence"] != "strong"
    by_id = {r["id"]: r for r in state.get("results", [])}
    assert "bx-1000" not in by_id or by_id["bx-1000"]["verification"] == "contradicted"
    reply = texts(bx.service.history(bx.id))[-1]
    assert "matches what you described" not in reply
    assert bx.memory.get(bx.id, "bx-1000").years == "1965"  # the memory holds the full record, not the summary
    assert bx.fixture.calls["details"] == 1


def test_a_failed_preload_keeps_the_summary_result(bx):
    bx.use(SyntheticCatalog(SYNTHETIC, broken=True))
    state = squirrel_search(bx)
    assert state["results"][0]["id"] == "bx-1000" and state["search_outcome"] == "strong"
    assert bx.memory.get(bx.id, "bx-1000").record == "summary"
    assert bx.fixture.calls["details"] == 1 and lookups(bx) == 1
