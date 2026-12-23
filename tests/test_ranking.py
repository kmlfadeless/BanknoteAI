"""Evidence-based ranking (app/domain/ranking.py): customer evidence first, hypotheses second, LLM order last."""

import pytest

from app.domain import ranking
from app.domain.ranking import WEIGHTS, Code, Customer, Hypothesis, Record, Tally


def record(item_id="a", country="ua", value=100.0, years=(2014,), number=None, sides=None):
    return Record(item_id=item_id, country=country, country_in_regions={"europe"}, related_to=set(), value=value,
                  years=list(years), currency_words={"hryvnia"}, sides=sides, verified_number=number)


UA_100 = Customer(countries=["ua"], value=100.0, year_from=2014, year_to=2014)


def test_a_requested_number_is_never_evidence_and_suffixes_differ():
    p222 = Hypothesis(countries=["ua"], value=None, year_from=None, year_to=None, number="222")
    variant = ranking.score(record(number="222a"), Customer(), [p222], None, 0)
    assert Code.NUMBER_VERIFIED not in variant.evidence and Code.NUMBER_CONFLICT in variant.evidence
    summary = ranking.score(record(number=None), Customer(), [p222], None, 0)  # summary: nothing verified
    assert Code.NUMBER_VERIFIED not in summary.evidence and Code.NUMBER_CONFLICT not in summary.evidence
    exact = ranking.score(record(number="222"), Customer(), [p222], None, 0)
    assert Code.NUMBER_VERIFIED in exact.evidence
    assert ranking.normalize_number("P-222a") == "222a" and ranking.normalize_number("Pick 222") == "222"


def test_evidence_beats_the_models_order():
    first_by_model = ranking.score(record("wrong", value=50.0), UA_100, [], None, prior_index=0)
    second_by_model = ranking.score(record("right"), UA_100, [], None, prior_index=1)
    ordered, outcome = ranking.rank([first_by_model, second_by_model])
    assert [r.item_id for r in ordered] == ["right", "wrong"] and outcome == "strong"


def test_the_models_order_breaks_ties_and_close_ones_are_ambiguous():
    a = ranking.score(record("a"), UA_100, [], None, prior_index=0)
    b = ranking.score(record("b"), UA_100, [], None, prior_index=1)
    ordered, outcome = ranking.rank([b, a])
    assert [r.item_id for r in ordered] == ["a", "b"] and outcome == "ambiguous"


def test_missing_sides_are_unknown_not_a_match_and_excluded_countries_conflict():
    customer = Customer(countries=["ua"], excluded=["ru"], side_words=[("obverse", {"trident"})])
    summary = ranking.score(record(), customer, [], None, 0)
    assert Code.SIDES_UNKNOWN in summary.evidence and Code.SIDE_FEATURE_MATCH not in summary.evidence
    excluded = ranking.score(record(country="ru"), customer, [], None, 0)
    assert Code.COUNTRY_EXCLUDED in excluded.evidence and excluded.conflicts
    assert ranking.rank([excluded])[1] == "weak" and ranking.rank([])[1] == "empty"


def test_hypothesis_fields_the_customer_stated_are_not_counted_twice():
    hypothesis = Hypothesis(countries=["ua"], value=100.0, year_from=2014, year_to=2014, number=None)
    with_customer = ranking.score(record(), UA_100, [hypothesis], None, 0)
    assert with_customer.hypothesis_score == 0  # place, value and years came from the customer already
    alone = ranking.score(record(), Customer(), [hypothesis], None, 0)
    assert alone.hypothesis_score > 0


# --- One kind of evidence at a time -----------------------------------------------------------------------------------
W = WEIGHTS
COW, TRAIN = [frozenset({"cow"}), frozenset({"cattle"})], [frozenset({"steam", "train"})]


def tallied(rule, given, customer):
    tally = Tally()
    status = rule(tally, given, customer, W)
    return (tally.codes, tally.points, tally.conflicts), status


def made(**fields):
    base = {"item_id": "a", "country": "ua", "country_in_regions": {"europe"}, "related_to": {"soviet_union"},
            "value": 100.0, "years": [2014], "currency_words": {"hryvnia"}, "sides": None, "verified_number": None}
    return Record(**base | fields)


@pytest.mark.parametrize("customer, codes, points, conflicts", [
    ({}, [], 0, 0), ({"countries": ["ua"]}, [Code.COUNTRY_MATCH], W.country, 0),
    ({"countries": ["ru"], "related": ["ua"]}, [Code.COUNTRY_RELATED], W.related_country, 0),
    ({"countries": ["soviet_union"]}, [Code.COUNTRY_RELATED], W.related_country, 0),
    ({"countries": ["ca"], "regions": ["europe"]}, [Code.REGION_MATCH], W.region, 0),
    ({"countries": ["ca"]}, [Code.COUNTRY_CONFLICT], 0, 1),
    ({"countries": ["ca"], "soft": frozenset({"country"})}, [], 0, 0),  # "probably Canadian"
    ({"regions": ["asia"]}, [], 0, 0),
    ({"countries": ["ua"], "excluded": ["ua"]}, [Code.COUNTRY_EXCLUDED], 0, 2)])  # ruled out wins, and weighs double
def test_place(customer, codes, points, conflicts):
    assert tallied(ranking.place_evidence, made(), Customer(**customer))[0] == (codes, points, conflicts)


def test_an_unknown_issuer_is_no_evidence():
    assert tallied(ranking.place_evidence, made(country=None), Customer(countries=["ca"], excluded=["ru"]))[0] == (
        [], 0, 0)


@pytest.mark.parametrize("record_, customer, expected", [
    ({}, {}, ([], 0, 0)), ({}, {"value": 100.0}, ([Code.VALUE_MATCH], W.value, 0)),
    ({"value": None}, {"value": 100.0}, ([Code.VALUE_UNKNOWN], 0, 0)),
    ({}, {"value": 50.0}, ([Code.VALUE_CONFLICT], 0, 1)),
    ({}, {"value": 50.0, "soft": frozenset({"denomination"})}, ([], 0, 0)),
    ({"unit": "kopeks"}, {"value": 100.0, "unit": "rubles"}, ([Code.UNIT_CONFLICT], 0, 1)),  # same amount
    ({"unit": "kopeks"}, {"value": 100.0, "unit": "rubles", "soft": frozenset({"currency"})},
     ([Code.VALUE_MATCH], W.value, 0)),
    ({"unit": "kopeks"}, {"value": 50.0, "unit": "rubles", "soft": frozenset({"currency"})},
     ([Code.VALUE_CONFLICT], 0, 1)),
    ({"unit": None}, {"value": 100.0, "unit": "rubles"}, ([Code.VALUE_MATCH], W.value, 0))])
def test_face_value(record_, customer, expected):
    assert tallied(ranking.value_evidence, made(**record_), Customer(**customer))[0] == expected


@pytest.mark.parametrize("years, customer, expected", [
    ([2014], {}, ([], 0, 0)), ([2014], {"year_from": 2010, "year_to": 2020}, ([Code.YEARS_MATCH], W.years, 0)),
    ([2014], {"year_from": 1990}, ([Code.YEARS_CONFLICT], 0, 1)),
    ([], {"year_from": 1990}, ([Code.YEARS_UNKNOWN], 0, 0)),
    ([2014], {"year_from": 1990, "soft": frozenset({"period"})}, ([Code.YEARS_UNKNOWN], 0, 0))])  # "maybe 1990"
def test_years(years, customer, expected):
    assert tallied(ranking.years_evidence, made(years=years), Customer(**customer))[0] == expected


def test_words_only_ever_count_for_a_record():
    customer = Customer(currency_words={"hryvnia"}, detail_words={"commemorative"}, preferred_themes=[COW])
    assert tallied(ranking.word_evidence, made(currency_words={"yen"}), customer)[0] == ([], 0, 0)
    full = made(currency_words={"hryvnia", "commemorative"}, title_words=frozenset({"cattle"}))
    assert tallied(ranking.word_evidence, full, customer)[0] == (
        [Code.CURRENCY_MATCH, Code.DETAIL_MATCH, Code.PREFERENCE_MATCH], 3 * W.currency, 0)


SIDES = {"obverse": {"lenin"}, "reverse": {"steam", "train"}}


@pytest.mark.parametrize("sides, wanted, expected", [
    (None, [("obverse", {"lenin"})], ([Code.SIDES_UNKNOWN], 0, 0)), (None, [], ([], 0, 0)),
    (SIDES, [("obverse", {"lenin"})], ([Code.SIDE_FEATURE_MATCH], 1, 0)),
    (SIDES, [("obverse", {"train"})], ([Code.SIDE_FEATURE_MATCH, Code.SIDE_MISMATCH], 1, 0)),  # front and back mixed up
    (SIDES, [("unknown", {"train"})], ([Code.SIDE_FEATURE_MATCH], 1, 0)), (SIDES, [("obverse", {"cow"})], ([], 0, 0))])
def test_sides(sides, wanted, expected):
    assert tallied(ranking.side_evidence, made(sides=sides), Customer(side_words=wanted))[0] == expected


@pytest.mark.parametrize("record_, themes, excluded, codes, status", [
    ({}, [], [], [], "not_required"), ({}, [TRAIN], [], [], "unverified"),
    ({"sides": SIDES}, [TRAIN], [], [Code.THEME_VERIFIED], "verified"),
    ({"sides": {"obverse": {"train"}}}, [TRAIN], [], [], "not_found"),  # every word of an alternative
    ({"sides": {"obverse": {"steam"}, "reverse": {"cattle"}}, "title_words": frozenset({"train"})}, [TRAIN, COW], [],
     [Code.THEME_VERIFIED], "verified"),
    ({"sides": SIDES}, [TRAIN, COW], [], [], "not_found"),
    ({"sides": SIDES}, [], [TRAIN], [Code.THEME_EXCLUDED], "not_required"),
    ({"sides": SIDES}, [TRAIN], [TRAIN], [Code.THEME_EXCLUDED, Code.THEME_VERIFIED], "verified"),  # conflicting wishes
    ({"title_words": frozenset({"steam", "train"})}, [], [TRAIN], [], "not_required")])  # a title never rules out
def test_themes(record_, themes, excluded, codes, status):
    (found, _, conflicts), told = tallied(ranking.theme_evidence, made(**record_),
                                          Customer(themes=themes, excluded_themes=excluded))
    assert (found, told) == (codes, status) and conflicts == codes.count(Code.THEME_EXCLUDED)


def guess(**fields):
    base = {"countries": ["ua"], "value": 100.0, "year_from": 2014, "year_to": 2014, "number": None}
    return Hypothesis(**base | fields)


@pytest.mark.parametrize("record_, customer, hypothesis, codes, points", [
    ({}, {}, {}, [Code.HYPOTHESIS_COUNTRY, Code.HYPOTHESIS_VALUE, Code.HYPOTHESIS_YEARS], 1.5),
    ({}, {"countries": ["ua"], "value": 100.0, "unit": "hryvnia", "year_from": 2014}, {}, [], 0),  # all stated
    ({"unit": "kopeks"}, {}, {"unit": "rubles", "countries": [], "year_from": None, "year_to": None},
     [Code.HYPOTHESIS_VALUE_CONFLICT], -0.5),
    ({"unit": "rubles"}, {"value": 100.0, "countries": ["ua"], "year_from": 2014}, {"unit": "rubles"},
     [Code.HYPOTHESIS_VALUE], 0.5),  # the customer's bare amount: the hypothesis adds its unit
    ({"verified_number": "222a"}, {"countries": ["ua"]}, {"number": "222", "value": None, "year_from": None,
                                                          "year_to": None}, [Code.NUMBER_CONFLICT], 0)])
def test_what_a_hypothesis_adds(record_, customer, hypothesis, codes, points):
    found = ranking.hypothesis_evidence(made(**record_), Customer(**customer), guess(**hypothesis), W)
    assert (found.codes, found.points, found.conflicts) == (codes, points, 0)


def test_the_best_of_several_hypotheses_and_the_first_among_equals():
    far, near = guess(value=5.0, countries=["ca"]), guess()
    assert ranking.best_hypothesis(made(), Customer(), [far, near, near], None, W)[0] == 1
    index, agreement = ranking.best_hypothesis(made(), Customer(), [far, near], 0, W)  # linked: no other counts
    assert index == 0 and Code.HYPOTHESIS_VALUE_CONFLICT in agreement.codes
    assert ranking.best_hypothesis(made(), Customer(), [far], 7, W) == (None, Tally())


@pytest.mark.parametrize("linked, belongs", [(None, None), (0, 0)])
def test_a_record_belongs_to_a_hypothesis_that_agrees_or_is_linked(linked, belongs):
    wrong = guess(value=5.0, countries=["ca"], year_from=1990, year_to=1990)
    scored = ranking.score(made(), Customer(), [wrong], linked, 0)
    assert scored.hypothesis == belongs and scored.hypothesis_score == -0.5


def test_a_theme_only_the_hypothesis_shows_stays_a_hypothesis():
    scored = ranking.score(made(), Customer(themes=[COW]), [guess(depicts={"cow"})], None, 0)
    assert scored.theme_status == "hypothesis" and scored.evidence[-1] == Code.THEME_HYPOTHESIS
    full = ranking.score(made(sides=SIDES), Customer(themes=[COW]), [guess(depicts={"cow"})], None, 0)
    assert full.theme_status == "not_found"  # the record's own description wins


def test_the_parts_add_up():
    customer = Customer(countries=["ca"], value=100.0, year_from=2014, currency_words={"hryvnia"}, themes=[TRAIN])
    scored = ranking.score(made(sides=SIDES), customer, [guess()], None, prior_index=2)
    assert scored.conflicts == 1
    assert scored.customer_score == W.value + W.years + W.currency + W.side_feature - W.conflict
    assert scored.prior == -2 * W.prior_step and scored.total == scored.customer_score + scored.prior
    assert scored.evidence == [Code.COUNTRY_CONFLICT, Code.VALUE_MATCH, Code.YEARS_MATCH, Code.CURRENCY_MATCH,
                               Code.THEME_VERIFIED]
