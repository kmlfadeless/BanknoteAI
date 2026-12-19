"""Evidence-based ranking (app/domain/ranking.py): customer evidence first, hypotheses second, LLM order last."""

from app.domain import ranking
from app.domain.ranking import Code, Customer, Hypothesis, Record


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
