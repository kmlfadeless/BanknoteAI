"""A broad theme is shown by what is a kind of it ("animals": a lion), in our model's own words or by our vocabulary's
relations, and a ruled-out one is recognised the same way. Nothing of this verifies a suggestion."""
import json

import pytest
from langchain_core.runnables import RunnableLambda

from app.agent.llm import LlmBrain, compact_schema
from app.agent.schemas import Identification, Identifications, ResultRef, SearchCriteria, ThematicIdentifications
from app.domain.objective import SearchObjective
from app.domain.ranking import shows
from app.knowledge.themes import excludes, expand, stems
from app.services import evaluation, search_results


def guess(design, *claims, **fields):
    return Identification(**{"title": f"100 Units, {design}", "country": "Kenya", "denomination": "100",
                             "reverse": design, "description": "Scripted.", "claimed_themes": list(claims)} | fields)


def offered(guesses, required, excluded=()):
    objective = SearchObjective(mode="thematic_search", themes=[
        *({"term": t, "status": "required"} for t in required), *({"term": t, "status": "excluded"} for t in excluded)])
    state = {"item_kind": "banknote", "objective": objective.model_dump(mode="json")}
    found = search_results.ai_suggestions(guesses, set(), SearchCriteria(), objective, state, 5, 1)
    return [(ref.identification.reverse, ref.theme_status, ref.verification) for _, ref in found]


@pytest.mark.parametrize("theme, design, does", [
    ("animals", "Lion and cub", True), ("animals", "African elephants", True), ("birds", "Golden eagle", True),
    ("vehicles", "Steam locomotive", True), ("trains", "Steam locomotive", True), ("wildlife", "Elephant", True),
    ("eagle", "Birds in flight", False), ("steam locomotive", "Train", False), ("animals", "Parliament", False),
    ("birds", "Elephant", False),  # an animal like an eagle, but no bird
])
def test_the_special_shows_the_general_and_never_the_other_way_round(theme, design, does):
    assert shows(expand(theme).alternatives(), stems(design)) is does


def test_animals_find_lions_and_elephants_without_the_birds_that_were_ruled_out():
    guesses = [guess("Lion"), guess("Elephants"), guess("Eagle over a lake"), guess("Parliament"),
               guess("Golden lion tamarin", "animals"), guess("Grey crowned crane", "animals", "birds")]
    assert offered(guesses, ["animals"], ["birds"]) == [
        (design, "hypothesis", "unverified") for design in ("Lion", "Elephants", "Golden lion tamarin")]


def test_a_theme_no_vocabulary_knows_is_our_models_claim_and_stays_an_assumption():
    guesses = [guess("Marie Curie", "famous scientists"), guess("A king")]
    assert offered(guesses, ["famous scientists"]) == [("Marie Curie", "hypothesis", "unverified")]


def test_a_claim_our_vocabulary_contradicts_does_not_count():
    assert excludes("steam locomotive", stems("Electric train")) and not excludes("animals", stems("Lion"))
    assert offered([guess("Electric train", "steam locomotive")], ["steam locomotive"]) == []


def test_a_catalog_record_is_verified_only_by_its_own_words():
    from tests.test_behaviour import side_note
    lion, plain = (side_note(i, "Kenya", "100", "Shillings", "2010", title=t)
                   for i, t in (("a", "100 Shillings - Lion"), ("b", "100 Shillings")))
    claim = guess("Lion", "animals", currency="Shilling")
    ranked, _ = evaluation.evaluate([(i.model_copy(update={"record": "summary"}), 0, 0) for i in (lion, plain)],
                                    SearchCriteria(), [claim], "banknote", ["animals"])
    assert {r.item_id: r.theme_status for r in ranked} == {"a": "verified", "b": "hypothesis"}


# --- What the model is asked, and what is kept of its answer ----------------------------------------------------------
class Answering:
    def __init__(self, items):
        self.items, self.schemas = items, []

    def with_structured_output(self, schema):
        self.schemas.append(schema)
        return RunnableLambda(lambda messages: {"items": self.items})


ITEM = {"title": "100 Shillings", "country": "Kenya", "description": "A lion.", "reverse": "A lion",
        "shows_themes": ["Animals", "Wildlife "], "shows_excluded": ["space travel"]}


def test_only_a_search_by_theme_asks_for_the_claims_and_only_the_asked_themes_are_kept():
    model = Answering([ITEM])
    [found] = LlmBrain(model).identify("banknote", SearchCriteria(), {
        "mode": "thematic_search", "themes": ["animals"], "excluded_themes": ["birds"]})
    assert type(found) is Identification and found.claimed_themes == ["animals"] and found.source == "model"
    LlmBrain(model).identify("banknote", SearchCriteria())
    thematic, plain = (json.dumps(s) for s in model.schemas)
    assert "shows_themes" in thematic and "shows_themes" not in plain and "claimed_themes" not in thematic + plain
    item = compact_schema(ThematicIdentifications)["parameters"]["properties"]["items"]["items"]
    assert {"shows_themes", "shows_excluded"} <= set(item["required"])
    assert "claimed_themes" not in json.dumps(compact_schema(Identifications))


def test_the_claims_stay_in_the_state_and_out_of_the_answers():
    claim = guess("Lion", "animals")
    assert Identification(**claim.model_dump()).claimed_themes == ["animals"]
    ref = ResultRef(id="ai-1", number=1, kind="banknote", source="ai", identification=claim)
    assert "claimed_themes" not in evaluation.stated_identification(ref, None)
