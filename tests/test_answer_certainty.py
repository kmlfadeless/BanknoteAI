"""Questions about a listed result: the answering model always gets how sure it is, with and without a tool call."""
import json

import pytest

from app.agent.schemas import Identification, ResultRef
from app.services.evaluation import certainty
from tests.test_ai_candidates import ELEPHANTS, elephant_note, fx, results, rupees  # noqa: F401 (fx: a fixture)


def ref(**fields):
    return ResultRef(**{"id": "n1", "number": 1, "kind": "banknote", "numista_id": "N#1"} | fields)


SUGGESTION = {"id": "ai-1", "source": "ai", "numista_id": "",
              "identification": Identification(title="0 Euro", country="Germany", description="")}


@pytest.mark.parametrize("fields, says", [
    (SUGGESTION | {"verification": "unverified"}, "unverified AI suggestion"),
    (SUGGESTION | {"verification": "unverified", "catalog_check": "not_found"}, "unverified AI suggestion"),
    (SUGGESTION | {"verification": "verified"}, "unverified AI suggestion"),  # no record: never more than that
    ({"verification": "contradicted"}, "contradicted"), ({"verification": "partially_verified"}, "partly checked"),
    ({"verification": "verified"}, "the exact issue and design are not confirmed"),
    ({"verification": ""}, "not checked against"), ({"verification": "unverified"}, "not checked against"),
])
def test_every_status_has_words_that_keep_its_uncertainty(fields, says):
    assert says in certainty(ref(**fields))


def test_a_question_about_a_suggestion_carries_that_no_record_confirms_it(fx):
    fx.start()
    fx.brain.identifications = [rupees(10), rupees(7)]
    fx.say("Indian banknotes with elephants", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", **ELEPHANTS})
    numbers = {r.source: r.number for r in results(fx)}
    fx.say("tell me about them", intent="question", refers_to_all=True)
    context = fx.qa.contexts[-1]
    index = json.loads(context.data())["items_by_number"]
    suggested, listed = str(numbers["ai"]), str(numbers["catalog"])
    assert index[suggested]["certainty"].startswith("unverified AI suggestion")
    assert index[suggested]["catalog_record"] is False and index[listed]["catalog_record"] is True
    assert "unverified AI suggestion" not in index[listed]["certainty"]
    assert context.facts[numbers["ai"]]["certainty"] == index[suggested]["certainty"]  # get_identification: the same


def test_a_comparison_says_how_sure_each_side_is():
    from app.tools.builtin import compare_identifications
    from app.tools.registry import ToolContext
    facts = {1: {"certainty": "partly checked"}, 2: {"certainty": "unverified AI suggestion"}}
    context = ToolContext(user_id="u", chat_id="c", phase="results", enabled=frozenset(), services={"facts": facts})
    found = compare_identifications.func([1, 2], config=context.config())
    assert found["certainty"] == {1: "partly checked", 2: "unverified AI suggestion"}
