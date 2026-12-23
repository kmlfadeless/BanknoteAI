"""A catalog record that contradicts what the customer said is never presented, linked or saved as their match
(app/services/presentation.select)."""
from app.agent.schemas import ResultRef
from tests.test_graph import OUR_50, texts

FACTS = {"place": "Demo Republic", "currency": "Demo Dollar"}


def results(chat) -> list[ResultRef]:
    return [ResultRef(**r) for r in chat.state()["results"]]


def found(chat) -> list[str]:
    return [i.item_id for e in chat.service.found("user-1") for i in e.items]


def test_check_in_catalog_never_links_a_record_that_contradicts_the_customer(chat):
    chat.brain.identifications = [OUR_50.model_copy(update={"year_from": None})]  # its number is a note of 2010
    chat.start()
    chat.say(intent="describe", criteria_update={**FACTS, "denomination": "50", "year_from": 1990, "year_to": 1990})
    [before] = results(chat)
    assert before.source == "ai"
    reply = chat.service.verify("user-1", chat.id, 1, chat.state()["published_revision"])
    [after] = results(chat)
    assert chat.state()["last_verify"]["code"] == "contradicted"
    assert after.id == before.id and after.ai_only and not after.numista_id and after.catalog_check == "not_found"
    assert "does **not** fit what you told me (years)" in texts(reply)[0]
    assert found(chat) == [before.id]


def test_the_customers_own_number_is_shown_for_what_it_is_and_saved_only_when_they_say_so(chat):
    chat.brain.identifications = [OUR_50.model_copy(update={"title": "20 Demo", "denomination": "20", "pick": None})]
    chat.start()
    reply = chat.say(intent="describe", criteria_update={**FACTS, "denomination": "20", "catalog_number": "P-D3"})
    [ref] = results(chat)
    assert ref.id == "demo-bn-50" and ref.verification == "contradicted" and ref.conflicts == ["face value"]
    picker = reply["messages"][-1]["picker"]
    assert picker["mine_buttons"] and picker["mine_label"] == "Save to Found"
    assert found(chat) == []
    chat.service.mark_mine("user-1", chat.id, 1, chat.state()["published_revision"])
    assert found(chat) == ["demo-bn-50"]
