"""The dialogue flow of the graph (docs/agent-graph.md), with a scripted analyzer instead of the LLM."""

import json

import pytest

from app.agent import render, replies
from app.agent.memory import ShortTermMemory
from app.agent.schemas import Identification, ResultRef
from app.agent.service import ChatStateError

DETAILED = {"place": "Demo Republic", "denomination": "20", "currency": "Demo Dollar", "year_from": 2003,
            "sides": [{"claimed_side": "obverse", "features": ["eagle"], "colors": ["red"]}]}
# -> 3 banknotes. Period "unknown": the customer already said they don't know (no period question).
LIST = {"place": "Demo Republic", "denomination": "Dollar", "currency": "Demo Dollar", "era": "unknown"}
# Texts that exist only in the (demo) catalog data: they must never be saved or reach the LLM.
CATALOG_ONLY = ["Demo eagle, red", "Portrait of the demo poet", "Demo castle, purple"]


def texts(reply):
    return [m["text"] for m in reply["messages"]]


def listed(chat):
    chat.start("banknote")
    reply = chat.say(intent="describe", criteria_update=LIST)
    assert chat.state()["phase"] == "results"
    return texts(reply)[0]


# --- Start: buttons, no LLM ---------------------------------------------------------------------------------------
def test_a_new_chat_greets_and_offers_the_buttons_before_any_input(chat):
    view = chat.service.view(chat.id)
    assert view["messages"] == [{"role": "assistant", "text": replies.WELCOME}] and view["phase"] == "choose_kind"


def test_buttons_set_kind_and_era_without_the_llm(chat):
    # Nothing is queued for the scripted analyzer: it would fail if it were called.
    assert texts(chat.choose("coin")) == [replies.ASK_ERA.format(kind="coin")]
    assert chat.state()["phase"] == "choose_era"
    assert texts(chat.era("historical")) == [replies.ASK_DESCRIPTION.format(kind="coin")]
    state = chat.state()
    assert (state["item_kind"], state["method"], state["phase"]) == ("coin", "description", "describe")
    assert state["criteria"]["era"] == "old" and state["objective"]["history"][0]["fields"] == ["period"]
    assert [m["text"] for m in chat.service.history(chat.id) if m["role"] == "user"] == ["Coin", "Historical"]


@pytest.mark.parametrize("period, era, status", [("modern", "current", None), ("unknown", "unknown", "unknown")])
def test_the_era_buttons_are_never_asked_again(chat, period, era, status):
    chat.start(era=period)
    state = chat.state()
    assert state["criteria"]["era"] == era and state["objective"]["statuses"].get("period") == status
    chat.say("a green note with a bridge", intent="describe",
             criteria_update={"sides": [{"features": ["bridge"], "colors": ["green"]}]})
    assert "period" not in [f for a in chat.state()["objective"]["history"][1:] for f in a["fields"]]


def test_the_description_may_be_typed_instead_of_clicking_an_era(chat):
    chat.choose()
    chat.say("Ukrainian 100 hryvnias 2014", intent="describe",
             criteria_update={"place": "Ukraine", "denomination": "100", "year_from": 2014, "year_to": 2014})
    assert chat.state()["phase"] != "choose_era" and chat.state()["criteria"]["countries"] == ["ua"]


def test_out_of_order_actions_are_refused(chat):
    with pytest.raises(ChatStateError):
        chat.service.send("user-1", chat.id, "a banknote please")
    with pytest.raises(ChatStateError):
        chat.choose("medal")
    chat.choose("banknote")
    with pytest.raises(ChatStateError):
        chat.choose("coin")
    with pytest.raises(ChatStateError):
        chat.service.choose_method("user-1", chat.id, "description")  # the start does not ask for the method
    chat.era("modern")
    with pytest.raises(ChatStateError):
        chat.era("modern")
    assert chat.state()["item_kind"] == "banknote"


# --- English only -------------------------------------------------------------------------------------------------
def test_other_scripts_are_answered_without_the_llm(chat):
    chat.start()
    reply = chat.service.send("user-1", chat.id, "Шукаю радянську банкноту")  # nothing queued: no LLM call
    assert texts(reply) == [replies.NOT_ENGLISH]


def test_other_latin_languages_are_recognised_by_the_analyzer(chat):
    chat.start()
    assert texts(chat.say("Ich suche einen Geldschein", intent="not_english")) == [replies.NOT_ENGLISH]
    assert chat.state()["phase"] == "choose_era"  # the open question stays open


def test_quoted_inscriptions_in_other_scripts_are_fine(chat):
    chat.start()
    chat.say('It says "СССР" on it, a red note with Lenin', intent="describe",
             criteria_update={"sides": [{"inscriptions": ["СССР"], "features": ["Lenin"], "colors": ["red"]}]})
    assert chat.state()["criteria"]["countries"] == ["soviet_union"]


# --- Countries: local first ---------------------------------------------------------------------------------------
def test_the_place_reading_is_resolved_by_the_local_finder(chat):
    # The analyzer keeps the place in the customer's words (with its uncertainty); countries come from local code.
    chat.start()
    chat.say("a Soviet or Russian note from 1961", intent="describe",
             criteria_update={"place": "Soviet or Russian", "year_from": 1961})
    criteria = chat.state()["criteria"]
    assert criteria["countries"] == ["soviet_union", "ru"] and criteria["place_text"] is None


def test_a_place_the_reading_left_out_is_still_found_in_the_customers_words(chat):
    chat.start()
    chat.say("a Soviet note from 1961", intent="describe", criteria_update={"year_from": 1961})
    assert chat.state()["criteria"]["countries"] == ["soviet_union"]


def test_the_llm_reading_is_used_when_the_finder_knows_nothing(chat):
    chat.start()
    chat.say("from that tiny island principality", intent="describe", criteria_update={"place": "Sealand"})
    assert chat.state()["criteria"]["countries"] == ["sealand"]
    chat.say("or maybe somewhere else", intent="describe", criteria_update={"place": "Demo Republic"})
    assert chat.state()["criteria"]["place_text"] == "Demo Republic"  # not a real country: kept as said


def test_related_countries_follow_new_years(chat):
    chat.start()
    chat.say("a Russian note", intent="describe")
    assert "russian_empire" in chat.state()["criteria"]["related_countries"]
    chat.say("from 1961", intent="describe", criteria_update={"year_from": 1961})
    assert chat.state()["criteria"]["related_countries"] == ["soviet_union"]


# --- Dialogue -----------------------------------------------------------------------------------------------------
def test_off_topic_gets_a_reminder_and_keeps_the_phase(chat):
    chat.start("coin")
    assert texts(chat.say("what's the weather?", intent="off_topic")) == [replies.OFF_TOPIC.format(target="coin")]
    assert chat.state()["phase"] == "choose_era"  # the open question stays open


def test_broad_description_gets_clarifying_questions_until_the_limit(chat):
    """One fixed question per round, the most informative open field first, never the same question twice (the
    policy chooses it: no LLM call)."""
    chat.start()
    asked = []
    for _ in range(3):
        reply = chat.say("something purple", intent="describe",
                         criteria_update={"era": "unknown", "sides": [{"colors": ["purple"]}]})
        asked.append(texts(reply)[0])
    assert asked == [replies.question_for(f, "identification", "banknote") for f in ("country", "denomination",
                                                                                     "theme")]
    # Out of rounds with only a colour: a text search for "purple" cannot identify one note, so it says so honestly
    # (no catalog request) instead of listing whatever the word returns.
    reply = chat.say("that's all I know", intent="describe")
    assert texts(reply)[0] == replies.INSUFFICIENT.format(kind="banknote")
    assert chat.state()["dialogue"]["decision"]["action"] == "insufficient" and not chat.state().get("searched_keys")


def test_an_exact_single_result_is_a_list_of_one_in_found(chat):
    chat.start()
    text = texts(chat.say("20 demo dollars with an eagle", intent="describe", criteria_update=DETAILED))[0]
    assert text.startswith(replies.RESULTS_INTRO_ONE.format(kind="banknote")) and "Printed" not in text
    assert "Source: Numista · N#D2" in text and chat.state()["phase"] == "results"
    [entry] = chat.store.list_for_user("user-1")
    assert not entry.exact and entry.items[0].numista_id == "N#D2"  # in Found; not yet marked as theirs


def test_saying_which_ones_are_theirs_narrows_found(chat):
    assert listed(chat).count("Source: Numista · N#D") == 3
    reply = texts(chat.say("1 and 3 are mine", intent="select", selected_numbers=[1, 3]))[0]
    names = "number 1 (Numista · N#D1), number 3 (Numista · N#D3)"
    assert reply == replies.MINE_SAVED.format(names=names, kind="banknote") and chat.state()["phase"] == "results"
    [entry] = chat.store.list_for_user("user-1")
    assert numistas(entry.items) == ["N#D1", "N#D3"]


def test_models_see_list_numbers_and_our_names_while_the_customer_sees_the_n_and_its_source(chat):
    listed(chat)
    reply = texts(chat.say("1 and 3 are mine", intent="select", selected_numbers=[1, 3]))[0]
    chat.say("which is older?", intent="question", refers_to_all=True)
    history = "\n".join(m["text"] for m in chat.service.history(chat.id))
    assert "Numista · N#D1" in reply and history.count("Source: Numista · N#D") == 3
    analyzer = json.dumps(chat.brain.seen)  # the analyzer's history and item list
    qa = json.dumps([str(m.content) for m in chat.qa.payloads[-1]["messages"]])
    context = chat.qa.contexts[-1]
    assert "N#" not in analyzer and "N#" not in qa and "N#" not in json.dumps(context.index())
    assert "N#" not in json.dumps(context.facts) and context.index()[1]["catalog_record"] is True
    assert "1 and 3 are mine" in qa and "number 1" in qa  # the customer's words and our list numbers stay


def test_a_record_link_and_n_reach_the_customer_but_never_a_model():
    ref = ResultRef(id="numista-987654", number=1, kind="banknote", numista_id="N#987654",
                    url="https://en.numista.com/catalogue/note987654.html", catalog_item="numista-987654")
    message = render.results_message([ref], "banknote", intro="Here it is.")
    shown = render.for_customer(message, ShortTermMemory(ttl_seconds=60), "c")  # the record has expired
    model = str(render.for_model(message).content)
    assert "N#987654" in shown and "numista.com" in shown
    assert "987654" not in model and "numista.com" not in model and model.startswith("Here it is.\n1. ")
    assert render.for_model(message).additional_kwargs == {}  # no view data either


def test_invalid_number_asks_again(chat):
    listed(chat)
    assert texts(chat.say("number 7", intent="select", selected_numbers=[7])) == [
        replies.WHICH_IS_YOURS.format(numbers="1, 2, 3")]


def test_a_question_about_a_listed_item_is_answered_without_marking_it(chat):
    listed(chat)
    assert texts(chat.say("tell me more about number 3", intent="question", selected_numbers=[3])) == ["qa answer"]
    context = chat.qa.contexts[-1]
    assert context.focus_numbers == (3,) and context.numbers == (1, 2, 3) and context.selected_numbers == ()
    [entry] = chat.store.list_for_user("user-1")
    assert len(entry.items) == 3 and not entry.exact  # Found unchanged


def test_question_naming_one_of_several_or_about_all_is_answered_directly(chat):
    listed(chat)
    chat.say(intent="select", selected_numbers=[1, 3])
    assert texts(chat.say("how many of the 50?", intent="question", selected_numbers=[3])) == ["qa answer"]
    assert chat.qa.contexts[-1].focus_numbers == (3,)
    assert texts(chat.say("which is older?", intent="question", refers_to_all=True)) == ["qa answer"]
    assert chat.qa.contexts[-1].focus_numbers == ()


def test_not_the_only_result_says_how_to_search_again_and_leaves_it_out_of_the_next_search(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=DETAILED)  # one result: 20 Demo Dollars
    reply = chat.say("no, that's not it", intent="reject")
    assert texts(reply)[0].startswith(replies.NOT_MINE) and chat.brain.clarifications == 0  # as the button
    reply = chat.say("it was purple", intent="describe", criteria_update={"sides": [{"colors": ["purple"]}]})
    # The purple 50 is not the 20 of 2003 they described: said so, not listed as a match.
    assert "does not fit what you told me (face value, years)" in texts(reply)[0]
    assert "demo-bn-20" not in {c["id"] for c in chat.state()["considered"]}
    assert chat.state()["rejected_item_ids"] == ["demo-bn-20"]


def test_none_of_the_list_with_details_searches_again_with_them(chat):
    listed(chat)
    reply = chat.say("none of these, it was red with an eagle", intent="reject",
                     criteria_update={"sides": [{"features": ["eagle"], "colors": ["red"]}]})
    assert "20 Demo Dollars" in texts(reply)[0] and chat.state()["rejected_item_ids"] == []


def test_rejecting_named_items_of_the_list_leaves_them_out(chat):
    listed(chat)
    chat.say("not 1 and not 2", intent="reject", selected_numbers=[1, 2], criteria_update={"other": ["Dollar"]})
    assert chat.state()["rejected_item_ids"] == ["demo-bn-10", "demo-bn-20"]
    assert [r["id"] for r in chat.state()["results"]] == ["demo-bn-50"]


def test_more_details_after_the_card_search_again(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=DETAILED)
    reply = chat.say("actually it was 50 and purple", intent="describe",
                     criteria_update={"denomination": "50", "year_from": 2010, "sides": [{"colors": ["purple"]}]})
    assert "50 Demo Dollars" in texts(reply)[0] and [r["id"] for r in chat.state()["results"]] == ["demo-bn-50"]


def test_new_search_and_finish(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=DETAILED)
    assert texts(chat.say("now a coin", intent="new_search")) == [replies.NEW_CHAT.format(kind="banknote")]
    assert texts(chat.say("thanks", intent="finish")) == [replies.FINISH]


def test_defects_get_a_notice_and_the_search_goes_on(chat):
    chat.start()
    reply = chat.say("a 20 demo dollar misprint", intent="describe", criteria_update=DETAILED, mentions_defect=True)
    assert texts(reply)[0] == replies.DEFECT_NOTICE and "20 Demo Dollars" in texts(reply)[1]


def test_nothing_found(chat):
    chat.start("coin")
    reply = chat.say(intent="describe", criteria_update={"place": "Atlantis", "denomination": "7", "currency": "Shell",
                                                          "era": "unknown"})
    assert texts(reply) == [replies.NO_RESULTS.format(kind="coin")] and chat.state()["phase"] == "describe"


def test_catalog_failure_gets_a_message_and_the_search_can_be_repeated(chat, monkeypatch):
    from app.agent.catalog import CatalogError, DemoCatalog

    def broken(*args, **kwargs):
        raise CatalogError("quota reached")

    chat.start()
    monkeypatch.setattr(DemoCatalog, "search", broken)
    assert texts(chat.say(intent="describe", criteria_update=DETAILED)) == [replies.SEARCH_FAILED]
    assert chat.state()["phase"] == "describe"
    monkeypatch.undo()
    assert "20 Demo Dollars" in texts(chat.say("again", intent="describe"))[0]


def test_color_on_both_sides_does_not_hide_a_wrongly_named_side(chat):
    criteria = {**DETAILED, "sides": [{"claimed_side": "reverse", "features": ["eagle"], "colors": ["red"]}]}
    chat.start()
    assert "on the other side" in texts(chat.say(intent="describe", criteria_update=criteria))[0]


# --- LLM identification and local comparison ----------------------------------------------------------------------
OUR_50 = Identification(
    title="50 Demo Dollars 2010 (our AI)", country="Demo Republic", denomination="50", currency="Demo Dollar",
    year_from=2010, pick="P-D3", description="A purple polymer note.", obverse="castle")


def test_a_candidate_is_confirmed_by_the_one_country_lookup_and_shown_directly(chat):
    chat.brain.identifications = [OUR_50]
    chat.start()
    text = texts(chat.say(intent="describe", criteria_update=LIST))[0]
    assert "**50 Demo Dollars (Demo Republic)**" in text and chat.state()["phase"] == "results"
    [ref] = chat.state()["results"]
    assert ref["found_by"] == "country and years" and ref["confidence"] in ("strong", "tentative")
    assert "reasons" not in ref and "score" not in ref  # catalog-derived evidence stays in short-term memory
    [query] = [q for q in chat.state()["last_search"]["queries"] if "hits" in q]
    assert "number" not in query  # one request: the country's items of the candidate's years, matched locally
    [entry] = chat.store.list_for_user("user-1")
    assert entry.items[0].title == "50 Demo Dollars 2010 (our AI)" and entry.items[0].numista_id == "N#D3"


def test_a_wrong_number_costs_no_request_when_the_country_lookup_confirms_the_candidate(chat):
    # The LLM means the 20 dollars but gives the 50's number: the country lookup finds the 20 by value and years.
    chat.brain.identifications = [OUR_50.model_copy(update={"title": "20 Demo Dollars (our AI)", "denomination": "20",
                                                            "year_from": 2003})]
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    [ref] = chat.state()["results"]
    assert ref["id"] == "demo-bn-20" and ref["found_by"] == "country and years"
    assert [q.get("number") for q in chat.state()["last_search"]["queries"] if "hits" in q] == [None]


def test_a_candidate_the_country_lookup_misses_is_offered_as_one_more_search_by_its_number(chat):
    # The LLM's years are wrong (1990): the country's items of those years do not include it. No automatic second
    # request: the customer is offered one more search, which looks it up by its Pick number.
    chat.brain.identifications = [OUR_50.model_copy(update={"year_from": 1990, "year_to": 1990})]
    chat.start()
    reply = chat.say(intent="describe", criteria_update=LIST)
    assert replies.MORE_SEARCH_OFFER in texts(reply)[0] and reply["more_search"]
    assert [q.get("number") for q in chat.state()["last_search"]["queries"] if "hits" in q] == [None]
    more = chat.service.more_search("user-1", chat.id)
    [ref] = chat.state()["results"]
    assert ref["id"] == "demo-bn-50" and ref["found_by"] == "catalogue number"
    assert [q.get("number") for q in chat.state()["last_search"]["queries"] if "hits" in q] == ["3"]  # normalized
    assert more["messages"][-1]["picker"]["items"][0]["numista_id"] == "N#D3"


def test_candidates_of_one_country_share_one_lookup_and_keep_the_llm_order(chat):
    ours = [OUR_50.model_copy(update={"title": f"{v} Demo Dollars (our AI)", "denomination": v, "pick": None,
                                      "year_from": None}) for v in ("20", "10")]
    chat.brain.identifications = ours
    listed(chat)
    assert len([q for q in chat.state()["last_search"]["queries"] if "hits" in q]) == 1  # one request for both
    results = chat.state()["results"]
    assert [r["id"] for r in results] == ["demo-bn-20", "demo-bn-10"]  # the LLM's most likely first
    [entry] = chat.store.list_for_user("user-1")
    assert [i.title for i in entry.items] == ["20 Demo Dollars (our AI)", "10 Demo Dollars (our AI)"]


def test_the_description_search_is_the_last_resort(chat):
    listed(chat)  # the LLM names nothing
    assert {r["found_by"] for r in chat.state()["results"]} == {"description"}


# --- Numista's terms ----------------------------------------------------------------------------------------------
def test_catalog_data_is_never_saved_and_never_sent_to_the_llm(chat):
    listed(chat)
    chat.say(intent="select", selected_numbers=[2, 3])
    chat.say("which one is older?", intent="question", refers_to_all=True)
    details = [chat.service.details(chat.id, n) for n in (1, 2, 3)]  # "More details" opened
    state = chat.state()
    saved = json.dumps({k: v for k, v in state.items() if k != "messages"}, ensure_ascii=False)
    saved += json.dumps([[str(m.content), m.additional_kwargs] for m in state["messages"]], ensure_ascii=False)
    shown = json.dumps([chat.service.history(chat.id), details], ensure_ascii=False)
    to_llm = json.dumps(chat.brain.seen, ensure_ascii=False) + str(chat.qa.contexts)
    to_llm += json.dumps([str(m.content) for p in chat.qa.payloads for m in p["messages"]], ensure_ascii=False)
    for text in CATALOG_ONLY:
        assert text in shown  # the customer sees it ...
        assert text not in saved and text not in to_llm  # ... but it is neither saved nor sent to the LLM
    found = json.dumps([e.model_dump(mode="json") for e in chat.store.list_for_user("user-1")])
    assert not any(text in found for text in CATALOG_ONLY) and "Demo Dollars (Demo Republic)" not in found


def test_after_the_short_term_memory_expires_only_our_data_is_shown(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=DETAILED)
    chat.clock.now += 3601  # an hour without activity
    card = chat.service.history(chat.id)[-1]["text"]
    assert "Demo eagle" not in card and "Source: Numista · N#D2" in card and replies.EXPIRED in card


def test_after_expiry_the_list_shows_our_llm_name_and_details_are_fetched_again(chat):
    chat.brain.identifications = [Identification(
        title="20 Demo Dollars 2003 (our AI)", country="Demo Republic", denomination="20", currency="Demo Dollar",
        year_from=2003, pick="P-D2", description="A red note with an eagle (our AI).", obverse="eagle")]
    chat.start()
    chat.say(intent="describe", criteria_update=DETAILED)
    chat.clock.now += 3601
    text = chat.service.history(chat.id)[-1]["text"]
    assert "Source: Numista · N#D2" in text and "20 Demo Dollars 2003 (our AI)" in text and "Printed" not in text
    details = chat.service.details(chat.id, 1)  # opened after the hour: asked from the catalog again
    assert "Obverse" in dict(details["more"]) and not details["expired"]
    chat.catalog.get = lambda item_id: None  # the catalog has nothing: our LLM's description
    chat.clock.now += 3601
    details = chat.service.details(chat.id, 1)
    assert details["about"] == "A red note with an eagle (our AI)." and details["expired"]


# --- Results: all kept, Found shows the visible ones --------------------------------------------------------------
def numistas(rows):
    return [r.numista_id for r in rows]


def test_a_list_without_a_choice_is_visible_in_found(chat):
    listed(chat)
    rows = chat.store.of_chat(chat.id)
    assert len(rows) == 3 and all(r.visible and not r.chosen for r in rows)
    [entry] = chat.store.list_for_user("user-1")
    assert len(entry.items) == 3 and not entry.exact


def test_choosing_keeps_all_results_but_only_the_chosen_are_visible(chat):
    listed(chat)
    chat.say("number 2", intent="select", selected_numbers=[2])
    rows = chat.store.of_chat(chat.id)
    assert len(rows) == 3  # nothing is deleted
    chosen = [r for r in rows if r.visible]
    assert len(chosen) == 1 and chosen[0].chosen and chosen[0].number == 2
    [entry] = chat.store.list_for_user("user-1")
    assert entry.exact and numistas(entry.items) == [chosen[0].numista_id]


def test_a_new_search_hides_the_earlier_broader_list(chat):
    listed(chat)
    chat.say("it had an eagle", intent="describe", criteria_update=DETAILED)  # narrower -> one card
    rows = chat.store.of_chat(chat.id)
    assert [r.search_no for r in rows] == [1, 1, 1, 2]
    assert [r.visible for r in rows] == [False, False, False, True] and not rows[-1].chosen
    [entry] = chat.store.list_for_user("user-1")
    assert numistas(entry.items) == ["N#D2"]
    # The chat still shows the earlier list.
    assert sum("Source: Numista · N#D" in m["text"] for m in chat.service.history(chat.id)) == 2


def test_rejected_results_are_hidden_from_found(chat):
    listed(chat)
    chat.say("number 1", intent="select", selected_numbers=[1])
    chat.say("that's not it", intent="reject")
    assert not any(r.visible for r in chat.store.of_chat(chat.id))
    assert chat.store.list_for_user("user-1") == []


def test_found_is_per_customer_and_newest_chat_first(chat):
    listed(chat)
    first = chat.id
    chat.id = chat.service.new_chat("user-1")
    chat.start()
    chat.say(intent="describe", criteria_update=DETAILED)
    assert [e.chat_id for e in chat.store.list_for_user("user-1")] == [chat.id, first]
    assert chat.store.list_for_user("user-2") == []


# --- Period: read locally, or asked with buttons --------------------------------------------------------------------
# The period is not a mandatory question: it is asked when it is the most useful open one (here the customer
# already said they don't know the value, what is shown or the colours).
NO_PERIOD = {"place": "Demo Republic", "currency": "Demo Dollar",
             "unknown_fields": ["denomination", "theme", "colors"]}


def test_a_specific_description_without_a_period_searches_without_asking(chat):
    chat.start()
    chat.say(intent="describe", criteria_update={"place": "Demo Republic", "denomination": "Dollar",
                                                 "currency": "Demo Dollar"})
    assert chat.state()["phase"] == "results" and not chat.state().get("period_asked")


def test_no_period_is_asked_once_with_buttons(chat):
    chat.start()
    reply = chat.say(intent="describe", criteria_update=NO_PERIOD)
    assert texts(reply) == [replies.ASK_PERIOD.format(kind="banknote")] and chat.state()["phase"] == "choose_period"
    assert chat.brain.identify_calls == 0  # nothing searched yet
    reply = chat.service.choose_period("user-1", chat.id, "unknown")  # no LLM reading for the click
    assert chat.state()["phase"] == "results" and chat.state()["criteria"]["era"] == "unknown"
    assert [m["text"] for m in chat.service.history(chat.id) if m["role"] == "user"][-1] == "Unknown"
    # More details later: not asked again.
    chat.say("it had a bridge", intent="describe", criteria_update={"sides": [{"features": ["bridge"]}]})
    assert chat.state()["phase"] != "choose_period"


def test_modern_searches_the_current_series(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=NO_PERIOD)
    chat.service.choose_period("user-1", chat.id, "modern")
    assert chat.state()["criteria"]["era"] == "current"
    # The demo notes are from 2001-2010: "current" (the last 25 years) still finds them.
    assert chat.state()["phase"] in ("results", "selected")


def test_old_asks_for_approximate_years(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=NO_PERIOD)
    assert texts(chat.service.choose_period("user-1", chat.id, "old")) == [replies.ASK_YEARS]
    assert chat.state()["phase"] == "describe"
    chat.say("early 2000s I think", intent="describe", criteria_update={"year_from": 2000, "year_to": 2003})
    criteria = chat.state()["criteria"]
    assert (criteria["year_from"], criteria["year_to"], criteria["approximate_years"]) == (2000, 2003, True)
    assert criteria["era"] is None  # the years replace "old"
    assert chat.state()["phase"] in ("results", "selected")


def test_old_then_dont_know_still_searches_old_items(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=NO_PERIOD)
    chat.service.choose_period("user-1", chat.id, "old")
    chat.say("I don't know the year", intent="describe")
    assert chat.state()["criteria"]["era"] == "old" and chat.state()["phase"] != "choose_period"


def test_years_typed_instead_of_a_click(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=NO_PERIOD)
    chat.say("around 2003", intent="describe", criteria_update={"year_from": 1998, "year_to": 2008})
    criteria = chat.state()["criteria"]
    assert (criteria["year_from"], criteria["year_to"]) == (1998, 2008) and chat.state()["phase"] != "choose_period"


def test_the_period_reading_is_validated_and_a_new_one_replaces_the_old(chat):
    # Reading "the 70s" is the analyzer's job; local code checks it (impossible years never searched).
    chat.start()
    chat.say("a demo dollar from the 70s", intent="describe",
             criteria_update={**NO_PERIOD, "year_from": 1979, "year_to": 1970})
    criteria = chat.state()["criteria"]
    assert (criteria["year_from"], criteria["year_to"]) == (1970, 1979)
    chat.say("no, from 3020", intent="correct", criteria_update={"year_from": 3020, "year_to": 3020})
    assert chat.state()["criteria"]["year_from"] == 1970  # an impossible year is dropped, never searched


def test_period_buttons_only_while_asked(chat):
    chat.start(era="unknown")
    with pytest.raises(ChatStateError):
        chat.service.choose_period("user-1", chat.id, "modern")
    chat.say(intent="describe", criteria_update=NO_PERIOD)
    with pytest.raises(ChatStateError):
        chat.service.choose_period("user-1", chat.id, "yesterday")


def test_details_are_fetched_only_for_the_card_that_is_opened(chat, monkeypatch):
    fetched = []
    real_get = chat.catalog.get
    monkeypatch.setattr(chat.catalog, "get", lambda item_id: fetched.append(item_id) or real_get(item_id))
    chat.brain.identifications = [OUR_50.model_copy(update={"title": f"{v} Demo Dollars (our AI)", "denomination": v,
                                                            "pick": None, "year_from": None}) for v in ("20", "10")]
    listed(chat)
    assert fetched == []  # the list: summaries from one lookup
    details = chat.service.details(chat.id, 1)  # "More details" opened: one request
    assert fetched == ["demo-bn-20"] and "Demo eagle, red" in json.dumps(details["more"])
    assert chat.service.details(chat.id, 1) == details and fetched == ["demo-bn-20"]  # kept in the memory


def test_candidates_outside_the_period_cost_no_request_and_a_confirmed_number_is_not_asked(chat):
    twice = OUR_50.model_copy(update={"title": "50 Demo Dollars again (our AI)"})
    too_old = OUR_50.model_copy(update={"title": "50 Demo Dollars 1950 (our AI)", "pick": "P-D9", "year_from": 1950,
                                    "year_to": 1950})
    chat.brain.identifications = [OUR_50, twice, too_old]
    chat.start()
    chat.say(intent="describe", criteria_update={**LIST, "era": None, "year_from": 2008, "year_to": 2012})
    queries = chat.state()["last_search"]["queries"]
    assert [q.get("number") for q in queries if "hits" in q] == [None]  # one country lookup confirmed both
    assert any(q.get("reason") == "outside the customer's period" for q in queries)


def test_candidates_with_and_without_a_working_number_share_one_country_lookup(chat):
    # The LLM's most likely candidate has a number that finds nothing; the country lookup confirms both.
    wrong = OUR_50.model_copy(update={"title": "10 Demo Dollars (our AI)", "denomination": "10", "pick": "P-D77",
                                      "year_from": 2001})
    chat.brain.identifications = [wrong, OUR_50]
    listed(chat)
    results = chat.state()["results"]
    assert [(r["id"], r["found_by"]) for r in results] == [("demo-bn-10", "country and years"),
                                                           ("demo-bn-50", "country and years")]
    assert len([q for q in chat.state()["last_search"]["queries"] if "hits" in q]) == 1


# --- Era and the result picker -------------------------------------------------------------------------------------
def test_modern_leaves_out_series_no_longer_issued_and_old_the_recent_ones():
    from app.agent.lookup import fits_period
    from app.agent.schemas import SearchCriteria

    still_issued = OUR_50.model_copy(update={"year_from": 1963, "year_to": None})
    ended_1957 = OUR_50.model_copy(update={"year_from": 1935, "year_to": 1957})
    from_2015 = OUR_50.model_copy(update={"year_from": 2015, "year_to": None})
    current, old = SearchCriteria(era="current"), SearchCriteria(era="old")
    assert fits_period(still_issued, current, 2026) and fits_period(from_2015, current, 2026)
    assert not fits_period(ended_1957, current, 2026)  # still legal tender, but not "still issued"
    assert fits_period(ended_1957, old, 2026) and fits_period(still_issued, old, 2026)
    assert not fits_period(from_2015, old, 2026)
    assert fits_period(ended_1957, SearchCriteria(era="unknown"), 2026)


def test_the_list_has_mine_buttons_and_marking_needs_no_llm(chat):
    chat.start()
    reply = chat.say(intent="describe", criteria_update=LIST)
    picker = reply["messages"][-1]["picker"]
    assert [i["number"] for i in picker["items"]] == [1, 2, 3] and "More details" in picker["intro"]
    assert picker["mine_buttons"] and all(i["numista_id"].startswith("N#") for i in picker["items"])
    calls = len(chat.brain.seen)
    reply = chat.service.mark_mine("user-1", chat.id, 2)  # no analysis queued: an LLM call would fail
    assert len(chat.brain.seen) == calls and chat.state()["phase"] == "results"
    assert chat.state()["selected_item_ids"] == ["demo-bn-20"] and texts(reply)[-1].startswith("Confirmed: number 2")
    assert reply["mine"] == [2] and chat.service.view(chat.id)["mine"] == [2]
    assert chat.chats.messages[chat.id][-2] == ("user", "Number 2 is my banknote")
    assert numistas(chat.store.list_for_user("user-1")[0].items) == ["N#D2"]
    chat.service.mark_mine("user-1", chat.id, 3)  # changed their mind
    assert numistas(chat.store.list_for_user("user-1")[0].items) == ["N#D3"]


def test_mine_and_details_only_for_an_item_of_the_open_list(chat):
    chat.start()
    with pytest.raises(ChatStateError):
        chat.service.mark_mine("user-1", chat.id, 1)  # no list yet
    with pytest.raises(ChatStateError):
        chat.service.details(chat.id, 1)
    chat.say(intent="describe", criteria_update=LIST)
    for bad in (0, 7, "1", True, None):
        with pytest.raises(ChatStateError):
            chat.service.mark_mine("user-1", chat.id, bad)
        with pytest.raises(ChatStateError):
            chat.service.details(chat.id, bad)


def test_the_picker_shows_numista_data_only_while_the_memory_has_it(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    chat.memory.put(chat.id, [chat.memory.get(chat.id, "demo-bn-20").model_copy(
        update={"image_urls": ["https://example.org/obverse.jpg"]})])
    [item] = [i for i in chat.service.view(chat.id)["messages"][-1]["picker"]["items"] if i["number"] == 2]
    assert item["images"] == ["https://example.org/obverse.jpg"]
    chat.clock.now += 4000  # the short-term memory expired
    picker = chat.service.view(chat.id)["messages"][-1]["picker"]
    assert all(i["images"] == [] for i in picker["items"]) and "only kept while the chat is active" in picker["footer"]


def test_llm_years_without_an_end_mean_still_issued():
    assert OUR_50.model_copy(update={"year_from": 1963}).years() == "since 1963"
    assert OUR_50.model_copy(update={"year_from": 1935, "year_to": 1957}).years() == "1935-1957"
    assert OUR_50.model_copy(update={"year_from": 1961, "year_to": 1961}).years() == "1961"
    assert OUR_50.model_copy(update={"year_from": None, "year_to": None}).years() is None


# --- "More details" ------------------------------------------------------------------------------------------------
def test_more_details_come_formatted_without_an_ai_label(chat):
    chat.start()
    reply = chat.say("20 demo dollars with an eagle", intent="describe", criteria_update=DETAILED)
    assert "AI-generated" not in reply["messages"][-1]["text"] and "card" not in reply["messages"][-1]
    details = chat.service.details(chat.id, 1)
    assert "Obverse" in dict(details["more"]) and details["figures"] is None  # figures asked only on a click
    assert not details["about"] and not details["expired"]


def test_not_this_one_about_a_single_result_leaves_it_out(chat):
    chat.start()
    chat.say("20 demo dollars with an eagle", intent="describe", criteria_update=DETAILED)
    chat.say("no, not this one", intent="reject")
    assert chat.state()["rejected_item_ids"] == ["demo-bn-20"] and chat.store.list_for_user("user-1") == []


def test_every_reply_carries_the_chat_title(chat):
    chat.start()
    reply = chat.say("Demo Republic dollars", intent="describe", criteria_update=LIST)
    assert reply["chat_title"] == "Demo Republic dollars"


def test_until_1996_browses_the_candidates_years_not_only_1996():
    # "Ukrainian Karbovanets, in use until 1996" must not search only the notes issued in 1996.
    from app.agent.lookup import _years, fits_period
    from app.agent.schemas import SearchCriteria

    until = SearchCriteria(year_to=1996)
    million = OUR_50.model_copy(update={"year_from": 1995, "year_to": 1996})
    half = OUR_50.model_copy(update={"year_from": 1994, "year_to": 1996})
    assert fits_period(million, until, 2026) and fits_period(half, until, 2026)
    assert not fits_period(OUR_50.model_copy(update={"year_from": 2004, "year_to": 2010}), until, 2026)
    assert _years(until, [million, half], 2026) == (1989, 1996)  # within the customer's period
    assert _years(SearchCriteria(), [million, half], 2026) == (1989, 2001)  # no period: the candidates' years
    assert _years(SearchCriteria(year_from=1961, year_to=1961), [OUR_50], 2026) == (1961, 1961)  # outside: theirs


def test_printing_figures_are_asked_only_on_a_click_and_once(chat):
    from app.agent.service import ChatStateError

    asked = []
    figures = chat.catalog.figures
    chat.catalog.figures = lambda item_id: asked.append(item_id) or figures(item_id)
    chat.start()
    chat.say("20 demo dollars with an eagle", intent="describe", criteria_update=DETAILED)
    assert asked == []  # the list does not ask for them
    first = chat.service.printing_figures(chat.id, 1)
    assert asked == ["demo-bn-20"] and first["figures"]
    assert chat.service.printing_figures(chat.id, 1) == first and asked == ["demo-bn-20"]  # kept in memory
    assert chat.service.details(chat.id, 1)["figures"] == first["figures"]
    saved = json.dumps({k: v for k, v in chat.state().items() if k != "messages"}, default=str)
    assert first["figures"] not in saved  # Numista data: never in the saved state
    with pytest.raises(ChatStateError):
        chat.service.printing_figures(chat.id, 7)


def test_every_catalog_call_of_a_turn_runs_inside_that_turns_budget(chat, monkeypatch):
    from app.agent.catalog import DemoCatalog
    # The metered transport refuses without a budget: the graph's nodes must see the one ChatService opened.
    from app.services import budget

    seen = []
    real = DemoCatalog.search
    monkeypatch.setattr(DemoCatalog, "search", lambda self, *a, **k: seen.append(budget.current()) or real(self, *a, **k))
    listed(chat)
    assert seen and all(b is not None and b.limits.catalog_search == 1 for b in seen)
    assert budget.current() is None  # closed after the turn


def test_a_reject_whose_always_answered_fields_are_empty_still_asks_for_more(chat):
    """The model now always answers place, denomination and sides ("" / [] when not stated)."""
    chat.start()
    chat.say(intent="describe", criteria_update=DETAILED)
    reply = chat.say("no, that's not it", intent="reject",
                     criteria_update={"place": "", "denomination": "", "sides": []})
    assert texts(reply)[0].startswith(replies.NOT_MINE)  # nothing new: the same answer as Not this one


# --- One result: saved as the answer, with "Confirm match" and "Not this one" ----------------------------------------
def test_one_result_is_saved_without_confirm_match_and_offers_not_this_one(chat):
    chat.start()
    reply = chat.say(intent="describe", criteria_update=DETAILED)  # one result: 20 Demo Dollars
    picker = reply["messages"][-1]["picker"]
    assert len(picker["items"]) == 1 and not picker["mine_buttons"] and picker["not_mine_button"]
    assert picker["not_mine_label"] == "Not this one" and "Confirm match" not in picker["footer"]
    assert replies.RESULTS_FOOTER_ONE in picker["footer"] and "whole list" not in texts(reply)[0]
    assert chat.service.found("user-1")  # saved to Found


def test_a_list_of_several_still_offers_this_is_mine(chat):
    chat.start()
    picker = chat.say(intent="describe", criteria_update=LIST)["messages"][-1]["picker"]
    assert picker["mine_buttons"] and not picker["not_mine_button"]


def test_this_is_not_mine_leaves_found_and_says_how_to_search_again_without_an_llm(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=DETAILED)
    assert numistas(chat.store.list_for_user("user-1")[0].items) == ["N#D2"]
    calls = len(chat.brain.seen)
    reply = chat.service.not_mine("user-1", chat.id, 1)  # no analysis queued: an LLM call would fail
    assert len(chat.brain.seen) == calls and chat.state()["phase"] == "results"
    assert texts(reply)[-1].startswith(replies.NOT_MINE) and "the value and the year" in texts(reply)[-1]
    assert chat.chats.messages[chat.id][-2] == ("user", "This is not my banknote")
    assert chat.store.list_for_user("user-1") == []  # not in Found any more
    assert chat.state()["rejected_item_ids"] == ["demo-bn-20"]  # and left out of later searches
    assert reply["not_mine"] == [1] and chat.service.view(chat.id)["not_mine"] == [1]
    reply = chat.say("it was purple", intent="describe", criteria_update={"sides": [{"colors": ["purple"]}]})
    assert "20 Demo Dollars" not in texts(reply)[0]


def test_this_is_not_mine_only_for_an_item_of_the_open_list(chat):
    chat.start()
    with pytest.raises(ChatStateError):
        chat.service.not_mine("user-1", chat.id, 1)  # no list yet
    chat.say(intent="describe", criteria_update=DETAILED)
    for bad in (0, 2, "1", True, None):
        with pytest.raises(ChatStateError):
            chat.service.not_mine("user-1", chat.id, bad)
