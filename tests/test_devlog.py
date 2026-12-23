"""The developer log ("Load logs"): every step of a chat, our own data only, for developers only."""

import json

import pytest

from app import create_app
from app.agent import devlog
from config import Config
from tests.test_graph import CATALOG_ONLY, DETAILED, LIST


def chat_with_a_search(chat):
    chat.start()
    chat.say("demo republic dollars", intent="describe", criteria_update=LIST)
    chat.say("number 2", intent="select", selected_numbers=[2])
    chat.say("it had an eagle", intent="describe", criteria_update=DETAILED)
    return chat.service.developer_log(chat.id)


def test_the_log_shows_every_turn_and_the_steps_that_ran(chat):
    log = chat_with_a_search(chat)
    assert log["format"] == devlog.FORMAT and log["chat"]["kind"] == "banknote"
    assert [t["customer"] for t in log["turns"]] == ["(new chat)", "Banknote", "demo republic dollars",
                                                     "number 2", "it had an eagle"]
    search = log["turns"][2]
    nodes = [s["node"] for s in search["steps"]]
    # After the Numista lookup: our names, the ranking step, then the Commons pictures (one after the other).
    assert nodes[:8] == ["analyze_input", "merge_criteria", "identify_item", "search_catalog", "compare_results",
                         "name_items", "rank_results", "find_pictures"] and nodes[-1] == "present_results"
    changes = {s["node"]: s.get("changes", {}) for s in search["steps"]}
    assert changes["analyze_input"]["analysis"]["intent"] == "describe"
    assert changes["merge_criteria"]["criteria"]["place_text"] == "Demo Republic"
    queries = changes["search_catalog"]["last_search"]["queries"]
    assert [q for q in queries if "hits" in q] == [{"catalog": "demo", "description search": True, "hits": 3}]
    assert queries[0]["plan"] == "description"
    ref = changes["compare_results"]["draft"]["results"][0]
    assert {"numista_id", "url", "found_by", "confidence"} <= set(ref) and "score" not in ref
    assert search["replies"][0].count("N#D") == 3
    # The results table with visibility, and the thresholds the run used.
    assert [(r["search_no"], r["visible"]) for r in log["results"]] == [(1, False)] * 3 + [(2, True)]
    assert log["settings"]["max_results_shown"] == 8


def test_the_log_holds_no_catalog_data(chat):
    chat_with_a_search(chat)
    shown = json.dumps(chat.service.details(chat.id, 1), ensure_ascii=False)  # "More details" on screen
    text = devlog.to_json(chat.service.developer_log(chat.id))
    assert any(t in shown for t in CATALOG_ONLY)
    assert not any(t in text for t in CATALOG_ONLY)


class DevConfig(Config):
    TESTING = True
    SECRET_KEY = "test"
    OPENROUTER_API_KEY = ""
    DEVELOPER_EMAILS = {"dev@example.org"}


@pytest.fixture
def client(chat):
    app = create_app(DevConfig)
    app.extensions["chat_service"] = chat.service
    return app.test_client()


def sign_in(client, email):
    with client.session_transaction() as s:
        s["user"] = {"id": "user-1", "name": "Dev", "email": email}


def test_developers_get_the_button_and_the_file(client, chat):
    chat_with_a_search(chat)
    sign_in(client, "Dev@Example.org")
    assert "Load logs" in client.get(f"/chat/{chat.id}").get_data(as_text=True)
    response = client.get(f"/chat/{chat.id}/log")
    assert response.status_code == 200 and "attachment" in response.headers["Content-Disposition"]
    assert response.json["chat"]["id"] == chat.id


def test_other_customers_get_neither(client, chat):
    sign_in(client, "someone@example.org")
    assert "Load logs" not in client.get(f"/chat/{chat.id}").get_data(as_text=True)
    assert client.get(f"/chat/{chat.id}/log").status_code == 404
