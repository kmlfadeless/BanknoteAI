"""What the live suites share about a chat's turns: how one starts, and how many catalog requests a message may cause.
No model, network or key is needed, so tests/test_live_harness.py checks it offline."""

LOOKUPS = ("search", "browse", "number")  # details are apart: one strong match may be preloaded


def open_chat(service, user: str, kind: str | None = None) -> str:
    """A chat of a signed-in user: only a sign-in makes an account, and without one no chat can be started."""
    service.sign_in({"id": user, "name": None, "email": None})
    chat_id = service.new_chat(user)
    if kind:
        service.choose_kind(user, chat_id, kind)  # a button: no model call
    return chat_id


def review_searched_again(state: dict) -> bool:
    """The review step itself decided on one more search for this message, and that search is the last one made. Every
    first search of a message clears the review and writes its own decision, so an earlier message's never counts."""
    return bool((state.get("review") or {}).get("outcome") == "search" and state.get("follow_up_done")
                and (state.get("search_decision") or {}).get("code") == "review_search_again")


def lookups_allowed(lookups: int, review_searched: bool) -> bool:
    """Zero or one automatic catalog request per message; a second one only by the review step's decision."""
    return lookups <= 1 or (lookups == 2 and review_searched)
