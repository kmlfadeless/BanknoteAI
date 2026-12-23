"""State of one chat (one LangGraph thread) and the per-run context.

The state is saved (checkpointer: database, traces), so it holds no catalog (Numista) data: results are kept as
`ResultRef` (N#, list number, our scores, our LLM identification). The catalog data of an active chat is in the
short-term memory (app/agent/memory.py).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.agent.schemas import ItemKind, Method

# choose_kind -> choose_era -> describe (-> await_photos, choose_period) -> results -> selected. describe takes words,
# photos or both; await_photos asks for a photo (another side, a better one) and takes words too. choose_method: chats
# saved while the start asked the method first. Kind, era and period are buttons (no LLM). More
# details after a result search again within the same chat; a DIFFERENT item needs a new chat.
Phase = Literal["choose_kind", "choose_era", "choose_method", "describe", "await_photos", "choose_period", "results",
                "selected"]
PeriodChoice = Literal["modern", "old", "unknown"]


class SearchState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    phase: Phase
    item_kind: ItemKind | None  # set by a button
    method: Method | None  # photo: a photo was read for this search
    criteria: dict  # SearchCriteria: everything the customer said about the item, over all messages
    period_asked: bool  # the Modern / Old / I don't know question was asked (once per chat)
    period_choice: PeriodChoice | None  # a click on one of those buttons (input of that run only)
    method_choice: Method | None  # a click on "By photo" / "By description" (input of that run only)
    photo_offered: bool  # nothing sent yet: the app offers its "By photo" button (the website always takes photos)
    photo_readings: list[dict] | None  # PhotoReading per photo (our model's words; input of that run only)
    photo_text: bool | None  # the customer also wrote something with the photos (input of that run only)
    photo_failures: list[str] | None  # the last photos' failed readings: timeout / provider_error / invalid_output / no_answer
    photo_hypotheses: list[dict] | None  # Identification per item on the photos, used by identify_item once
    # Open question: photo and words contradict each other. {"readings", "said" (CriteriaUpdate), "text", "mode", "correct",
    # "fields"}: our model's reading and the customer's words, applied when they have said which is right.
    photo_conflict: dict | None
    photo_left_out: bool | None  # the last photos show another item than the customer describes: not used to compare
    mine_number: int | None  # the "This is mine" button under a listed item (input of that run only)
    not_mine_number: int | None  # "This is not mine" under the only item of a list (input of that run only)
    wants: dict  # ticked at the start: {"history": bool, "buy": bool}: the customer's goals, told to the agents
    goal_request: dict | None  # History / Where to buy pressed under a result: {"goal", "number"} (that run only)
    history: dict  # result id -> {"intro", "detail"}: our model's history texts (no catalog data), kept with the chat
    shop: dict  # result id -> {"provider", "country", "outcome", "offers"}: shop pages found (web content, shown only)
    shop_searched: list  # offers.query_key hashes (provider, country, query) of shop searches made (never repeated)
    goals: dict | None  # the goals agent's last run: outcome, model calls, steps (our own codes)
    goal_event: str | None  # "confirmed": the goals agent runs for a result the customer confirmed (that run only)
    review: dict | None  # the review step after an unclear search: its decision and model calls (developer log)
    follow_up_done: bool | None  # this message's search was reviewed (or followed up): never twice per message
    held_hits: list[dict] | None  # results kept while the review step's question is open (ranked with the answer)
    held_identifications: list[dict] | None  # our hypotheses those results were linked to (restored with them)
    clarification: dict | None  # what the answer to that question added or replaced (field names: developer log)
    review_asked: list[str]  # the review step's questions so far (never asked twice)
    show_held: bool | None  # the skip button while a question is open (input of that run only)
    review_next: str | None  # what the review step chose to do next in this run: search | ask (cleared when done)
    verify_number: int | None  # the "Check in catalog" button under an AI suggestion (input of that run only)
    last_verify: dict  # the last such check: plan, reused or not, requests, outcome code (developer log)
    overview: bool  # the list on screen is a currency overview (all values, not limited to MAX_RESULTS_SHOWN)
    clarification_rounds: int
    identifications: list[dict]  # Identification: the LLM's own idea of the item, from the last search
    catalog_hits: list[dict]  # the last lookup: item id, how it was found, which identification (data: memory)
    last_search: dict  # how the last search ran: places used, our queries and hit counts (developer log)
    results: list[dict]  # the list on screen: ResultRef, in the order shown (number = position + 1)
    # {"results", "overview"} of the search in progress: ranked, named and ordered here, and moved to `results` only when
    # the list is shown. A search that asks a question first (or fails) leaves the list on screen as it is.
    draft: dict | None
    results_saved: bool  # the current results are in the results store (app/agent/results.py)
    selected_item_ids: list[str]  # marked "This is mine" (Found keeps only these)
    rejected_item_ids: list[str]  # "that's not it": left out of later searches in this chat
    rejected_under: dict  # item id -> the facts it was rejected under (a later correction may show it again)
    pending_question: str | None  # asked while it was unclear which chosen item it is about
    analysis: dict | None  # InputAnalysis of the current message (only used within one turn)
    search_failed: bool  # the catalog could not be reached in this turn
    picture_search: dict  # the Commons queries of the last list, files found, picture checks (developer log)
    naming: dict  # how the shown items got our own names (developer log)
    ranking: dict  # the ranking step: tools used, the order and reasons (developer log; no catalog data)
    overview_plan: dict | None  # a currency overview: our LLM's CurrencyOverview, country codes and years
    search_plans: list[dict]  # lookup.Plan: every single-request lookup planned for the current criteria (ours)
    plans_done: list[int]  # plans executed for these criteria; the others are offered as "one more search"
    more_search: bool | None  # the "one more search" button (input of that run only)
    search_outcome: str  # strong | tentative | ambiguous | weak | empty (coarse, from the local ranking)
    search_error: str | None  # our own message for a catalog that could not be used in this turn
    result_revision: int  # increases with every new result list (draft)
    published_revision: int  # the list the customer sees: card actions must name it
    pictures_revision: int  # the list whose Commons pictures were searched (lazy enrichment: once per list)
    # The persistent search objective (app/domain/objective.py): mode, constraint statuses, themes, questions asked.
    objective: dict
    dialogue: dict  # this turn: what the message changed and the decision taken (developer log)
    search_decision: dict | None  # who chose the search step's outcome and why (developer log)
    agent_question: dict | None  # the search step decided to ask this (field, question)
    # Records of the last lookup ranked but not shown: ids (data: short-term memory), and "ref" (a ResultRef) for one that
    # fits the description but had no room in the list.
    considered: list[dict]
    presentation: dict  # how many were presented / considered, shared hypotheses (developer log)
    searched_keys: list[list]  # catalog requests already made in this chat (never pay twice for the same one)
    searched_pages: dict  # request key -> the ids it returned (data: short-term memory; ranked again, not re-requested)


# What a function that only reads the state takes: the state of a node (`SearchState`), or the plain dict the
# checkpointer returns or a step has added to.
ReadState = Mapping[str, Any]


# "Input of that run only": every run starts without them. A node clears its own, but a run that failed on the way
# never got there, and the next message must not press an old button again.
RUN_INPUTS = ("period_choice", "method_choice", "photo_readings", "photo_text", "mine_number", "not_mine_number",
              "goal_request", "goal_event", "show_held", "review_next", "verify_number", "more_search")


@dataclass(frozen=True)
class ChatContext:
    """Passed with every run (`graph.invoke(..., context=...)`); not part of the saved state."""

    user_id: str
    chat_id: str
    # The customer's tool switches (app/tools/settings.py), from the server; None: the defaults (tests, old runs).
    tools: frozenset[str] | None = None


# Tuning of the dialogue.
MIN_SPECIFICITY_TO_SEARCH = 4  # SearchCriteria.specificity() needed before searching
MAX_CLARIFICATION_ROUNDS = 3  # after that, search with what we have
MAX_RESULTS_SHOWN = 8  # more results than this: ask for more details first (if rounds are left)
