"""Glue between the web app and the graph: chats, their owners, buttons, messages, the history.

What the browser gets is rendered here (app/agent/render.py): catalog (Numista) data is added from the chat's
short-term memory at that moment only. It is never in the saved state, so it never reaches the database or traces.
"""

from __future__ import annotations

import atexit
import base64
import contextvars
import logging
import threading
import uuid
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from app.agent import devlog, evidence, goal_agent, prompts, render, vision
from app.agent.catalog import Catalog, CatalogError, DemoCatalog
from app.agent.chat_store import ChatStore, InMemoryChatStore, make_title
from app.agent.compare import LocalComparator
from app.agent.dependencies import Dependencies
from app.agent.graph import build_graph
from app.agent.llm import LlmBrain, create_chat_model
from app.agent.memory import ShortTermMemory
from app.agent.numista import NumistaCatalog
from app.agent.qa_agent import build_qa_agent
from app.agent.results import InMemoryResultsStore, ResultsStore
from app.agent.schemas import FoundEntry, ResultRef
from app.agent.state import RUN_INPUTS, ChatContext, ReadState
from app.agent.state_view import AFTER_RESULTS, BEFORE_RESULTS, photos_in_question, plans_left, shown
from app.agent.picture_check import PhotoCheck, PictureCheck
from app.agent.pictures import CommonsPictures
from app.integrations.open_sources import configured_sources
from app.agent.progress import Tracker
from app.tools.graph import make_graph_tools
from app.domain.images import MAX_IMAGES, DisabledImageAnalyzer, ImageAnalyzer
from app.services.enrichment import attach_pictures
from app.services import (app_tokens, budget, failures, models, offers, photos as photo_store, search_results,
                          timezones, usage)
from app.tools import build_registry
from app.tools.settings import InMemoryToolSettings, PostgresToolSettings, ToolSettings, ToolSettingsStore
from app.services.quota import (InMemoryModelAllowance, InMemoryQuota, ModelAllowance, PostgresModelAllowance, PostgresQuota, Quota,
                                QuotaPolicy, QuotaRefused, SHOP_LIMIT_MESSAGE, SHOP_PROVIDER)
from config import SETTINGS, Limits

MAX_MESSAGE_LENGTH = 2000
# Actions (each a graph run with its own budget of model calls) one customer may have running at once, over all
# chats and devices. The daily AI allowance is checked before an action and counted after it, so without this cap
# many parallel requests could each pass the check; with it, a customer can exceed the limit by at most this many
# turns' budgets. Two: a second tab or the phone next to the browser still works.
MAX_RUNNING_PER_USER = 2
BUSY_MESSAGE = "Your other answers are still being prepared. Please wait for them to finish, then try again."
ITEM_KINDS = ("banknote", "coin")
METHODS = ("description", "photo")
# The choices ticked at the start of a chat (both off by default), and how the customer's line names them.
WANTS = {"history": "its history", "buy": "where to buy it"}
log = logging.getLogger(__name__)
PERIODS = {"modern": "Modern", "historical": "Historical", "old": "Historical", "unknown": "Unknown"}


PAGE_SIZE = 20  # Found items and saved photos per page


def paging(total: int, page: int | None, per_page: int) -> tuple[int, int, int, int | None]:
    """(page, pages, offset, limit) of a list of `total` entries: a page beyond the last is the last one (after a
    deletion emptied it); page None: everything as one page (app versions without pagination)."""
    pages = max(1, -(-total // per_page))
    if page is None:
        return 1, 1, 0, None
    page = min(max(1, page), pages)
    return page, pages, (page - 1) * per_page, per_page


def chat_cursor(chat: dict) -> str:
    """Where the next page of the chat list starts: the last shown chat's activity time and id."""
    return f"{chat['updated_at'].isoformat()}|{chat['id']}"


def parse_cursor(text: str | None) -> tuple | None:
    if not text:
        return None
    at, sep, chat_id = text.rpartition("|")
    try:
        when = datetime.fromisoformat(at) if sep and chat_id else None
    except ValueError:
        when = None
    if when is None or when.tzinfo is None:
        raise ChatStateError("This list position is not valid. Please reload the page.")
    return when, chat_id


def display_title(title: str | None, kind: str | None) -> str:
    """The chat's name in the chat list and in Found: the customer's first description, else what it is about."""
    return title or (f"{kind.capitalize()}, not described yet" if kind else "New chat")


class ChatStateError(Exception):
    """The action does not fit the chat's phase (e.g. a text message before banknote or coin was chosen)."""


def plain_text(text: str) -> str:
    """Without what PostgreSQL cannot store (NUL, half of a surrogate pair): found only when the reply is saved, after the
    model was asked and paid."""
    return text.replace("\0", "").encode("utf-8", "ignore").decode("utf-8")


class SignedOut(ChatStateError):
    """The account behind the request does not exist any more."""


# The photo check's model call after the reply (lazy pictures): its config (the usage recorder), or False when the
# customer's daily AI limit is reached. None (in the graph): the call inherits the run's config.
_PHOTO_CHECK: contextvars.ContextVar[dict | bool | None] = contextvars.ContextVar("photo_check", default=None)


NO_CHAT = "This chat does not exist."
SIGN_IN_AGAIN = "Please sign in again."
NOT_LISTED = "That item is not in the list any more."


class ChatService:
    """The graph state of a chat lives in the checkpointer (thread id = chat id); the chat's owner, phase, criteria
    and messages also go to the chat store, and every result shown to the results store (with visibility: the Found list) (PostgreSQL, or memory without a
    database). The app still runs one gunicorn worker: the short-term memory of Numista data is per process."""

    def __init__(self, graph, store: ResultsStore, memory: ShortTermMemory, chats: ChatStore,
                 catalog: Catalog | None = None) -> None:
        self._graph = graph
        self._catalog = catalog  # only for the printing figures, asked from a card
        self._store = store
        self._memory = memory
        self._chats = chats
        self.settings: dict = {}  # model and catalog, for the developer log
        self._chat_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
        self._account_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
        self._running: dict[str, int] = {}  # actions in progress per customer (MAX_RUNNING_PER_USER)
        self._running_lock = threading.Lock()
        self.progress = Tracker()  # what a running request is doing: the waiting animation
        self.tool_settings: ToolSettings | None = None  # the deployment's tools (app/tools/settings.py)
        self.quota: Quota | None = None
        self.model_allowance: ModelAllowance | None = None  # AI model calls per customer and day (create_chat_service); None: no limit
        self.app_tokens: app_tokens.AppTokens = app_tokens.InMemoryAppTokens()  # sign-ins of the Android app (PostgreSQL with a database)
        self.sign_in_codes = app_tokens.SignInCodes()  # one-time codes from the browser to the app
        self.image_analyzer: ImageAnalyzer = DisabledImageAnalyzer()  # the vision analyzer when switched on
        self.models: models.ModelPool | None = None  # allowed models and role defaults
        self.deps: Dependencies | None = None  # the graph's dependencies (lazy picture enrichment)
        self.preferences = models.Preferences()  # the model choice, "Save my photos" and the timezone
        self.photos: photo_store.PhotoStore = photo_store.InMemoryPhotoStore()  # the customer's photos, only with "Save my photos" on
        self.usage: usage.UsageStore | usage.PostgresUsageStore = usage.UsageStore()  # usage per chat
        self.prices = usage.PriceTable("unset", {})
        self.recent_photos = vision.RecentPhotos()  # the reduced photos, in memory, for the picture check (1 hour)
        self.photo_checker: PhotoCheck | None = None  # our vision model vs open-licence pictures (None: no check)

    def remember_user(self, user_id: str, name: str | None, email: str | None) -> None:
        """At sign-in only: the account's row. Nothing else makes one, so a removed account does not come back from a
        browser that is still signed in."""
        self._chats.remember_user(user_id, name, email)

    def account_since(self, user_id: str) -> str | None:
        """When the account was made; None: there is no such account (any more)."""
        return self._chats.account_since(user_id)

    # Every way to sign in and the removal of the account take the account's lock, so a removal is either before a sign-in
    # (which then makes a new account, or fails for an old code) or after it (and ends its token and code too).
    def sign_in(self, user: dict, challenge: str | None = None) -> tuple[str | None, str | None]:
        """After Google on the website: the account's row, and (its `since`, for the session; the one-time code for the
        app's challenge, if there is one)."""
        with self._account_locks[user["id"]]:
            self.remember_user(user["id"], user.get("name"), user.get("email"))
            since = self.account_since(user["id"])
            return since, self.sign_in_codes.issue(user | {"since": since}, challenge) if challenge else None

    def sign_in_app(self, user: dict) -> str:
        """After Google in the app (one tap): the account's row, and an app token."""
        with self._account_locks[user["id"]]:
            self.remember_user(user["id"], user.get("name"), user.get("email"))
            return self.app_tokens.issue(user)

    def app_token_for_code(self, code: str, verifier: str) -> tuple[str, dict] | None:
        """(An app token, its user) for a one-time code; None: a bad or old code, or its account is gone. A code never
        makes an account: the sign-in it comes from did."""
        user = self.sign_in_codes.redeem(code, verifier)
        if user is None:
            return None
        with self._account_locks[user["id"]]:
            since = self.account_since(user["id"])
            if since is None or since != user["since"]:
                return None
            return self.app_tokens.issue(user), user

    def new_chat(self, user_id: str) -> str:
        """Creates the chat and runs the graph once without customer input: it greets and offers the buttons.
        A chat that has not started yet is opened instead, so "New chat" does not pile up empty chats."""
        with self._account_locks[user_id]:  # never while the account is being removed, nor after
            if self.account_since(user_id) is None:
                raise SignedOut(SIGN_IN_AGAIN)
            if unused := self._chats.unused(user_id):
                return unused
            chat_id = uuid.uuid4().hex
            self._chats.create(chat_id, user_id)
        self._run(user_id, chat_id, {"messages": []}, lambda phase: phase is None, "", metered=False)
        return chat_id

    def owns(self, user_id: str, chat_id: str) -> bool:
        return self._chats.owner(chat_id) == user_id

    def chats(self, user_id: str, limit: int | None = None, before: str | None = None) -> list[dict]:
        """The chat list: the customer's chats, last active first, with how many of their items are in Found.
        limit / before: one page of it (chats_page). Local data only: no catalog, model or web request."""
        found = self._store.found_counts(user_id)
        return [{"id": c["id"], "title": display_title(c["title"], c["item_kind"]), "updated_at": c["updated_at"],
                 "found_count": found.get(c["id"], 0)}
                for c in self._chats.chats_of(user_id, limit, parse_cursor(before))]

    def chats_page(self, user_id: str, limit: int, before: str | None = None) -> dict:
        """The next `limit` chats after the cursor `before` (from the previous page's "next"): {"chats", "next"};
        "next" is None after the last chat."""
        chats = self.chats(user_id, limit + 1, before)  # one more: is there a next page?
        page = chats[:limit]
        more = len(chats) > limit and page
        return {"chats": page, "next": chat_cursor(page[-1]) if more else None}

    def chat_title(self, user_id: str, chat_id: str) -> str | None:
        chat = self._chats.titles(user_id).get(chat_id)
        return display_title(chat["title"], chat["item_kind"]) if chat and not chat["deleted"] else None

    def latest_chat(self, user_id: str) -> str | None:
        chats = self._chats.chats_of(user_id)
        return chats[0]["id"] if chats else None

    def found_count(self, chat_id: str) -> int:
        """How many of the chat's items are in Found (asked before the chat is deleted)."""
        return sum(1 for r in self._store.of_chat(chat_id) if r.visible)

    def delete_chat(self, user_id: str, chat_id: str, keep_found: bool) -> None:
        """Deletes the chat: messages, graph state, results and the catalog data in short-term memory. With
        keep_found its items stay in Found (a stub of the chat keeps their name) until they are removed there."""
        with self._chat_locks[chat_id]:
            if not self.owns(user_id, chat_id):
                raise ChatStateError(NO_CHAT)
            self._erase_chat(chat_id, keep_found and self.found_count(chat_id) > 0)
        self._chat_locks.pop(chat_id, None)

    def _erase_chat(self, chat_id: str, keep: bool = False) -> None:
        self._store.delete_chat(chat_id, keep)
        self._chats.delete(chat_id, keep_stub=keep)
        self._graph.checkpointer.delete_thread(chat_id)
        self._memory.forget(chat_id)
        self.recent_photos.forget(chat_id)
        self.usage.forget(chat_id)
        self.photos.delete_chat(chat_id)  # also when its items stay in Found

    def clear_account(self, user_id: str) -> None:
        """"Clear all data in the account": every chat (also deleted ones kept for Found), the Found list, the
        saved photos, the usage records and the settings (back to the defaults). The account stays. The daily
        catalog request counter stays: it is a limit, not the customer's data."""
        for chat_id in list(self._chats.titles(user_id)):
            with self._chat_locks[chat_id]:
                self._erase_chat(chat_id)
            self._chat_locks.pop(chat_id, None)
        self.preferences.forget(user_id)
        if self.tool_settings is not None:
            self.tool_settings.store.forget(user_id)

    def remove_account(self, user_id: str) -> None:
        """"Remove my account": all of the above, then the account itself (name and email), and the app's
        sign-ins."""
        with self._account_locks[user_id]:
            self.app_tokens.revoke_user(user_id)  # first: no new action from the app meanwhile
            self.sign_in_codes.forget_user(user_id)
            self.clear_account(user_id)
            self._chats.forget_user(user_id)

    def remove_from_found(self, user_id: str, chat_id: str, numista_id: str | None = None,
                          item_id: str | None = None) -> None:
        """Removes an item (or the whole entry) from Found. The chat keeps it; the stub of a deleted chat goes
        once nothing of it is left in Found."""
        left = self._store.remove_from_found(user_id, chat_id, numista_id, item_id)
        chat = self._chats.titles(user_id).get(chat_id)
        if chat and chat["deleted"] and left == 0:
            self._store.delete_chat(chat_id, keep_found=False)
            self._chats.delete(chat_id, keep_stub=False)

    def history(self, chat_id: str) -> list[dict]:
        return self.view(chat_id)["messages"]

    def view(self, chat_id: str) -> dict:
        """What the chat page shows: the messages, and the phase (buttons in choose_kind / choose_method)."""
        state = self._state(chat_id)
        messages = [self._as_dict(chat_id, m, state) for m in state.get("messages", [])
                    if isinstance(m, (HumanMessage, AIMessage))]
        return {"messages": messages, "phase": state.get("phase"), "kind": state.get("item_kind"),
                "found_count": self.found_count(chat_id), "mine": _mine(state), "not_mine": _not_mine(state),
                "held": bool(state.get("held_hits")), "held_label": held_label(state),
                "wants": state.get("wants") or {}, "goals": _goals(state),
                "photo_offered": bool(state.get("photo_offered")), "photo_question": photos_in_question(state)}

    def choose_kind(self, user_id: str, chat_id: str, kind: str, wants: object = None) -> dict:
        """A click on "Banknote" or "Coin", with the choices ticked above them (both off by default): "Tell me about
        its history" (More details opens by itself on the first result) and "I want to buy one" (where to buy it is
        shown at once). Program logic: no LLM call."""
        if kind not in ITEM_KINDS:
            raise ChatStateError("Choose a banknote or a coin.")
        chosen = {k: bool(wants.get(k)) for k in WANTS} if isinstance(wants, dict) else dict.fromkeys(WANTS, False)
        also = [WANTS[k] for k in WANTS if chosen[k]]
        text = kind.capitalize() + (f" (also: {' and '.join(also)})" if also else "")
        return self._run(user_id, chat_id, {"messages": [HumanMessage(text)], "item_kind": kind, "wants": chosen},
                         lambda phase: phase == "choose_kind", "Banknote or coin was already chosen in this chat.")

    def item_history(self, user_id: str, chat_id: str, number: object, revision: object = None) -> dict:
        """**History** under a listed result: the customer's request goes to the goals agent, which decides how to
        answer it (app/agent/goal_agent.py). An existing story is not written again."""
        return self._goal(user_id, chat_id, "history", number, revision, "Tell me the history of number {n}")

    def where_to_buy(self, user_id: str, chat_id: str, number: object, revision: object = None) -> dict:
        """**Where to buy** under a listed result: the goals agent chooses the shop search (provider, detail) and
        reacts to its outcome; the server enforces the profile country and the daily shop limit."""
        return self._goal(user_id, chat_id, "buy", number, revision, "Where can I buy number {n}?")

    def _goal(self, user_id: str, chat_id: str, goal: str, number: object, revision: object, said: str) -> dict:
        number = _number(number)
        return self._run(user_id, chat_id, {"messages": [HumanMessage(said.format(n=number))],
                                            "goal_request": {"goal": goal, "number": number}},
                         lambda phase: phase in AFTER_RESULTS, "There is no list right now.",
                         check=lambda state: self._listed_item(state, number, revision))

    def country_of(self, user_id: str | None) -> str:
        """The customer's profile country (Settings; shared by the website and the app): where shop searches
        look. Germany for accounts that never chose one. Never inferred from the item, language or device."""
        chosen = self.preferences.get(user_id, offers.PREFERENCE) if user_id else None
        return chosen if offers.valid(chosen) else offers.DEFAULT

    def set_country(self, user_id: str, code: object) -> dict:
        if not offers.valid(code):
            raise ChatStateError("Choose a country from the list.")
        self.preferences.set(user_id, offers.PREFERENCE, code)
        return {"country": code}

    def photos_available(self, user_id: str | None) -> bool:
        """Identification by photo: the vision analyzer is there (always, in the app; tests may use the disabled
        one) and the "Identification by photo" tool is on."""
        tools = self.tools_on(user_id)
        return self.image_analyzer.available() and (tools is None or "analyze_photo" in tools)

    def choose_method(self, user_id: str, chat_id: str, method: str) -> dict:
        """The app's "By photo" (offered after the era, until the first description), or "By description" back from the
        upload step. The website has no such buttons: photos and words are sent together. No LLM call."""
        if method not in METHODS:
            raise ChatStateError("Choose how to identify the item.")
        if method == "photo" and not self.photos_available(user_id):
            raise ChatStateError("Identification by photo is not available.")

        def allowed(state: ReadState) -> bool:
            phase = state.get("phase")
            return phase == "choose_method" or (method == "photo" and phase == "describe"
                                                and bool(state.get("photo_offered"))) \
                or (method == "description" and phase == "await_photos")
        return self._run(user_id, chat_id, {"messages": [HumanMessage(f"By {method}")], "method_choice": method},
                         lambda phase: True, "The way to identify was already chosen.", allowed_state=allowed)

    def submit_photos(self, user_id: str, chat_id: str, photos: list[bytes], text: str = "") -> dict:
        """One or two photos, alone or with the customer's words (text): each photo is checked and shrunk in memory, read
        by ONE vision call (within the turn's photo_reads budget, counted in the usage), and the readings are searched
        like a description, together with the words (graph node read_photos). The bytes are never stored, logged or
        traced."""
        written = plain_text(text).strip()[:MAX_MESSAGE_LENGTH]
        if not self.photos_available(user_id):
            raise ChatStateError("Identification by photo is not available.")
        if not 1 <= len(photos) <= MAX_IMAGES:
            raise ChatStateError("Please send one or two photos.")

        def read(state: ReadState, turn: budget.TurnBudget, recorder) -> tuple[dict, str]:
            # Decoded only here: after the limit of parallel actions, inside the chat's lock, for a chat that takes
            # photos now and a customer with allowance left. A photo we do not take ends the action; nothing is charged.
            try:
                prepared = [vision.prepare(p) for p in photos]
            except vision.PhotoRejected as error:
                raise ChatStateError(str(error)) from None
            photos.clear()  # only the shrunk copies are needed during the calls
            kind = state.get("item_kind") or "banknote"
            saved = []
            if self.stores_photos(user_id):  # as sent to the model: shrunk, without EXIF or location
                for photo in prepared:
                    saved.append(photo_store.StoredPhoto(photo_store.new_id(), chat_id, user_id,
                                                         base64.b64decode(photo)))
            turn.charge("photo_reads", len(prepared))
            config = {"callbacks": [recorder], "metadata": {"langgraph_node": "read_photo", "thread_id": chat_id}}

            def one(photo: str) -> vision.PhotoReading:
                try:
                    return self.image_analyzer.read(photo, kind, config)
                except Exception as error:  # a failed call is an unread photo, never a failed chat; type only
                    log.warning("photo reading failed: %s", type(error).__name__)
                    failures.record(chat_id, "photo_read", error)  # the developer log's failures (type only)
                    return vision.PhotoReading(problem="it could not be analysed just now",
                                               failure=vision.failure_code(error))
            with ThreadPoolExecutor(max_workers=len(prepared)) as pool:  # each call in a copy of this run's context
                contexts = [contextvars.copy_context() for _ in prepared]  # copied here, not in the workers
                readings = list(pool.map(lambda pair: pair[0].run(one, pair[1]), zip(contexts, prepared)))
            # A copy, for the photo comparison of this search's results: added to the photos kept when these show the
            # other side of the item whose results are held (the review step asked for it), else instead of them.
            seen = [i.model_dump() for i in (vision.identification(g) for g in vision.groups(readings, kind)) if i]
            other_side = bool(state.get("held_hits")) and bool(seen) and evidence.continues(
                state.get("held_identifications"), seen)
            self.recent_photos.keep(chat_id, prepared, add=other_side)
            prepared.clear()
            for kept in saved:
                self.photos.save(kept)
            text = vision.summary(readings, kind)
            title = next((g[0].title for g in vision.groups(readings, kind) if g[0].title), None)
            message = HumanMessage(text, additional_kwargs={"photos": [p.id for p in saved]} if saved else {})
            # The words last, as a message of their own: they are the customer's, the other one is our reading.
            return {"messages": [message, *([HumanMessage(written)] if written else [])], "analysis": None,
                    "photo_readings": [r.model_dump() for r in readings], "photo_text": bool(written)}, \
                make_title(title or written or text)
        return self._run(user_id, chat_id, None, lambda phase: phase in BEFORE_RESULTS,
                         "Photos can be added while I am asking for the item, before a list is shown.", prepare=read)

    def choose_period(self, user_id: str, chat_id: str, period: str) -> dict:
        """A click on Modern / Historical / Unknown: at the start, or when the dialogue asks about the period.
        Program logic: no LLM call."""
        if period not in PERIODS:
            raise ChatStateError("Choose one of the options.")
        return self._run(user_id, chat_id, {"messages": [HumanMessage(PERIODS[period])], "period_choice": period},
                         lambda phase: phase in ("choose_period", "choose_era"),
                         "The chat is not asking about the period right now.")

    def mark_mine(self, user_id: str, chat_id: str, number: object, revision: object = None) -> dict:
        """"This is mine" under a listed item: Found keeps only that item. Program logic: no LLM call."""
        number = _number(number)
        kind = self._state(chat_id).get("item_kind") or "item"  # never changes once chosen
        return self._run(user_id, chat_id, {"messages": [HumanMessage(f"Number {number} is my {kind}")],
                                            "mine_number": number},
                         lambda phase: phase in AFTER_RESULTS, "There is no list to choose from right now.",
                         check=lambda state: self._listed_item(state, number, revision))

    def not_mine(self, user_id: str, chat_id: str, number: object, revision: object = None) -> dict:
        """"This is not mine" under the only item of a list: it leaves Found, and the reply says how to search
        again. Program logic: no LLM call."""
        number = _number(number)
        kind = self._state(chat_id).get("item_kind") or "item"
        return self._run(user_id, chat_id, {"messages": [HumanMessage(f"This is not my {kind}")],
                                            "not_mine_number": number},
                         lambda phase: phase in AFTER_RESULTS, "There is no list right now.",
                         check=lambda state: self._listed_item(state, number, revision))

    def model_of(self, user_id: str | None) -> str | None:
        """The customer's allowed model choice (None: the defaults)."""
        chosen = self.preferences.get(user_id, "model") if user_id else None
        return chosen if chosen and self.models and self.models.allowed(chosen) else None

    def model_view(self, user_id: str) -> dict:
        if self.models is None:
            return {"choices": [], "chosen": None, "default": None}
        return {"choices": [{"id": c.id, "label": c.label} for c in self.models.choices],
                "chosen": self.model_of(user_id) or self.models.default, "default": self.models.default}

    def stores_photos(self, user_id: str | None) -> bool:
        """The customer's "Save my photos" setting: off unless they switched it on."""
        return user_id is not None and self.preferences.get(user_id, photo_store.PREFERENCE) == "1"

    def set_store_photos(self, user_id: str, on: object) -> dict:
        if not isinstance(on, bool):
            raise ChatStateError("Save my photos must be on or off.")
        self.preferences.set(user_id, photo_store.PREFERENCE, "1" if on else "0")
        return {"store_photos": on}

    def timezone_of(self, user_id: str | None) -> str:
        """The customer's timezone for the times shown (Europe/Berlin unless they chose another)."""
        chosen = self.preferences.get(user_id, timezones.PREFERENCE) if user_id else None
        return chosen if timezones.valid(chosen) else timezones.DEFAULT

    def set_timezone(self, user_id: str, zone: object) -> dict:
        if not timezones.valid(zone):
            raise ChatStateError("Choose a timezone from the list.")
        self.preferences.set(user_id, timezones.PREFERENCE, zone)
        return {"timezone": zone}

    def photo(self, user_id: str, chat_id: str, photo_id: str, thumb: bool = False) -> bytes | None:
        """A saved photo, for its owner only, in the chat where it was sent; thumb: its small version."""
        jpeg = self.photos.get(user_id, chat_id, photo_id) if self.owns(user_id, chat_id) else None
        return photo_store.thumbnail(jpeg) if jpeg and thumb else jpeg

    def has_photos(self, user_id: str | None) -> bool:
        """At least one saved photo: the "My photos" page is in the menu."""
        return user_id is not None and bool(self.photos.of_user(user_id))

    def my_photos(self, user_id: str, offset: int = 0, limit: int | None = None) -> list[dict]:
        """The "My photos" page: each saved photo with its link, a small version's link (thumb_url) and the chat
        it was sent in, newest first; offset/limit: one page."""
        chats = self._chats.titles(user_id)
        found = []
        for photo in self.photos.of_user(user_id, offset, limit):
            chat = chats.get(photo["chat_id"]) or {}
            url = f"/api/chat/{photo['chat_id']}/photos/{photo['id']}"
            found.append({"id": photo["id"], "chat_id": photo["chat_id"], "created_at": photo["created_at"],
                          "url": url, "thumb_url": f"{url}?size=thumb",
                          "chat_title": display_title(chat.get("title"), chat.get("item_kind"))})
        return found

    def photos_page(self, user_id: str, page: int | None, per_page: int = PAGE_SIZE) -> dict:
        """One page of "My photos" (page from 1; beyond the last: the last). Without page: all of them."""
        total = self.photos.count_of_user(user_id)
        page, pages, offset, limit = paging(total, page, per_page)
        photos = self.my_photos(user_id, offset, limit)
        return {"photos": photos, "page": page, "pages": pages, "per_page": per_page, "total": total}

    def remove_photo(self, user_id: str, photo_id: object) -> dict:
        """Removes one saved photo (its owner only); the chat keeps what was read from it."""
        if not isinstance(photo_id, str) or not self.photos.delete(user_id, photo_id):
            raise ChatStateError("This photo does not exist.")
        return {"left": len(self.photos.of_user(user_id))}

    def choose_model(self, user_id: str, model_id: object) -> dict:
        if self.models is None or not isinstance(model_id, str) or not self.models.allowed(model_id):
            raise ChatStateError("That model is not one of the allowed choices.")
        self.preferences.set(user_id, "model", model_id)
        return self.model_view(user_id)

    def enrich_pictures(self, user_id: str, chat_id: str, revision: object) -> dict:
        """The Commons pictures of the published list, asked by the page after it shows the list (lazy enrichment).
        Once per list (a second call returns what was found), refused for an older list, bounded by its own budget
        (picture queries and downloads; never a catalog request)."""
        if self.deps is None:
            return {"items": {}}
        with self._chat_locks[chat_id]:
            if not self.owns(user_id, chat_id):
                raise ChatStateError(NO_CHAT)
            state = self._state(chat_id)
            self._check_revision(state, revision)
            published = state.get("published_revision", 0)
            if state.get("pictures_revision") != published and state.get("results"):
                limits = budget.BudgetLimits(catalog_search=0, catalog_metadata=0)
                enabled = self.tools_on(user_id) or self.deps.registry.enabled({}, {})
                turn = budget.TurnBudget(limits, user_id=user_id)
                recorder = usage.UsageRecorder(self.prices)
                checking = _PHOTO_CHECK.set({"callbacks": [recorder],
                                             "metadata": {"langgraph_node": "photo_check", "thread_id": chat_id}}
                                            if self._model_calls_allowed(user_id) else False)
                try:
                    with budget.opened(turn), models.selected(self.model_of(user_id)):
                        update = attach_pictures(self.deps, state, chat_id, enabled)
                finally:  # the photo check's model call and the picture searches, also when it failed
                    _PHOTO_CHECK.reset(checking)
                    if recorder.calls or turn.used.get("picture_queries"):
                        self._account(user_id, chat_id, recorder, turn, {"after_reply": True})
                node = "present_overview" if state.get("overview") else "present_results"
                self._graph.update_state(self._config(chat_id), update | {"pictures_revision": published},
                                         as_node=node)
                state = self._state(chat_id)
                refs = [ResultRef(**r) for r in state.get("results", [])]
                self._store.set_pictures(chat_id, {r.id: r.pictures for r in refs if r.pictures},
                                         {r.id: r.open_sources for r in refs if r.open_sources})
        items = {}
        for ref in shown(state).values():
            item = render.catalog_item(self._memory, chat_id, ref)
            found = render.commons_pictures(ref, has_catalog_pictures=bool(item and item.image_urls)) \
                | render.museum_links(ref)
            if found:
                items[ref.number] = found
        return {"items": items, "revision": state.get("published_revision", 0)}

    def check_with_photo(self, chat_id: str, found: list, kind: str) -> tuple[list, str]:
        """`Dependencies.photo_check`: the customer's photos of this chat (in memory) vs these pictures, ONE call of
        our vision model within the turn's model calls. Nothing without photos, a checker or an allowed call."""
        photos = self.recent_photos.of(chat_id)
        if not photos or self.photo_checker is None:
            return [], ""
        config = _PHOTO_CHECK.get()
        if config is False:
            return [], "not checked (daily AI limit)"
        turn = budget.current()
        if turn is not None:
            try:
                turn.charge("model_calls")
            except budget.BudgetExhausted:
                return [], "not checked (budget)"
        return self.photo_checker(photos, found, kind, config if isinstance(config, dict) else None)

    def _model_calls_allowed(self, user_id: str) -> bool:
        if self.model_allowance is None:
            return True
        try:
            self.model_allowance.check(user_id)
            return True
        except QuotaRefused:
            return False

    def _account(self, user_id: str, chat_id: str, recorder: usage.UsageRecorder, turn: budget.TurnBudget,
                 marks: dict | None = None) -> tuple[dict, dict]:
        """What a run used, finished or failed: counted in the customer's daily allowance and saved in the chat's usage.
        Returns the run's usage and the chat's total. A store that is down never costs the customer the answer, nor
        hides why a run failed. marks: added to the saved record (failed, after_reply)."""
        spent = recorder.summary(turn.summary()) | (marks or {})
        if self.model_allowance is not None:
            try:
                self.model_allowance.add(user_id, int(spent.get("model_calls") or 0))
            except Exception:  # the next check fails closed if the store is down
                log.exception("model call counter not updated")
        if spent.get("failed") and not (recorder.calls or turn.used):
            return spent, {}
        try:
            return spent, self.usage.record(user_id, chat_id, spent)
        except Exception:
            log.exception("usage not saved")
            return spent, usage.add({}, spent)

    def usage_of(self, chat_id: str) -> dict:
        return self.usage.total(chat_id)

    def tools_on(self, user_id: str | None) -> frozenset[str] | None:
        """The tools on in this deployment (None: no settings store, every tool's default)."""
        return self.tool_settings.enabled(user_id) if self.tool_settings and user_id else None

    def _catalog_allowed(self, user_id: str | None, tool: str = "search_catalog") -> bool:
        tools = self.tools_on(user_id)
        return tools is None or tool in tools

    def more_search(self, user_id: str, chat_id: str, revision: object = None) -> dict:
        """"One more search": exactly one more catalog request, with the next plan kept from the last search."""
        if not self._catalog_allowed(user_id):
            raise ChatStateError("Catalog lookups are switched off in Settings (local-only mode).")

        def check(state: ReadState) -> None:
            self._check_revision(state, revision)
            if not plans_left(state):
                raise ChatStateError("There is no other search to try. Tell me more details instead.")
        return self._run(user_id, chat_id, {"messages": [HumanMessage("One more search, please")], "more_search": True},
                         lambda phase: phase in AFTER_RESULTS or phase == "describe",
                         "There is no search to continue right now.", check=check)

    def show_held(self, user_id: str, chat_id: str) -> dict:
        """The skip button ("Continue without another photo" / "Skip this question and show results") while the
        review step's question is open: the kept results are ranked and shown
        without a new catalog request. Program logic: the button needs no model call."""
        def check(state: ReadState) -> None:
            if not state.get("held_hits"):
                raise ChatStateError("There are no results waiting to be shown.")
        said = held_label(self._state(chat_id)) or HELD_OTHER
        return self._run(user_id, chat_id, {"messages": [HumanMessage(said)], "show_held": True},
                         lambda phase: True, "There are no results waiting to be shown.", check=check)

    def verify(self, user_id: str, chat_id: str, number: object, revision: object = None) -> dict:
        """"Check in catalog" under an AI suggestion: ONE targeted catalog lookup for that suggestion (never for the
        others), within the ordinary one-search budget; the suggestion's card is updated in place."""
        if not self._catalog_allowed(user_id):
            raise ChatStateError("Catalog lookups are switched off in Settings (local-only mode).")
        number = _number(number)

        def check(state: ReadState) -> None:
            ref = self._listed_item(state, number, revision)
            if not ref.ai_only or ref.catalog_check:
                raise ChatStateError("That item was already looked up in the catalog.")
        return self._run(user_id, chat_id, {"messages": [HumanMessage(f"Check number {number} in the catalog")],
                                            "verify_number": number},
                         lambda phase: phase in AFTER_RESULTS, "There is no list to check right now.", check=check)

    @staticmethod
    def _check_revision(state: ReadState, revision: object) -> None:
        """A button of an older list (another tab, a stale page) must not act on the current one."""
        if revision is None:
            return
        if not isinstance(revision, int) or revision != state.get("published_revision", 0):
            raise ChatStateError("This list has been replaced by a newer one. Please use the latest list.")

    def details(self, chat_id: str, number: object, user_id: str | None = None, revision: object = None) -> dict:
        """"More details" opened under a listed item. The list has only Numista's summary: the full data costs ONE
        request, the first time (kept in the short-term memory for the next opening). Shown only: never saved,
        never sent to the LLM. No graph run: the dialogue does not change, so it does not wait for a running answer:
        it reads one saved state and only writes to short-term memory."""
        state = self._state(chat_id)
        ref = self._listed_item(state, _number(number), revision)
        if ref.ai_only:  # an AI suggestion: what our model says about it (no catalog request)
            return render.details(ref, None)
        item = self._memory.get(chat_id, ref.catalog_key)
        if (item is None or item.record != "full") and self._catalog is not None and self._catalog_allowed(user_id) \
                and not self._memory.is_absent(chat_id, ref.catalog_key):  # "no such record": not asked again
            try:
                with budget.opened(budget.TurnBudget(budget.BudgetLimits().for_details(), user_id=user_id)):
                    fetched = self._catalog.get(ref.catalog_key)
                    if fetched is None:  # a successful answer without a record
                        self._memory.mark_absent(chat_id, ref.catalog_key)
            except CatalogError:
                fetched = None  # our own data and the N# link (a failure may be tried again)
            self._still_there(chat_id)
            if fetched is not None:
                item = fetched
        if item is None:
            return render.details(ref, None)
        item, note = search_results.recheck(item, ref, state)  # the transient match; the list stays as published
        self._memory.put(chat_id, [item])
        return render.details(ref, item) | {"check": note}

    def printing_figures(self, chat_id: str, number: object, user_id: str | None = None,
                         revision: object = None) -> dict:
        """"Show printing figures" under an item's "More details": ONE Numista request, only when the customer asks.
        Shown and kept with the item in the short-term memory (a second click costs nothing); never saved, never
        sent to the LLM. No graph run: the dialogue does not change."""
        if not self._catalog_allowed(user_id):
            raise ChatStateError("Catalog lookups are switched off in Settings (local-only mode).")
        state = self._state(chat_id)
        ref = self._listed_item(state, _number(number), revision)
        if ref.ai_only:
            raise ChatStateError("This AI suggestion has no catalog record yet. Check it in the catalog first.")
        item = self._memory.get(chat_id, ref.catalog_key)
        if item is None:
            raise ChatStateError("The catalog details are no longer here: they are kept for an hour.")
        if item.mintage is None and self._catalog is not None:
            try:
                with budget.opened(budget.TurnBudget(budget.BudgetLimits().for_figures(), user_id=user_id)):
                    figures = self._catalog.figures(ref.catalog_key)
            except CatalogError:
                raise ChatStateError("The catalog is not reachable right now. Please try again later.") from None
            self._still_there(chat_id)
            item = item.model_copy(update={"mintage": figures or ""})  # "": asked, none known
            self._memory.put(chat_id, [item])
        return {"figures": item.mintage or "Numista has no printing figures for it."}

    def _still_there(self, chat_id: str) -> None:
        """After a catalog request made without the chat's lock: nothing is kept for a chat deleted meanwhile."""
        if self._chats.owner(chat_id) is None:
            raise ChatStateError(NO_CHAT)

    def _listed_item(self, state: ReadState, number: int, revision: object) -> ResultRef:
        """The item a card's button is about: of the latest list, by its number; refused for an older list."""
        self._check_revision(state, revision)
        ref = shown(state).get(number) if state.get("phase") in AFTER_RESULTS else None
        if ref is None:
            raise ChatStateError(NOT_LISTED)
        return ref

    def send(self, user_id: str, chat_id: str, text: str) -> dict:
        text = plain_text(text).strip()[:MAX_MESSAGE_LENGTH]
        if not text:
            raise ChatStateError("Empty message.")
        return self._run(user_id, chat_id, {"messages": [HumanMessage(text)]},
                         lambda phase: phase != "choose_kind",
                         "Please choose with the buttons first.", title=make_title(text))

    def developer_log(self, chat_id: str) -> dict:
        """Every step of the chat, in our own data only (app/agent/devlog.py). Developers only."""
        results = [r.model_dump(mode="json") for r in self._store.of_chat(chat_id)]
        return devlog.build_log(self._graph, chat_id, results, self.settings, self.usage.total(chat_id))

    def found(self, user_id: str, offset: int = 0, limit: int | None = None) -> list[FoundEntry]:
        """The Found list (offset/limit count items: one page). Our stored data only: nothing is looked up."""
        entries = self._store.list_for_user(user_id, offset, limit)
        chats = self._chats.titles(user_id)
        counts = self._store.found_counts(user_id)
        for entry in entries:
            chat = chats.get(entry.chat_id) or {"title": None, "item_kind": entry.kind, "deleted": True}
            entry.title = display_title(chat["title"], chat["item_kind"] or entry.kind)
            entry.chat_deleted = chat["deleted"]
            entry.total_items = counts.get(entry.chat_id, len(entry.items))
        return entries

    def found_page(self, user_id: str, page: int | None, per_page: int = PAGE_SIZE) -> dict:
        """One page of Found, `per_page` items (page from 1; beyond the last: the last). Without page: all."""
        total = sum(self._store.found_counts(user_id).values())
        page, pages, offset, limit = paging(total, page, per_page)
        entries = self.found(user_id, offset, limit)
        return {"entries": entries, "page": page, "pages": pages, "per_page": per_page, "total": total}

    def _run(self, user_id: str, chat_id: str, payload: dict | None, allowed: Callable[[str | None], bool],
             refusal: str, title: str | None = None, allowed_state: Callable[[dict], bool] | None = None,
             prepare: Callable | None = None, metered: bool = True,
             check: Callable[[dict], object] | None = None) -> dict:
        """One action of the customer. check(state) raises ChatStateError when the action does not fit the chat (an
        older list, an item not listed): asked at once, so that a stale button is refused without waiting, and again
        inside the chat's lock, where it counts: an action of another tab may have changed the list meanwhile.
        prepare(state, turn, recorder) -> (payload, title): work before the graph within the same turn budget,
        model choice and usage (the photos' vision calls)."""
        if check is not None:
            check(self._state(chat_id))
        with self._running_lock:
            if self._running.get(user_id, 0) >= MAX_RUNNING_PER_USER:
                raise ChatStateError(BUSY_MESSAGE)
            self._running[user_id] = self._running.get(user_id, 0) + 1
        try:
            return self._run_one(user_id, chat_id, payload, allowed, refusal, title, allowed_state, prepare, metered,
                                 check)
        finally:
            with self._running_lock:
                if self._running[user_id] <= 1:
                    del self._running[user_id]
                else:
                    self._running[user_id] -= 1

    def _run_one(self, user_id: str, chat_id: str, payload: dict | None, allowed: Callable[[str | None], bool],
                 refusal: str, title: str | None, allowed_state: Callable[[dict], bool] | None,
                 prepare: Callable | None, metered: bool, check: Callable[[dict], object] | None) -> dict:
        with self._chat_locks[chat_id]:  # one action per chat at a time
            # Everything the action relies on is read here: while it waited, another tab may have deleted the chat
            # (a run would save the message for a chat that is gone) or got a newer list.
            if not self.owns(user_id, chat_id):
                raise ChatStateError(NO_CHAT)
            state = self._state(chat_id)
            if check is not None:
                check(state)
            if not allowed(state.get("phase")) or (allowed_state is not None and not allowed_state(state)):
                raise ChatStateError(refusal)
            if metered and self.model_allowance is not None:
                try:
                    self.model_allowance.check(user_id)
                except QuotaRefused as error:
                    raise ChatStateError(str(error)) from error
            before = len(state.get("messages", []))
            search_before = state.get("last_search")
            self.progress.start(chat_id, (payload or {}).get("item_kind") or state.get("item_kind"))
            turn = budget.TurnBudget(budget.BudgetLimits(), user_id=user_id)
            recorder = usage.UsageRecorder(self.prices)
            given = payload or {}
            try:
                # Every metered call of this run is charged to this turn; the customer's model choice applies.
                with budget.opened(turn), models.selected(self.model_of(user_id)):
                    if prepare is not None:
                        given, title = prepare(state, turn, recorder)
                    result = self._graph.invoke(
                        dict.fromkeys(RUN_INPUTS) | given,
                        self._config(chat_id) | self._trace_config(chat_id)
                        | {"callbacks": [self.progress.handler(chat_id), recorder]},
                        context=ChatContext(user_id=user_id, chat_id=chat_id, tools=self.tools_on(user_id)),
                    )
            except Exception:  # what the run used before it failed is spent all the same
                self._account(user_id, chat_id, recorder, turn, {"failed": True})
                raise
            finally:
                self.progress.finish(chat_id)
            turn_usage, chat_usage = self._account(user_id, chat_id, recorder, turn)
            # Saved in our own words (message.content): Numista data is only added when shown (_as_dict).
            saved = [("user" if isinstance(m, HumanMessage) else "assistant", str(m.content))
                     for m in result["messages"][before:] if isinstance(m, (HumanMessage, AIMessage))]
            self._chats.record(chat_id, result, saved, title)
        new = [m for m in result["messages"][before:] if isinstance(m, AIMessage)]
        return {"messages": [self._as_dict(chat_id, m, result) for m in new], "phase": result.get("phase"),
                "kind": result.get("item_kind"), "found_count": self.found_count(chat_id), "mine": _mine(result),
                "not_mine": _not_mine(result), "held": bool(result.get("held_hits")), "held_label": held_label(result),
                "wants": result.get("wants") or {}, "goals": _goals(result),
                "more_search": result.get("last_search") != search_before  # offered right after a search only
                and plans_left(result), "photo_offered": bool(result.get("photo_offered")),
                "photo_question": photos_in_question(result),
                "user_text": str(given["messages"][0].content) if prepare is not None else None,
                "user_photos": self._as_dict(chat_id, given["messages"][0]).get("photos")
                if prepare is not None else None,
                "chat_title": display_title(*self._title_of(user_id, chat_id)),
                "usage": {"message": _usage_for_customer(turn_usage), "chat": chat_usage}}

    def _title_of(self, user_id: str, chat_id: str) -> tuple[str | None, str | None]:
        chat = self._chats.titles(user_id).get(chat_id) or {}
        return chat.get("title"), chat.get("item_kind")

    def _as_dict(self, chat_id: str, message: BaseMessage, state: ReadState | None = None) -> dict:
        if isinstance(message, HumanMessage):
            sent: dict[str, Any] = {"role": "user", "text": str(message.content)}
            if ids := message.additional_kwargs.get("photos"):  # saved photos: their links (owner only)
                kept = self.photos.ids_of_chat(chat_id)  # a photo removed in "My photos" is not shown
                sent["photos"] = [f"/api/chat/{chat_id}/photos/{i}" for i in ids if i in kept]
            return sent
        reply: dict[str, Any] = {"role": "assistant", "text": render.for_customer(message, self._memory, chat_id)}
        if picker := render.result_items(message, self._memory, chat_id):
            reply["picker"] = picker
        if card := render.card_view(message, self._memory, chat_id):
            reply["card"] = card
        if history := message.additional_kwargs.get(render.HISTORY_KEY):
            reply["history"] = history  # a history message: shown apart from the catalog details
        if (asked := message.additional_kwargs.get(render.OFFERS_KEY)) and state is not None:
            # Offers the customer asked for: the chat's kept search, shown here (never a provider request).
            if shown_offers := goal_agent.offers_view(state, asked):
                reply["offers"] = shown_offers
        return reply

    def _state(self, chat_id: str) -> dict:
        return self._graph.get_state(self._config(chat_id)).values

    @staticmethod
    def _config(chat_id: str) -> dict:
        return {"configurable": {"thread_id": chat_id}}

    @staticmethod
    def _trace_config(chat_id: str) -> dict:
        """How a run appears in LangSmith (when LANGSMITH_TRACING is on): one thread per chat. No user data.
        LangGraph also saves this metadata with every checkpoint: the developer log reads each turn's version there."""
        return {"run_name": "banknote_chat", "tags": ["chat"],
                "metadata": {"thread_id": chat_id, "prompt_version": prompts.version()}}


def create_chat_service(api_key: str, model: str, base_url: str, numista_api_key: str = "",
                        database_url: str = "", commons_user_agent: str = "", open_source_settings: dict | None = None,
                        limits: Limits | None = None, numista_usage_offset: str = "", model_choices: str | None = None,
                        counter_secret: str = "", offer_settings: dict | None = None) -> ChatService:
    """With a database URL: PostgreSQL for chats, the Found list, the graph checkpoints and the request counter;
    otherwise memory. limits: config.yaml's when not given."""
    # Every role uses the default model unless the customer chose another allowed one; reasoning "low" (measured:
    # most output tokens of the structured calls were hidden reasoning). Costs come from OpenRouter's accounting.
    chat_model = models.ModelPool(lambda model_id: create_chat_model(api_key, model_id, base_url),
                                  models.parse_choices(model_choices, model), model)
    prices = usage.PriceTable("unset", {})
    limits = limits or SETTINGS.limits
    policy = QuotaPolicy.from_settings(limits.numista, numista_usage_offset)
    # Per-customer daily counters are stored under a keyed pseudonym of the account (app/services/quota.py).
    quota: Quota = InMemoryQuota(policy, secret=counter_secret)
    daily_model_calls = limits.model_calls.customer_daily
    model_allowance: ModelAllowance = InMemoryModelAllowance(daily_model_calls, secret=counter_secret)
    # Shop searches per customer and UTC day (both providers together).
    daily_shop_searches = limits.shop_searches.customer_daily
    shop_allowance: ModelAllowance = InMemoryModelAllowance(daily_shop_searches, secret=counter_secret,
                                                            provider=SHOP_PROVIDER, message=SHOP_LIMIT_MESSAGE)
    tokens: app_tokens.AppTokens = app_tokens.InMemoryAppTokens()
    tools = make_graph_tools(CommonsPictures(commons_user_agent))  # pictures: Wikimedia Commons, searched in parallel
    memory = ShortTermMemory()
    checkpointer: BaseCheckpointSaver
    store: ResultsStore
    chats: ChatStore
    photos: photo_store.PhotoStore
    settings_store: ToolSettingsStore
    usage_store: usage.UsageStore | usage.PostgresUsageStore
    if database_url:
        from langgraph.checkpoint.postgres import PostgresSaver

        from app.db import PostgresChatStore, PostgresResultsStore, apply_schema, create_pool

        pool = create_pool(database_url)
        atexit.register(pool.close)
        apply_schema(pool)
        saver = PostgresSaver(pool)
        saver.setup()
        checkpointer = saver
        store, chats = PostgresResultsStore(pool), PostgresChatStore(pool)
        photos = photo_store.PostgresPhotoStore(pool)
        quota = PostgresQuota(pool, policy, secret=counter_secret)
        model_allowance = PostgresModelAllowance(pool, daily_model_calls, secret=counter_secret)
        shop_allowance = PostgresModelAllowance(pool, daily_shop_searches, secret=counter_secret,
                                                provider=SHOP_PROVIDER, message=SHOP_LIMIT_MESSAGE)
        tokens = app_tokens.PostgresAppTokens(pool)
        settings_store = PostgresToolSettings(pool)
        preferences, usage_store = models.Preferences(pool), usage.PostgresUsageStore(pool)
    else:
        checkpointer, store, chats = InMemorySaver(), InMemoryResultsStore(), InMemoryChatStore()
        photos = photo_store.InMemoryPhotoStore()
        settings_store = InMemoryToolSettings()
        preferences, usage_store = models.Preferences(), usage.UsageStore()
    catalog: Catalog = NumistaCatalog(numista_api_key, quota=quota) if numista_api_key else DemoCatalog()
    registry = build_registry()
    analyzer = vision.VisionAnalyzer(chat_model)  # identification by photo: always on
    deployment = {"catalog": "numista" if numista_api_key else "demo", "image_recognition": analyzer.available()}
    picture_checker = PictureCheck()
    deps = Dependencies(brain=LlmBrain(chat_model), tools=tools, store=store,
                        qa_agent=build_qa_agent(chat_model, registry), catalog=catalog, memory=memory,
                        comparator=LocalComparator(), pictures_check=picture_checker, registry=registry,
                        search_model=chat_model, lazy_pictures=True,
                        open_sources=configured_sources(open_source_settings or {}))
    deps.picture_similarity = picture_checker.photo_similarity
    service = ChatService(build_graph(deps, checkpointer=checkpointer), store, memory, chats, catalog)
    deps.customer_photos = service.recent_photos.of  # the ranking step's photo comparison (in memory, 1 hour)
    service.settings = {"llm_model": model, "catalog": "numista" if numista_api_key else "demo",
                        "storage": "postgresql" if database_url else "memory"}
    service.quota = quota
    service.model_allowance = model_allowance
    service.app_tokens = tokens
    # Scheduled expiry, also when nobody uses the app: catalog data and the photos kept for the picture check (one
    # hour), expired app sign-ins, earlier days' usage counters. Once now (older rows from before an update), then
    # every few minutes.
    cleanups = (service.recent_photos.purge, tokens.purge_expired, quota.purge, model_allowance.purge,
                shop_allowance.purge, *([catalog.purge] if hasattr(catalog, "purge") else []))
    for cleanup in cleanups:
        try:
            cleanup()
        except Exception:
            log.exception("cleanup at start failed")
    atexit.register(memory.start_janitor(also=cleanups).set)
    # The deployment's defaults apply to everyone (switches saved by earlier versions are ignored).
    service.tool_settings = ToolSettings(registry, settings_store, deployment)
    service.photos = photos
    if hasattr(analyzer, "same_note"):  # a search by photo: its results' pictures compared with the photos
        service.photo_checker = PhotoCheck(analyzer.same_note)
        deps.photo_check = service.check_with_photo
    service.image_analyzer = analyzer
    service.deps = deps
    # Shop offers: the goals agent's two provider tools; one daily limit per customer across both providers.
    deps.offer_search = offers.OfferSearch((offer_settings or {}).get("TAVILY_API_KEY", ""), api_key, base_url, model)
    deps.shop_allowance = shop_allowance
    deps.country_of = service.country_of
    service.models, service.preferences, service.usage, service.prices = chat_model, preferences, usage_store, prices
    return service


HELD_PHOTO = "Continue without another photo"
HELD_OTHER = "Skip this question and show results"


def held_label(state: ReadState) -> str | None:
    """The button that shows the kept results while the assistant's question is open (no new catalog request):
    worded for what was asked (another photo, or another question)."""
    if not state.get("held_hits"):
        return None
    return HELD_PHOTO if state.get("phase") == "await_photos" else HELD_OTHER


def _goals(state: ReadState) -> dict:
    """History texts and shop offers of the current list, by list number (shown on the cards; never regenerated
    on a reload: they are kept with the chat)."""
    if state.get("phase") not in AFTER_RESULTS:
        return {"history": {}, "offers": {}}
    return goal_agent.view(state, shown(state))


def _usage_for_customer(turn: dict) -> dict:
    """The message's usage for the chat page: totals only (developers get the details in the developer log)."""
    return {k: turn.get(k) for k in ("model_calls", "tokens_in", "tokens_out", "cost_usd", "cost_source",
                                     "cost_complete", "currency")} | {
        "catalog_requests": sum((turn.get("catalog_requests") or {}).values())}


def _mine(state: ReadState) -> list[int]:
    """The numbers in the latest list the customer marked as theirs (the "Yours" badge)."""
    marked = set(state.get("selected_item_ids") or [])
    return [n for n, ref in shown(state).items() if ref.id in marked] if state.get("phase") in AFTER_RESULTS else []


def _not_mine(state: ReadState) -> list[int]:
    """The numbers in the latest list the customer said are not theirs (the "Not yours" badge)."""
    rejected = set(state.get("rejected_item_ids") or [])
    # an item shown again after a correction (reconsidered) is not marked
    return [n for n, ref in shown(state).items() if ref.id in rejected and not ref.reconsidered] \
        if state.get("phase") in AFTER_RESULTS else []


def _number(number: object) -> int:
    if not isinstance(number, int) or isinstance(number, bool) or not 0 < number <= 999:
        raise ChatStateError("Which item?")
    return number
