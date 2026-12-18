"""Glue between the web app and the graph: chats, their owners, buttons, messages, the history.

What the browser gets is rendered here (app/agent/render.py): catalog (Numista) data is added from the chat's
short-term memory at that moment only. It is never in the saved state, so it never reaches the database or traces.
"""

from __future__ import annotations

import atexit
import threading
import uuid
from collections import defaultdict
from collections.abc import Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent import devlog, render
from app.agent.catalog import Catalog, CatalogError, DemoCatalog
from app.agent.chat_store import ChatStore, InMemoryChatStore, make_title
from app.agent.compare import LocalComparator
from app.agent.graph import AFTER_RESULTS, Dependencies, build_graph, plans_left, shown
from app.agent.llm import LlmBrain, create_chat_model
from app.agent.memory import ShortTermMemory
from app.agent.numista import NumistaCatalog
from app.agent.qa_agent import build_qa_agent
from app.agent.results import InMemoryResultsStore, ResultsStore
from app.agent.schemas import FoundEntry, ResultRef
from app.agent.state import ChatContext
from app.agent.picture_check import PictureCheck
from app.agent.pictures import CommonsPictures
from app.agent.progress import Tracker
from app.agent.tools import make_tools
from app.domain.images import DisabledImageAnalyzer, ImageAnalyzer, ImageUnavailable, analyzer_for
from app.services import budget
from app.tools import build_registry
from app.tools.settings import InMemoryToolSettings, PostgresToolSettings, ToolSettings
from app.services.quota import InMemoryQuota, PostgresQuota, Quota, QuotaPolicy

MAX_MESSAGE_LENGTH = 2000
ITEM_KINDS = ("banknote", "coin")
METHODS = ("description", "photo")
AVAILABLE_METHODS = ("description",)  # identification by photo: later
PERIODS = {"modern": "Modern (still issued)", "old": "Old", "unknown": "I don't know"}


def display_title(title: str | None, kind: str | None) -> str:
    """The chat's name in the chat list and in Found: the customer's first description, else what it is about."""
    return title or (f"{kind.capitalize()}, not described yet" if kind else "New chat")


class ChatStateError(Exception):
    """The action does not fit the chat's phase (e.g. a text message before banknote or coin was chosen)."""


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
        self.progress = Tracker()  # what a running request is doing: the waiting animation
        self.tool_settings: ToolSettings | None = None  # per-customer tool switches (app/tools/settings.py)
        self.quota = None
        self.image_analyzer: ImageAnalyzer = DisabledImageAnalyzer()  # identification by photo: not yet

    def remember_user(self, user_id: str, name: str | None, email: str | None) -> None:
        self._chats.remember_user(user_id, name, email)

    def new_chat(self, user_id: str) -> str:
        """Creates the chat and runs the graph once without customer input: it greets and offers the buttons.
        A chat that has not started yet is opened instead, so "New chat" does not pile up empty chats."""
        if unused := self._chats.unused(user_id):
            return unused
        chat_id = uuid.uuid4().hex
        self._chats.create(chat_id, user_id)
        self._run(user_id, chat_id, {"messages": []}, lambda phase: phase is None, "")
        return chat_id

    def owns(self, user_id: str, chat_id: str) -> bool:
        return self._chats.owner(chat_id) == user_id

    def chats(self, user_id: str) -> list[dict]:
        """The chat list: the customer's chats, last active first, with how many of their items are in Found."""
        found = {entry.chat_id: len(entry.items) for entry in self._store.list_for_user(user_id)}
        return [{"id": c["id"], "title": display_title(c["title"], c["item_kind"]), "updated_at": c["updated_at"],
                 "found_count": found.get(c["id"], 0)} for c in self._chats.chats_of(user_id)]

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
                raise ChatStateError("This chat does not exist.")
            keep = keep_found and self.found_count(chat_id) > 0
            self._store.delete_chat(chat_id, keep)
            self._chats.delete(chat_id, keep_stub=keep)
            self._graph.checkpointer.delete_thread(chat_id)
            self._memory.forget(chat_id)
        self._chat_locks.pop(chat_id, None)

    def remove_from_found(self, user_id: str, chat_id: str, numista_id: str | None = None) -> None:
        """Removes an item (or the whole entry) from Found. The chat keeps it; the stub of a deleted chat goes
        once nothing of it is left in Found."""
        left = self._store.remove_from_found(user_id, chat_id, numista_id)
        chat = self._chats.titles(user_id).get(chat_id)
        if chat and chat["deleted"] and left == 0:
            self._store.delete_chat(chat_id, keep_found=False)
            self._chats.delete(chat_id, keep_stub=False)

    def history(self, chat_id: str) -> list[dict]:
        return self.view(chat_id)["messages"]

    def view(self, chat_id: str) -> dict:
        """What the chat page shows: the messages, and the phase (buttons in choose_kind / choose_method)."""
        state = self._state(chat_id)
        messages = [self._as_dict(chat_id, m) for m in state.get("messages", [])
                    if isinstance(m, (HumanMessage, AIMessage))]
        return {"messages": messages, "phase": state.get("phase"), "kind": state.get("item_kind"),
                "found_count": self.found_count(chat_id), "mine": _mine(state)}

    def choose_kind(self, user_id: str, chat_id: str, kind: str) -> dict:
        """A click on "Banknote" or "Coin". Program logic: no LLM call."""
        if kind not in ITEM_KINDS:
            raise ChatStateError("Choose a banknote or a coin.")
        return self._run(user_id, chat_id, {"messages": [HumanMessage(kind.capitalize())], "item_kind": kind},
                         lambda phase: phase == "choose_kind", "Banknote or coin was already chosen in this chat.")

    def choose_method(self, user_id: str, chat_id: str, method: str) -> dict:
        """A click on "By description" (or, later, "By photo"). Program logic: no LLM call."""
        if method not in METHODS:
            raise ChatStateError("Choose how to identify the item.")
        if method not in AVAILABLE_METHODS:
            raise ChatStateError("Identification by photo is not available yet.")
        return self._run(user_id, chat_id, {"messages": [HumanMessage(f"By {method}")], "method": method},
                         lambda phase: phase == "choose_method", "The way to identify was already chosen.")

    def submit_photo(self, user_id: str, chat_id: str) -> dict:
        """A photo sent directly (not through the page): refused while photo identification is unavailable. The
        request body is never read or stored."""
        if not self.image_analyzer.available():
            raise ImageUnavailable()
        raise ImageUnavailable("not_implemented", "Identification by photo is coming soon.")

    def choose_period(self, user_id: str, chat_id: str, period: str) -> dict:
        """A click on Modern / Old / I don't know. Program logic: no LLM call."""
        if period not in PERIODS:
            raise ChatStateError("Choose one of the options.")
        return self._run(user_id, chat_id, {"messages": [HumanMessage(PERIODS[period])], "period_choice": period},
                         lambda phase: phase == "choose_period", "The chat is not asking about the period right now.")

    def mark_mine(self, user_id: str, chat_id: str, number: object, revision: object = None) -> dict:
        """"This is mine" under a listed item: Found keeps only that item. Program logic: no LLM call."""
        number = _number(number)
        state = self._state(chat_id)
        self._check_revision(state, revision)
        if self._listed(state, number) is None:
            raise ChatStateError("That item is not in the list any more.")
        kind = state.get("item_kind") or "item"
        return self._run(user_id, chat_id, {"messages": [HumanMessage(f"Number {number} is my {kind}")],
                                            "mine_number": number},
                         lambda phase: phase in AFTER_RESULTS, "There is no list to choose from right now.")

    def tools_on(self, user_id: str | None) -> frozenset[str] | None:
        """The customer's tool switches (None: the defaults; no settings store)."""
        return self.tool_settings.enabled(user_id) if self.tool_settings and user_id else None

    def _catalog_allowed(self, user_id: str | None, tool: str = "search_catalog") -> bool:
        tools = self.tools_on(user_id)
        return tools is None or tool in tools

    def more_search(self, user_id: str, chat_id: str, revision: object = None) -> dict:
        """"One more search": exactly one more catalog request, with the next plan kept from the last search."""
        if not self._catalog_allowed(user_id):
            raise ChatStateError("Catalog lookups are switched off in your Search settings (local-only mode).")
        state = self._state(chat_id)
        self._check_revision(state, revision)
        if not plans_left(state):
            raise ChatStateError("There is no other search to try. Tell me more details instead.")
        return self._run(user_id, chat_id, {"messages": [HumanMessage("One more search, please")], "more_search": True},
                         lambda phase: phase in AFTER_RESULTS or phase == "describe",
                         "There is no search to continue right now.")

    @staticmethod
    def _check_revision(state: dict, revision: object) -> None:
        """A button of an older list (another tab, a stale page) must not act on the current one."""
        if revision is None:
            return
        if not isinstance(revision, int) or revision != state.get("published_revision", 0):
            raise ChatStateError("This list has been replaced by a newer one. Please use the latest list.")

    def details(self, chat_id: str, number: object, user_id: str | None = None, revision: object = None) -> dict:
        """"More details" opened under a listed item. The list has only Numista's summary: the full data costs ONE
        request, the first time (kept in the short-term memory for the next opening). Shown only: never saved,
        never sent to the LLM. No graph run: the dialogue does not change."""
        state = self._state(chat_id)
        self._check_revision(state, revision)
        ref = self._listed(state, _number(number))
        if ref is None:
            raise ChatStateError("That item is not in the list any more.")
        item = self._memory.get(chat_id, ref.id)
        if (item is None or item.record != "full") and self._catalog is not None and self._catalog_allowed(user_id):
            try:
                with budget.opened(budget.TurnBudget(budget.BudgetLimits().for_details(), user_id=user_id)):
                    fetched = self._catalog.get(ref.id)
            except CatalogError:
                fetched = None  # our own data and the N# link
            if fetched is not None:
                item = fetched.model_copy(update={"match": item.match}) if item else fetched
                self._memory.put(chat_id, [item])
        return render.details(ref, item)

    def printing_figures(self, chat_id: str, number: object, user_id: str | None = None,
                         revision: object = None) -> dict:
        """"Show printing figures" under an item's "More details": ONE Numista request, only when the customer asks.
        Shown and kept with the item in the short-term memory (a second click costs nothing); never saved, never
        sent to the LLM. No graph run: the dialogue does not change."""
        if not self._catalog_allowed(user_id):
            raise ChatStateError("Catalog lookups are switched off in your Search settings (local-only mode).")
        state = self._state(chat_id)
        self._check_revision(state, revision)
        ref = self._listed(state, _number(number))
        if ref is None:
            raise ChatStateError("That item is not in the list any more.")
        item = self._memory.get(chat_id, ref.id)
        if item is None:
            raise ChatStateError("The catalog details are no longer here: they are kept for an hour.")
        if item.mintage is None and self._catalog is not None:
            try:
                with budget.opened(budget.TurnBudget(budget.BudgetLimits().for_figures(), user_id=user_id)):
                    figures = self._catalog.figures(ref.id)
            except CatalogError:
                raise ChatStateError("The catalog is not reachable right now. Please try again later.") from None
            item = item.model_copy(update={"mintage": figures or ""})  # "": asked, none known
            self._memory.put(chat_id, [item])
        return {"figures": item.mintage or "Numista has no printing figures for it."}

    @staticmethod
    def _listed(state: dict, number: int) -> ResultRef | None:
        """An item of the latest list, by its number."""
        return shown(state).get(number) if state.get("phase") in AFTER_RESULTS else None

    def send(self, user_id: str, chat_id: str, text: str) -> dict:
        text = text.strip()[:MAX_MESSAGE_LENGTH]
        return self._run(user_id, chat_id, {"messages": [HumanMessage(text)]},
                         lambda phase: phase not in ("choose_kind", "choose_method"),
                         "Please choose with the buttons first.", title=make_title(text))

    def developer_log(self, chat_id: str) -> dict:
        """Every step of the chat, in our own data only (app/agent/devlog.py). Developers only."""
        results = [r.model_dump(mode="json") for r in self._store.of_chat(chat_id)]
        return devlog.build_log(self._graph, chat_id, results, self.settings)

    def found(self, user_id: str) -> list[FoundEntry]:
        entries = self._store.list_for_user(user_id)
        chats = self._chats.titles(user_id)
        for entry in entries:
            chat = chats.get(entry.chat_id) or {"title": None, "item_kind": entry.kind, "deleted": True}
            entry.title = display_title(chat["title"], chat["item_kind"] or entry.kind)
            entry.chat_deleted = chat["deleted"]
        return entries

    def _run(self, user_id: str, chat_id: str, payload: dict, allowed: Callable[[str | None], bool],
             refusal: str, title: str | None = None) -> dict:
        with self._chat_locks[chat_id]:  # one action per chat at a time
            state = self._state(chat_id)
            if not allowed(state.get("phase")):
                raise ChatStateError(refusal)
            before = len(state.get("messages", []))
            search_before = state.get("last_search")
            self.progress.start(chat_id, payload.get("item_kind") or state.get("item_kind"))
            turn = budget.TurnBudget(budget.BudgetLimits(), user_id=user_id)
            try:
                with budget.opened(turn):  # every metered call of this run is charged to this turn
                    result = self._graph.invoke(
                        payload,
                        self._config(chat_id) | self._trace_config(chat_id)
                        | {"callbacks": [self.progress.handler(chat_id)]},
                        context=ChatContext(user_id=user_id, chat_id=chat_id, tools=self.tools_on(user_id)),
                    )
            finally:
                self.progress.finish(chat_id)
            # Saved in our own words (message.content): Numista data is only added when shown (_as_dict).
            saved = [("user" if isinstance(m, HumanMessage) else "assistant", str(m.content))
                     for m in result["messages"][before:] if isinstance(m, (HumanMessage, AIMessage))]
            self._chats.record(chat_id, result, saved, title)
        new = [m for m in result["messages"][before:] if isinstance(m, AIMessage)]
        return {"messages": [self._as_dict(chat_id, m) for m in new], "phase": result.get("phase"),
                "kind": result.get("item_kind"), "found_count": self.found_count(chat_id), "mine": _mine(result),
                "more_search": result.get("last_search") != search_before  # offered right after a search only
                and plans_left(result),
                "chat_title": display_title(*self._title_of(user_id, chat_id))}

    def _title_of(self, user_id: str, chat_id: str) -> tuple[str | None, str | None]:
        chat = self._chats.titles(user_id).get(chat_id) or {}
        return chat.get("title"), chat.get("item_kind")

    def _as_dict(self, chat_id: str, message: BaseMessage) -> dict:
        if isinstance(message, HumanMessage):
            return {"role": "user", "text": str(message.content)}
        reply = {"role": "assistant", "text": render.for_customer(message, self._memory, chat_id)}
        if picker := render.result_items(message, self._memory, chat_id):
            reply["picker"] = picker
        if card := render.card_view(message, self._memory, chat_id):
            reply["card"] = card
        return reply

    def _state(self, chat_id: str) -> dict:
        return self._graph.get_state(self._config(chat_id)).values

    @staticmethod
    def _config(chat_id: str) -> dict:
        return {"configurable": {"thread_id": chat_id}}

    @staticmethod
    def _trace_config(chat_id: str) -> dict:
        """How a run appears in LangSmith (when LANGSMITH_TRACING is on): one thread per chat. No user data."""
        return {"run_name": "banknote_chat", "tags": ["chat"], "metadata": {"thread_id": chat_id}}


def create_chat_service(api_key: str, model: str, base_url: str, numista_api_key: str = "",
                        database_url: str = "", commons_user_agent: str = "",
                        quota_settings: dict | None = None, tool_plugins: str | None = None,
                        image_settings: dict | None = None) -> ChatService:
    """With a database URL: PostgreSQL for chats, the Found list, the graph checkpoints and the request counter;
    otherwise memory."""
    chat_model = create_chat_model(api_key, model, base_url)
    settings = quota_settings or {}
    policy = QuotaPolicy.from_settings(settings.get("NUMISTA_MONTHLY_LIMIT"), settings.get("NUMISTA_SAFETY_RESERVE"),
                                       settings.get("NUMISTA_USER_DAILY_LIMIT"), settings.get("NUMISTA_USAGE_OFFSET"))
    quota: Quota = InMemoryQuota(policy)
    tools = make_tools(CommonsPictures(commons_user_agent))  # pictures: Wikimedia Commons, searched in parallel
    memory = ShortTermMemory()
    if database_url:
        from langgraph.checkpoint.postgres import PostgresSaver

        from app.db import PostgresChatStore, PostgresResultsStore, apply_schema, create_pool

        pool = create_pool(database_url)
        atexit.register(pool.close)
        apply_schema(pool)
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        store, chats = PostgresResultsStore(pool), PostgresChatStore(pool)
        quota = PostgresQuota(pool, policy)
        settings_store = PostgresToolSettings(pool)
    else:
        checkpointer, store, chats = InMemorySaver(), InMemoryResultsStore(), InMemoryChatStore()
        settings_store = InMemoryToolSettings()
    catalog: Catalog = NumistaCatalog(numista_api_key, quota=quota) if numista_api_key else DemoCatalog()
    registry = build_registry(tool_plugins)
    images = image_settings or {}
    analyzer = analyzer_for(bool(images.get("recognition")), bool(images.get("ocr")))
    deployment = {"catalog": "numista" if numista_api_key else "demo", "image_recognition": analyzer.available()}
    deps = Dependencies(brain=LlmBrain(chat_model), tools=tools, store=store,
                        qa_agent=build_qa_agent(chat_model, registry), catalog=catalog, memory=memory,
                        comparator=LocalComparator(), pictures_check=PictureCheck(), registry=registry,
                        search_model=chat_model)
    service = ChatService(build_graph(deps, checkpointer=checkpointer), store, memory, chats, catalog)
    service.settings = {"llm_model": model, "catalog": "numista" if numista_api_key else "demo",
                        "storage": "postgresql" if database_url else "memory"}
    service.quota = quota
    service.tool_settings = ToolSettings(registry, settings_store, deployment)
    service.image_analyzer = analyzer
    return service


def _mine(state: dict) -> list[int]:
    """The numbers in the latest list the customer marked as theirs (the "Yours" badge)."""
    marked = set(state.get("selected_item_ids") or [])
    return [n for n, ref in shown(state).items() if ref.id in marked] if state.get("phase") in AFTER_RESULTS else []


def _number(number: object) -> int:
    if not isinstance(number, int) or isinstance(number, bool) or not 0 < number <= 999:
        raise ChatStateError("Which item?")
    return number
