"""What the graph works with (`Dependencies`), given to `build_graph` by the service, and to each node or route that
needs it as its first argument."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from langchain_core.tools import BaseTool
from langgraph.runtime import Runtime

from app.agent.catalog import Catalog
from app.agent.compare import Comparator
from app.agent.llm import Brain
from app.agent.memory import ShortTermMemory
from app.agent.middleware import QAContext
from app.agent.results import ResultsStore
from app.agent.schemas import Picture
from app.agent.state import ChatContext, SearchState
from app.knowledge.retriever import search_knowledge
from app.services.offers import OfferSearch
from app.services.quota import ModelAllowance
from app.tools import build_registry
from app.tools.registry import ToolRegistry


class AnsweringAgent(Protocol):
    """Answers a question about the chat's items (app/agent/qa_agent.py)."""

    def invoke(self, payload: dict, context: QAContext) -> dict: ...


@dataclass
class Dependencies:
    brain: Brain
    tools: dict[str, BaseTool]
    store: ResultsStore  # every result shown, with its visibility (Found list)
    qa_agent: AnsweringAgent  # compiled create_agent graph (anything with .invoke(input, context=...))
    catalog: Catalog
    memory: ShortTermMemory
    comparator: Comparator
    # Wikimedia Commons pictures vs Numista's (app/agent/picture_check.py): (pictures, Numista picture links) ->
    # (the pictures that look alike, a verdict for the log). The default keeps them all (tests, no network).
    pictures_check: Callable[[list[Picture], list[str]], tuple[list[Picture], str]] = field(
        default=lambda found, numista: (found, ""))
    # The customer's photos vs the open-licence pictures the catalog's picture could not confirm (ChatService
    # `check_with_photo`): (chat id, pictures, kind) -> (the pictures that show the photographed item, a verdict).
    # None: no such check (tests, no vision model).
    photo_check: Callable[[str, list[Picture], str], tuple[list[Picture], str]] | None = None
    registry: ToolRegistry = field(default_factory=build_registry)  # typed tools and plugins (app/tools)
    search_model: object | None = None  # a chat model with bind_tools: the tool-calling search step (None: plans)
    knowledge: Callable[..., list[dict]] = search_knowledge  # our reference notes (app/knowledge)
    # True: the list is published first and the page asks for the Commons pictures afterwards (production).
    lazy_pictures: bool = False
    # The fallback open-licence sources after Commons, in priority order (app/integrations/open_sources.py): only
    # those whose credentials are set. Switched on and off with `find_pictures`.
    open_sources: list = field(default_factory=list)
    # The ranking step (app/agent/ranking_agent.py, runs with `search_model`): the customer's photos of the chat (in
    # memory, base64 JPEG) and our photo-vs-catalog-picture similarity ((photo keypoints, catalog links) -> score).
    customer_photos: Callable[[str], list[str]] | None = None
    picture_similarity: Callable[[list, list[str]], dict] | None = None
    # The goals agent (app/agent/goal_agent.py, runs with `search_model`): the shop providers, the customer's daily
    # shop allowance (both providers together) and their profile country (user id -> code; Germany by default).
    offer_search: OfferSearch | None = None
    shop_allowance: ModelAllowance | None = None
    country_of: Callable[[str], str] | None = None


def tools_on(deps: Dependencies, runtime: Runtime[ChatContext]) -> frozenset[str]:
    """The customer's tool switches (from the server, per run); None in the context: the defaults."""
    chosen = runtime.context.tools
    return chosen if chosen is not None else deps.registry.enabled({}, {})


def has_goals(deps: Dependencies, state: SearchState) -> bool:
    """The customer wants the history or shops, and there is a model to pursue it."""
    wants = state.get("wants") or {}
    return bool(wants.get("history") or wants.get("buy")) and deps.search_model is not None
