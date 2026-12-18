"""Tools: local code only, safe to trace and to give to the LLM (no catalog data goes in or out).

* `find_country`: the local country finder (app/agent/countries.py), used by the graph before any LLM reading.
* `get_identification`: for the question-answering agent: our own LLM identification of a listed item.
* `find_pictures`: Wikimedia Commons file search (app/agent/pictures.py) for queries built from our own data;
  returns free-licence pictures (link, author, licence). Runs in the graph parallel to the Numista request.

Catalog (Numista) data never goes through a tool: tool calls are traced and tool results are sent to the LLM.
"""

from __future__ import annotations

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool

from app.agent import countries, pictures
from app.agent.pictures import PictureSource


class ItemNotFoundError(LookupError):
    pass


@tool
def find_country(text: str, year_from: int | None = None, year_to: int | None = None) -> dict:
    """Countries and regions named in the text (keywords like "Soviet", "USSR", "Russian"), plus predecessors or
    successors that existed in the given years."""
    found = countries.find_places(text, year_from, year_to)
    return {"countries": found.countries, "related_countries": found.related, "regions": found.regions}


@tool
def get_identification(number: int, runtime: ToolRuntime) -> dict:
    """What a listed item is (by its number in the list), according to our own identification."""
    facts = runtime.context.facts
    if number not in facts:
        raise ItemNotFoundError(f"no item number {number}")
    return facts[number]


def make_tools(picture_source: PictureSource | None = None) -> dict[str, BaseTool]:
    """picture_source: Wikimedia Commons (app/agent/pictures.py); None: no pictures are searched (tests, demo)."""

    @tool
    def find_pictures(queries: list[str]) -> list[dict]:
        """Free-licence pictures from Wikimedia Commons for short search phrases ("Ukraine banknote 1995"): file
        name, picture link, file page, author, licence. The queries run in parallel."""
        if picture_source is None:
            return []
        return [p.model_dump() for p in pictures.search_all(picture_source, queries)]

    return {t.name: t for t in (find_country, get_identification, find_pictures)}


# Tools the question-answering agent may use (no new searches: a new search needs a new chat).
QA_TOOL_NAMES = ("get_identification",)
