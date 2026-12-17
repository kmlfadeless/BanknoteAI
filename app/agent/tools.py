"""Tools: local code only, safe to trace and to give to the LLM (no catalog data goes in or out).

* `find_country`: the local country finder (app/agent/countries.py), used by the graph before any LLM reading.
* `get_identification`: for the question-answering agent: our own LLM identification of a listed item.

Catalog (Numista) data never goes through a tool: tool calls are traced and tool results are sent to the LLM.
"""

from __future__ import annotations

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool

from app.agent import countries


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


def make_tools() -> dict[str, BaseTool]:
    return {t.name: t for t in (find_country, get_identification)}


# Tools the question-answering agent may use (no new searches: a new search needs a new chat).
QA_TOOL_NAMES = ("get_identification",)
