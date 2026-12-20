"""The graph's own tools: LangChain `@tool`s that graph nodes call themselves (program logic), never offered to a
model, so no registry entry and no tool group. They are tools, not plain functions, so their calls show up in a
trace like the agents' tool calls. The tools a model may call are in app/tools/builtin.py. Local code only, safe to
trace (no catalog data goes in or out).

* `find_country`: the local country finder (app/agent/countries.py), used by the graph before any LLM reading.

* `find_pictures`: Wikimedia Commons file search (app/agent/pictures.py) for queries built from our own data;
  returns free-licence pictures (link, author, licence). Runs in the graph parallel to the Numista request.

Catalog (Numista) data never goes through a tool: tool calls are traced and tool results are sent to the LLM.
"""

from __future__ import annotations

from langchain.tools import tool
from langchain_core.tools import BaseTool

from app.agent import countries, pictures
from app.agent.pictures import PictureSource


@tool
def find_country(text: str, year_from: int | None = None, year_to: int | None = None) -> dict:
    """Countries and regions named in the text (keywords like "Soviet", "USSR", "Russian"), plus predecessors or
    successors that existed in the given years."""
    found = countries.find_places(text, year_from, year_to)
    return {"countries": found.countries, "related_countries": found.related, "regions": found.regions}


def make_graph_tools(picture_source: PictureSource | None = None) -> dict[str, BaseTool]:
    """The graph's tools by name (`Dependencies.tools`). `find_pictures` is built here because its picture source is
    fixed when the app starts. picture_source: Wikimedia Commons (app/agent/pictures.py); None: no pictures are searched (tests, demo)."""

    @tool
    def find_pictures(queries: list[str], prefixes: list[str] | None = None) -> list[dict]:
        """Free-licence pictures from Wikimedia Commons for short search phrases ("Ukraine banknote 1995") and
        file-name beginnings ("10UAH", "10-Hryvnia"): file name, picture link, file page, author, licence."""
        if picture_source is None:
            return []
        return [p.model_dump() for p in pictures.search_with_prefixes(picture_source, queries, prefixes)]

    return {t.name: t for t in (find_country, find_pictures)}

